// Apple Metal + MetalPerformanceShaders (MPS) native ABI v3 backend for Heme.
// Compiles embedded MSL kernels at runtime via MTLDevice::newLibraryWithSource
// and batches each forward()/train() schedule into a single MTLCommandBuffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "../common/engine.hpp"
#include "metal_kernels.inc"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace heme {
namespace {

static_assert(offsetof(HemeSpec, dtype) == (10 + 3 * HEME_RANK) * sizeof(uint64_t),
              "HemeSpec prefix layout must match MetalSpec in kernels.metal");

constexpr uint32_t kMetalTgSize = 256u;
constexpr uint64_t kMaxReduceRows = 32u;
constexpr uint64_t kMaxReduceParts = 256u;

struct ReducePartParams {
    uint64_t rows;
    uint64_t cols;
    uint64_t parts;
    uint64_t is_mean;
};

struct CountParams {
    uint64_t count;
    uint64_t pad;
};

struct HostValidation {
    int32_t failed;
    float loss;
};

struct LayerNormParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t write_mask;
    uint32_t pad;
};

struct RmsNormParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t write_mask;
    uint32_t pad;
};

struct SoftmaxFusedParams {
    uint64_t rows;
    uint64_t cols;
    uint64_t mask_rows;
    uint32_t flags;
    uint32_t pad;
};

struct AdamPowersParams {
    uint32_t flags;
    uint32_t pad;
};

struct AdamParams {
    uint64_t count;
    uint32_t flags;
    uint32_t pad;
};

struct SgdParams {
    uint64_t count;
    uint32_t flags;
    uint32_t pad;
};

static_assert(sizeof(LayerNormParams) == 24, "LayerNormParams layout mismatch");
static_assert(sizeof(RmsNormParams) == 24, "RmsNormParams layout mismatch");
static_assert(sizeof(SoftmaxFusedParams) == 32, "SoftmaxFusedParams layout mismatch");
static_assert(sizeof(AdamPowersParams) == 8, "AdamPowersParams layout mismatch");
static_assert(sizeof(AdamParams) == 16, "AdamParams layout mismatch");
static_assert(sizeof(SgdParams) == 16, "SgdParams layout mismatch");

// --- Pattern predicates for Metal peephole fusion ---

inline bool is_right_scalar_op(const HemeSpec &s, uint64_t op, uint64_t n) {
    if (s.op != op || s.count != n) return false;
    if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0) return true;
    return n == 1 && s.rank == 0;
}

inline bool is_flat_binary_op(const HemeSpec &s, uint64_t op, uint64_t n) {
    return s.op == op && s.count == n && s.rank == 0;
}

inline bool is_flat_unary_op(const HemeSpec &s, uint64_t op, uint64_t n) {
    return s.op == op && s.count == n && s.rank == 0;
}

inline bool is_row_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return s.rank == 0;
    if (cols == 1) return is_right_scalar_op(s, op, rows);
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 0 && s.right[1] == 1;
}

inline bool is_col_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return is_right_scalar_op(s, op, cols);
    if (cols == 1) return s.rank == 0;
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 1 && s.right[1] == 0;
}

struct ForwardMask {
    uint64_t count = 0;
    uint8_t phase = 0;
    std::vector<uint8_t> elided;
};

struct MetalScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    uint64_t objective;

    std::vector<uint64_t> last_user;
    std::vector<uint32_t> use_count;
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;
    std::vector<uint8_t> elided_slots;

    MetalScheduleState(const Slot *slots_, uint64_t count_, bool training_, bool elide_dead_,
                       const Update *updates, size_t changes, uint64_t objective_)
        : slots(slots_), count(count_), training(training_), elide_dead(elide_dead_),
          objective(objective_), last_user(count_, 0), use_count(count_, 0),
          is_update_src(count_, 0), checked(count_, 0), elided_slots(count_, 0) {
        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                if (updates[u].source < count) is_update_src[updates[u].source] = 1;
            }
        }
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            auto mark = [&](uint64_t src) {
                if (src < count) {
                    if (j > last_user[src]) last_user[src] = j;
                    ++use_count[src];
                }
            };
            mark(sp.a);
            if (has_b_operand(sp.op)) mark(sp.b);
            if (has_c_operand(sp.op)) mark(sp.c);
        }
    }

    uint64_t next_op(uint64_t pos) const {
        while (pos < count && slots[pos].spec.op == HE_LEAF) ++pos;
        return pos;
    }

    bool dead_after(uint64_t slot_id, uint64_t end_slot) const {
        if (!elide_dead || slot_id >= count) return false;
        if (training) {
            return slot_id != objective && !is_update_src[slot_id] && last_user[slot_id] <= end_slot;
        }
        return use_count[slot_id] > 0 && slot_id + 1 < count && last_user[slot_id] <= end_slot;
    }

    bool elide_if_dead(uint64_t slot_id, uint64_t end_slot) {
        if (!dead_after(slot_id, end_slot)) return false;
        elided_slots[slot_id] = 1;
        return true;
    }

    bool consume_update_check(uint64_t slot_id) {
        if (!training || slot_id >= count || !is_update_src[slot_id]) return false;
        checked[slot_id] = 1;
        return true;
    }
};

enum class MetalBatchLayout { Paired, SharedRight, Irregular };

inline MetalBatchLayout classify_batch_layout(const HemeSpec &s) {
    uint64_t stride = 1;
    bool paired = true, shared = true;
    for (uint64_t i = s.rank; i-- > 0;) {
        if (s.dims[i] == 1) continue;
        if (s.left[i] != stride) return MetalBatchLayout::Irregular;
        paired &= s.right[i] == stride;
        shared &= s.right[i] == 0;
        stride *= s.dims[i];
    }
    if (paired) return MetalBatchLayout::Paired;
    return shared ? MetalBatchLayout::SharedRight : MetalBatchLayout::Irregular;
}

inline NSArray<id<MTLDevice>> *enumerate_metal_devices() {
    NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
    if (devices && devices.count > 0) return devices;
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    if (def) return @[ def ];
    return @[];
}

inline void detect_apple_gpu_family(id<MTLDevice> dev, uint32_t &major, uint32_t &minor) {
    minor = 0;
    struct FamilyEntry {
        MTLGPUFamily family;
        uint32_t ver;
    };
    const FamilyEntry families[] = {
#if defined(__MAC_15_0)
        {static_cast<MTLGPUFamily>(1011), 11},
        {static_cast<MTLGPUFamily>(1010), 10},
#endif
        {MTLGPUFamilyApple9, 9},
        {MTLGPUFamilyApple8, 8},
        {MTLGPUFamilyApple7, 7},
        {MTLGPUFamilyApple6, 6},
        {MTLGPUFamilyApple5, 5},
        {MTLGPUFamilyApple4, 4},
        {MTLGPUFamilyApple3, 3},
        {MTLGPUFamilyApple2, 2},
        {MTLGPUFamilyApple1, 1},
    };
    for (const auto &f : families) {
        if ([dev supportsFamily:f.family]) {
            major = f.ver;
            return;
        }
    }
    // Fallback for non-Apple Mac GPUs (MTLGPUFamilyMac2 = 2002, deprecated on macOS 27+).
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(2002)]) {
        major = 2;
    } else {
        major = 1;
    }
}

struct MpsGemmKey {
    uint64_t m, n, k;
    bool operator==(const MpsGemmKey &o) const { return m == o.m && n == o.n && k == o.k; }
};

struct MpsGemmKeyHash {
    size_t operator()(const MpsGemmKey &k) const {
        uint64_t h = k.m * 0x9e3779b97f4a7c15ULL;
        h ^= k.n * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
        h ^= k.k * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

struct BufferEntry {
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    id<MTLBuffer> buf = nil;
};

struct Metal {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Compute pipelines for all Heme ABI v3 ops and fused kernels.
    id<MTLComputePipelineState> pso_unary = nil;
    id<MTLComputePipelineState> pso_binary_flat = nil;
    id<MTLComputePipelineState> pso_binary_strided = nil;
    id<MTLComputePipelineState> pso_gather_strided = nil;
    id<MTLComputePipelineState> pso_copy = nil;
    id<MTLComputePipelineState> pso_window = nil;
    id<MTLComputePipelineState> pso_slice = nil;
    id<MTLComputePipelineState> pso_concat = nil;
    id<MTLComputePipelineState> pso_pad = nil;
    id<MTLComputePipelineState> pso_select = nil;
    id<MTLComputePipelineState> pso_rand_uniform = nil;
    id<MTLComputePipelineState> pso_reduce_sum_mean = nil;
    id<MTLComputePipelineState> pso_reduce_part = nil;
    id<MTLComputePipelineState> pso_reduce_finish = nil;
    id<MTLComputePipelineState> pso_reduce_small_rows = nil;
    id<MTLComputePipelineState> pso_log_softmax = nil;
    id<MTLComputePipelineState> pso_reduce_ext = nil;
    id<MTLComputePipelineState> pso_gather_axis = nil;
    id<MTLComputePipelineState> pso_scatter_add = nil;
    id<MTLComputePipelineState> pso_index_select = nil;
    id<MTLComputePipelineState> pso_index_add = nil;
    id<MTLComputePipelineState> pso_topk_indices = nil;
    id<MTLComputePipelineState> pso_cast_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_round_f16_f32 = nil;
    id<MTLComputePipelineState> pso_round_bf16_f32 = nil;
    id<MTLComputePipelineState> pso_layernorm_fwd = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwd = nil;
    id<MTLComputePipelineState> pso_softmax_fused = nil;
    id<MTLComputePipelineState> pso_adam_powers = nil;
    id<MTLComputePipelineState> pso_adam_step = nil;
    id<MTLComputePipelineState> pso_sgd_step = nil;
    id<MTLComputePipelineState> pso_finite = nil;
    id<MTLComputePipelineState> pso_pack_validation = nil;

    // Active batched command buffer and compute encoder.
    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;
    bool cmd_committed = false;

    // Reusable scratch and validation buffers.
    id<MTLBuffer> invalid_buf = nil;
    id<MTLBuffer> val_buf = nil;
    id<MTLBuffer> reduce_scratch_buf = nil;
    id<MTLBuffer> gemm_scratch_a = nil;
    id<MTLBuffer> gemm_scratch_b = nil;

    // Sorted buffer registry resolving both dedicated buffers and pool_arena sub-slices.
    std::vector<BufferEntry> buffers;

    // Cached MPSMatrixMultiplication kernels keyed by (M, N, K).
    std::unordered_map<MpsGemmKey, MPSMatrixMultiplication *, MpsGemmKeyHash> mps_cache;

    // Forward dead-intermediate elision masks keyed by (count, phase).
    std::vector<ForwardMask> forward_masks;

    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    bool pool_active = false;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            *out = static_cast<int32_t>(devs.count);
            return HE_OK;
        }
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (ordinal < 0 || static_cast<NSUInteger>(ordinal) >= devs.count) return HE_DEVICE;
            id<MTLDevice> dev = devs[static_cast<NSUInteger>(ordinal)];
            std::memset(out, 0, sizeof(*out));
            out->ordinal = ordinal;
            out->kind = HE_KIND_METAL;
            out->memory_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
            detect_apple_gpu_family(dev, out->compute_major, out->compute_minor);
            const char *cname = dev.name.UTF8String;
            std::snprintf(out->name, HEME_DEVICE_NAME_LEN, "%s",
                          cname ? cname : "Apple Metal GPU");
            return HE_OK;
        }
    }

    // --- Lifecycle and pipeline setup ---

    id<MTLComputePipelineState> make_pipeline(NSString *name) {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) return nil;
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso || err) return nil;
        return pso;
    }

    int init(int32_t ordinal) {
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (ordinal < 0 || static_cast<NSUInteger>(ordinal) >= devs.count) return HE_DEVICE;
            device = devs[static_cast<NSUInteger>(ordinal)];
            queue = [device newCommandQueue];
            if (!queue) return HE_DEVICE;

            NSString *src = [NSString
                stringWithUTF8String:reinterpret_cast<const char *>(kHemeMetalSourceBytes)];
            if (!src) return HE_DEVICE;

            MTLCompileOptions *opts = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }

            NSError *err = nil;
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) return HE_DEVICE;

            pso_unary             = make_pipeline(@"unary_kernel");
            pso_binary_flat       = make_pipeline(@"binary_flat_kernel");
            pso_binary_strided    = make_pipeline(@"binary_strided_kernel");
            pso_gather_strided    = make_pipeline(@"gather_strided_kernel");
            pso_copy              = make_pipeline(@"copy_kernel");
            pso_window            = make_pipeline(@"window_kernel");
            pso_slice             = make_pipeline(@"slice_kernel");
            pso_concat            = make_pipeline(@"concat_kernel");
            pso_pad               = make_pipeline(@"pad_kernel");
            pso_select            = make_pipeline(@"select_kernel");
            pso_rand_uniform      = make_pipeline(@"rand_uniform_kernel");
            pso_reduce_sum_mean   = make_pipeline(@"reduce_sum_mean_kernel");
            pso_reduce_part       = make_pipeline(@"reduce_part_kernel");
            pso_reduce_finish     = make_pipeline(@"reduce_finish_kernel");
            pso_reduce_small_rows = make_pipeline(@"reduce_small_rows_kernel");
            pso_log_softmax       = make_pipeline(@"log_softmax_kernel");
            pso_reduce_ext        = make_pipeline(@"reduce_ext_kernel");
            pso_gather_axis       = make_pipeline(@"gather_axis_kernel");
            pso_scatter_add       = make_pipeline(@"scatter_add_kernel");
            pso_index_select      = make_pipeline(@"index_select_kernel");
            pso_index_add         = make_pipeline(@"index_add_kernel");
            pso_topk_indices      = make_pipeline(@"topk_indices_kernel");
            pso_cast_f32_to_f16   = make_pipeline(@"cast_f32_to_f16_kernel");
            pso_round_f16_f32     = make_pipeline(@"round_f32_to_f16_in_f32_kernel");
            pso_round_bf16_f32    = make_pipeline(@"round_f32_to_bf16_in_f32_kernel");
            pso_layernorm_fwd     = make_pipeline(@"layernorm_fwd_kernel");
            pso_rmsnorm_fwd       = make_pipeline(@"rmsnorm_fwd_kernel");
            pso_softmax_fused     = make_pipeline(@"softmax_fused_kernel");
            pso_adam_powers       = make_pipeline(@"adam_powers_kernel");
            pso_adam_step         = make_pipeline(@"adam_step_kernel");
            pso_sgd_step          = make_pipeline(@"sgd_step_kernel");
            pso_finite            = make_pipeline(@"finite_kernel");
            pso_pack_validation   = make_pipeline(@"pack_validation_kernel");

            if (!pso_unary || !pso_binary_flat || !pso_binary_strided || !pso_gather_strided ||
                !pso_copy || !pso_window || !pso_slice || !pso_concat || !pso_pad ||
                !pso_select || !pso_rand_uniform || !pso_reduce_sum_mean || !pso_reduce_part ||
                !pso_reduce_finish || !pso_reduce_small_rows || !pso_log_softmax ||
                !pso_reduce_ext || !pso_gather_axis || !pso_scatter_add || !pso_index_select ||
                !pso_index_add || !pso_topk_indices || !pso_cast_f32_to_f16 ||
                !pso_round_f16_f32 || !pso_round_bf16_f32 || !pso_layernorm_fwd ||
                !pso_rmsnorm_fwd || !pso_softmax_fused || !pso_adam_powers || !pso_adam_step ||
                !pso_sgd_step || !pso_finite || !pso_pack_validation) {
                return HE_DEVICE;
            }

            invalid_buf = [device newBufferWithLength:sizeof(int32_t)
                                              options:MTLResourceStorageModeShared];
            val_buf = [device newBufferWithLength:sizeof(HostValidation)
                                          options:MTLResourceStorageModeShared];
            reduce_scratch_buf =
                [device newBufferWithLength:kMaxReduceRows * kMaxReduceParts * 2 * sizeof(float)
                                    options:MTLResourceStorageModePrivate];
            if (!invalid_buf || !val_buf || !reduce_scratch_buf) return HE_ALLOC;
            return HE_OK;
        }
    }

    ~Metal() {
        sync();
        mps_cache.clear();
        buffers.clear();
    }

    int activate() { return device ? HE_OK : HE_DEVICE; }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->enable_buffer_pool > 1) return HE_INVALID;
        if (opt->math_mode > HE_MATH_BF16 || opt->storage_dtype != HE_DTYPE_F32) {
            return HE_UNSUPPORTED;
        }
        if (opt->math_mode != math_mode) {
            HE_TRY(sync());
            forward_masks.clear();
            math_mode = opt->math_mode;
        }
        return HE_OK;
    }

    int allocate_bytes(void **, size_t) { return HE_UNSUPPORTED; }
    void release_bytes(void *) {}
    int write_bytes(void *, const uint8_t *, size_t) { return HE_UNSUPPORTED; }
    int read_bytes(const void *, uint8_t *, size_t) { return HE_UNSUPPORTED; }
    int register_custom_op(const char *, HemeCustomOpFn, void *, uint64_t *) {
        return HE_UNSUPPORTED;
    }
    static int comm_unique_id(uint8_t *, size_t *) { return HE_UNSUPPORTED; }
    int comm_init_rank(int32_t, int32_t, const uint8_t *, size_t, void **) {
        return HE_UNSUPPORTED;
    }
    static int comm_destroy(void *) { return HE_UNSUPPORTED; }
    static int collective_allreduce(void *, Metal **, void *const *, const uint64_t *,
                                    const uint32_t *, size_t, size_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_broadcast(void *, Metal **, void **, size_t, uint64_t,
                                    uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_allgather(void *, Metal **, void *const *, void **, size_t,
                                    uint64_t, uint64_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_reduce_scatter(void *, Metal **, void *const *, void **, size_t,
                                         uint64_t, uint64_t, uint32_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_alltoall(void *, Metal **, void *const *, void **, size_t,
                                   uint64_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    int collective_p2p_send(void *, const void *, uint64_t, uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }
    int collective_p2p_recv(void *, void *, uint64_t, uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }

    void set_pool_active(bool active) {
        pool_active = active;
        if (pool_active) forward_masks.clear();
    }

    void invalidate_caches() {
        sync();
        forward_masks.clear();
    }

    // --- Unified-memory buffer registry ---

    int allocate(float **ptr, size_t n) {
        if (!ptr) return HE_INVALID;
        if (n > SIZE_MAX / sizeof(float)) return HE_ALLOC;
        const size_t bytes = n == 0 ? 16 : n * sizeof(float);
        @autoreleasepool {
            id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
            if (!buf) return HE_ALLOC;
            auto *base = static_cast<uint8_t *>(buf.contents);
            if (!base) return HE_ALLOC;
            auto it = std::lower_bound(
                buffers.begin(), buffers.end(), base,
                [](const BufferEntry &e, const uint8_t *p) { return e.base < p; });
            buffers.insert(it, BufferEntry{base, bytes, buf});
            *ptr = reinterpret_cast<float *>(base);
            return HE_OK;
        }
    }

    void release(float *ptr) {
        if (!ptr) return;
        const auto *base = reinterpret_cast<const uint8_t *>(ptr);
        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), base,
            [](const BufferEntry &e, const uint8_t *p) { return e.base < p; });
        if (it != buffers.end() && it->base == base) {
            buffers.erase(it);
        }
    }

    bool resolve(const float *ptr, id<MTLBuffer> __strong &out_buf, NSUInteger &out_off) const {
        if (!ptr || buffers.empty()) return false;
        const auto *p = reinterpret_cast<const uint8_t *>(ptr);
        auto it = std::upper_bound(
            buffers.begin(), buffers.end(), p,
            [](const uint8_t *addr, const BufferEntry &e) { return addr < e.base; });
        if (it == buffers.begin()) return false;
        --it;
        const size_t delta = static_cast<size_t>(p - it->base);
        if (delta >= it->bytes) return false;
        out_buf = it->buf;
        out_off = static_cast<NSUInteger>(delta);
        return true;
    }

    int write(float *dst, const float *src, size_t n) {
        HE_TRY(sync());
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }

    int read(const float *src, float *dst, size_t n) {
        HE_TRY(sync());
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }

    // --- Command buffer / encoder batching ---

    int ensure_cmd() {
        if (!active_cmd) {
            active_cmd = [queue commandBuffer];
            if (!active_cmd) return HE_DEVICE;
            cmd_committed = false;
        }
        return HE_OK;
    }

    int ensure_enc() {
        HE_TRY(ensure_cmd());
        if (!active_enc) {
            active_enc = [active_cmd computeCommandEncoder];
            if (!active_enc) return HE_DEVICE;
        }
        return HE_OK;
    }

    void end_enc() {
        if (active_enc) {
            [active_enc endEncoding];
            active_enc = nil;
        }
    }

    void commit_cmd() {
        end_enc();
        if (active_cmd && !cmd_committed) {
            [active_cmd commit];
            cmd_committed = true;
        }
    }

    int sync() {
        end_enc();
        if (active_cmd) {
            if (!cmd_committed || active_cmd.status == MTLCommandBufferStatusNotEnqueued) {
                active_cmd = nil;
                cmd_committed = false;
                return HE_OK;
            }
            [active_cmd waitUntilCompleted];
            const MTLCommandBufferStatus st = active_cmd.status;
            active_cmd = nil;
            cmd_committed = false;
            if (st == MTLCommandBufferStatusError) return HE_DEVICE;
        }
        return HE_OK;
    }

    void dispatch_1d(uint64_t count) {
        if (count == 0) return;
        const NSUInteger groups = static_cast<NSUInteger>((count + kMetalTgSize - 1) / kMetalTgSize);
        [active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
    }

    int ensure_gemm_scratch(id<MTLBuffer> __strong &buf, size_t bytes) {
        const size_t needed = bytes < 16 ? 16 : bytes;
        if (buf && buf.length >= needed) return HE_OK;
        buf = [device newBufferWithLength:needed options:MTLResourceStorageModePrivate];
        return buf ? HE_OK : HE_ALLOC;
    }

    MPSMatrixMultiplication *get_mps_gemm(uint64_t m, uint64_t n, uint64_t k) {
        const MpsGemmKey key{m, n, k};
        auto it = mps_cache.find(key);
        if (it != mps_cache.end()) return it->second;
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:device
             transposeLeft:NO
            transposeRight:NO
                resultRows:static_cast<NSUInteger>(m)
             resultColumns:static_cast<NSUInteger>(n)
           interiorColumns:static_cast<NSUInteger>(k)
                     alpha:1.0
                      beta:0.0];
        if (mm) mps_cache.emplace(key, mm);
        return mm;
    }

    // --- MPS Matrix Multiplication (PedanticF32, Tf32, Fp16, Bf16) ---

    int encode_matmul(const HemeSpec &s, const float *a, uint64_t a_count,
                      const float *b, uint64_t b_count, float *out) {
        id<MTLBuffer> buf_a = nil, buf_b = nil, buf_out = nil;
        NSUInteger off_a = 0, off_b = 0, off_out = 0;
        if (!resolve(a, buf_a, off_a) || !resolve(b, buf_b, off_b) ||
            !resolve(out, buf_out, off_out)) {
            return HE_INVALID;
        }

        const uint64_t m = s.rows;
        const uint64_t n = s.cols;
        const uint64_t k = s.inner;
        const uint64_t lhs_elems = m * k;
        const uint64_t rhs_elems = k * n;
        const uint64_t dst_elems = m * n;
        const uint64_t batches = s.count / dst_elems;

        id<MTLBuffer> src_a = buf_a;
        id<MTLBuffer> src_b = buf_b;
        NSUInteger src_off_a = off_a;
        NSUInteger src_off_b = off_b;
        MPSDataType dt_in = MPSDataTypeFloat32;
        size_t elem_in = sizeof(float);

        if (math_mode == HE_MATH_FP16) {
            const NSUInteger f16_row_a = [MPSMatrixDescriptor
                rowBytesForColumns:static_cast<NSUInteger>(k)
                          dataType:MPSDataTypeFloat16];
            const NSUInteger f16_row_b = [MPSMatrixDescriptor
                rowBytesForColumns:static_cast<NSUInteger>(n)
                          dataType:MPSDataTypeFloat16];
            const bool packed_f16_ok =
                (static_cast<NSUInteger>(k * 2) == f16_row_a) &&
                (static_cast<NSUInteger>(n * 2) == f16_row_b) &&
                ((k & 1ULL) == 0) && ((n & 1ULL) == 0) &&
                (batches == 1 ||
                 (((lhs_elems * 2) & 3ULL) == 0 && ((rhs_elems * 2) & 3ULL) == 0));

            if (packed_f16_ok) {
                HE_TRY(ensure_gemm_scratch(gemm_scratch_a, static_cast<size_t>(a_count) * 2));
                HE_TRY(ensure_gemm_scratch(gemm_scratch_b, static_cast<size_t>(b_count) * 2));
                HE_TRY(ensure_enc());
                [active_enc setComputePipelineState:pso_cast_f32_to_f16];
                CountParams pa{a_count, 0};
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:gemm_scratch_a offset:0 atIndex:1];
                [active_enc setBytes:&pa length:sizeof(pa) atIndex:2];
                dispatch_1d(a_count);

                CountParams pb{b_count, 0};
                [active_enc setBuffer:buf_b offset:off_b atIndex:0];
                [active_enc setBuffer:gemm_scratch_b offset:0 atIndex:1];
                [active_enc setBytes:&pb length:sizeof(pb) atIndex:2];
                dispatch_1d(b_count);

                src_a = gemm_scratch_a;
                src_b = gemm_scratch_b;
                src_off_a = 0;
                src_off_b = 0;
                dt_in = MPSDataTypeFloat16;
                elem_in = 2;
            } else {
                // Odd k/n or unaligned FP16 rowBytes/batch stride: use exact FP16-rounded FP32
                // storage so MPSMatrixDescriptor rowBytes and offsets remain 4-byte aligned.
                HE_TRY(ensure_gemm_scratch(gemm_scratch_a, static_cast<size_t>(a_count) * 4));
                HE_TRY(ensure_gemm_scratch(gemm_scratch_b, static_cast<size_t>(b_count) * 4));
                HE_TRY(ensure_enc());
                [active_enc setComputePipelineState:pso_round_f16_f32];
                CountParams pa{a_count, 0};
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:gemm_scratch_a offset:0 atIndex:1];
                [active_enc setBytes:&pa length:sizeof(pa) atIndex:2];
                dispatch_1d(a_count);

                CountParams pb{b_count, 0};
                [active_enc setBuffer:buf_b offset:off_b atIndex:0];
                [active_enc setBuffer:gemm_scratch_b offset:0 atIndex:1];
                [active_enc setBytes:&pb length:sizeof(pb) atIndex:2];
                dispatch_1d(b_count);

                src_a = gemm_scratch_a;
                src_b = gemm_scratch_b;
                src_off_a = 0;
                src_off_b = 0;
                dt_in = MPSDataTypeFloat32;
                elem_in = sizeof(float);
            }
        } else if (math_mode == HE_MATH_BF16) {
            // Round operands to exact IEEE-754 RNE BF16 stored in FP32 and accumulate in FP32
            // through MPSMatrixMultiplication (legacy MPSMatrixMultiplication rejects BFloat16).
            HE_TRY(ensure_gemm_scratch(gemm_scratch_a, static_cast<size_t>(a_count) * 4));
            HE_TRY(ensure_gemm_scratch(gemm_scratch_b, static_cast<size_t>(b_count) * 4));
            HE_TRY(ensure_enc());
            [active_enc setComputePipelineState:pso_round_bf16_f32];
            CountParams pa{a_count, 0};
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:gemm_scratch_a offset:0 atIndex:1];
            [active_enc setBytes:&pa length:sizeof(pa) atIndex:2];
            dispatch_1d(a_count);

            CountParams pb{b_count, 0};
            [active_enc setBuffer:buf_b offset:off_b atIndex:0];
            [active_enc setBuffer:gemm_scratch_b offset:0 atIndex:1];
            [active_enc setBytes:&pb length:sizeof(pb) atIndex:2];
            dispatch_1d(b_count);

            src_a = gemm_scratch_a;
            src_b = gemm_scratch_b;
            src_off_a = 0;
            src_off_b = 0;
            dt_in = MPSDataTypeFloat32;
            elem_in = sizeof(float);
        }

        end_enc();
        HE_TRY(ensure_cmd());

        auto encode_single = [&](uint64_t rows_m, NSUInteger oa, NSUInteger ob, NSUInteger oc) -> int {
            MPSMatrixMultiplication *mm = get_mps_gemm(rows_m, n, k);
            if (!mm) return HE_BLAS;
            mm.batchStart = 0;
            mm.batchSize = 1;
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(rows_m)
                                 columns:static_cast<NSUInteger>(k)
                                rowBytes:static_cast<NSUInteger>(k * elem_in)
                                dataType:dt_in];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(k)
                                 columns:static_cast<NSUInteger>(n)
                                rowBytes:static_cast<NSUInteger>(n * elem_in)
                                dataType:dt_in];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(rows_m)
                                 columns:static_cast<NSUInteger>(n)
                                rowBytes:static_cast<NSUInteger>(n * sizeof(float))
                                dataType:MPSDataTypeFloat32];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:src_a offset:oa descriptor:dA];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:src_b offset:ob descriptor:dB];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:buf_out offset:oc descriptor:dC];
            if (!mA || !mB || !mC) return HE_BLAS;
            [mm encodeToCommandBuffer:active_cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            return HE_OK;
        };

        if (batches == 1) {
            return encode_single(m, src_off_a, src_off_b, off_out);
        }

        const MetalBatchLayout layout = classify_batch_layout(s);
        if (layout == MetalBatchLayout::SharedRight && batches <= UINT64_MAX / m) {
            return encode_single(batches * m, src_off_a, src_off_b, off_out);
        }
        if (layout == MetalBatchLayout::Paired) {
            MPSMatrixMultiplication *mm = get_mps_gemm(m, n, k);
            if (!mm) return HE_BLAS;
            mm.batchStart = 0;
            mm.batchSize = static_cast<NSUInteger>(batches);
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(m)
                                 columns:static_cast<NSUInteger>(k)
                                matrices:static_cast<NSUInteger>(batches)
                                rowBytes:static_cast<NSUInteger>(k * elem_in)
                             matrixBytes:static_cast<NSUInteger>(lhs_elems * elem_in)
                                dataType:dt_in];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(k)
                                 columns:static_cast<NSUInteger>(n)
                                matrices:static_cast<NSUInteger>(batches)
                                rowBytes:static_cast<NSUInteger>(n * elem_in)
                             matrixBytes:static_cast<NSUInteger>(rhs_elems * elem_in)
                                dataType:dt_in];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(m)
                                 columns:static_cast<NSUInteger>(n)
                                matrices:static_cast<NSUInteger>(batches)
                                rowBytes:static_cast<NSUInteger>(n * sizeof(float))
                             matrixBytes:static_cast<NSUInteger>(dst_elems * sizeof(float))
                                dataType:MPSDataTypeFloat32];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:src_a offset:src_off_a descriptor:dA];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:src_b offset:src_off_b descriptor:dB];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:buf_out offset:off_out descriptor:dC];
            if (!mA || !mB || !mC) return HE_BLAS;
            [mm encodeToCommandBuffer:active_cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            return HE_OK;
        }

        for (uint64_t bi = 0; bi < batches; ++bi) {
            const NSUInteger oa =
                src_off_a + static_cast<NSUInteger>(offset(s, bi, s.left) * lhs_elems * elem_in);
            const NSUInteger ob =
                src_off_b + static_cast<NSUInteger>(offset(s, bi, s.right) * rhs_elems * elem_in);
            const NSUInteger oc =
                off_out + static_cast<NSUInteger>(bi * dst_elems * sizeof(float));
            HE_TRY(encode_single(m, oa, ob, oc));
        }
        return HE_OK;
    }

    // --- Single-operation compute dispatch ---

    int encode_op(const HemeSpec &s, const float *a, uint64_t a_count,
                  const float *b, uint64_t b_count, const float *c, float *out) {
        if (s.op >= HE_CAST) return HE_UNSUPPORTED;
        if (s.op == HE_MATMUL) {
            return encode_matmul(s, a, a_count, b, b_count, out);
        }

        id<MTLBuffer> buf_a = nil, buf_b = nil, buf_c = nil, buf_out = nil;
        NSUInteger off_a = 0, off_b = 0, off_c = 0, off_out = 0;
        if (!resolve(a, buf_a, off_a) || !resolve(out, buf_out, off_out)) return HE_INVALID;
        if (has_b_operand(s.op) && !resolve(b, buf_b, off_b)) return HE_INVALID;
        if (has_c_operand(s.op) && !resolve(c, buf_c, off_c)) return HE_INVALID;

        HE_TRY(ensure_enc());

        if (s.op == HE_COPY) {
            CountParams p{s.count, 0};
            [active_enc setComputePipelineState:pso_copy];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&p length:sizeof(p) atIndex:2];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (is_unary_op(s.op)) {
            [active_enc setComputePipelineState:pso_unary];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (is_binary_op(s.op)) {
            [active_enc setComputePipelineState:(s.rank == 0 ? pso_binary_flat : pso_binary_strided)];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_b offset:off_b atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_GATHER) {
            [active_enc setComputePipelineState:pso_gather_strided];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            [active_enc setComputePipelineState:pso_window];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_SLICE) {
            [active_enc setComputePipelineState:pso_slice];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_CONCAT) {
            [active_enc setComputePipelineState:pso_concat];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_b offset:off_b atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_PAD) {
            [active_enc setComputePipelineState:pso_pad];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_SELECT) {
            [active_enc setComputePipelineState:pso_select];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_b offset:off_b atIndex:1];
            [active_enc setBuffer:buf_c offset:off_c atIndex:2];
            [active_enc setBuffer:buf_out offset:off_out atIndex:3];
            [active_enc setBytes:&s length:sizeof(s) atIndex:4];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            [active_enc setComputePipelineState:pso_rand_uniform];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_b offset:off_b atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            if (s.inner == 1 && s.count <= kMaxReduceRows && s.cols >= 8192) {
                uint64_t parts = (s.cols + 2047) / 2048;
                if (parts > kMaxReduceParts) parts = kMaxReduceParts;
                ReducePartParams rp{s.count, s.cols, parts, s.op == HE_MEAN ? 1ULL : 0ULL};
                [active_enc setComputePipelineState:pso_reduce_part];
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:reduce_scratch_buf offset:0 atIndex:1];
                [active_enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(parts),
                                                             static_cast<NSUInteger>(s.count), 1)
                           threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];

                [active_enc setComputePipelineState:pso_reduce_finish];
                [active_enc setBuffer:reduce_scratch_buf offset:0 atIndex:0];
                [active_enc setBuffer:buf_out offset:off_out atIndex:1];
                [active_enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
            } else if (s.cols <= 32 && s.count >= 256) {
                [active_enc setComputePipelineState:pso_reduce_small_rows];
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:buf_out offset:off_out atIndex:1];
                [active_enc setBytes:&s length:sizeof(s) atIndex:2];
                dispatch_1d(s.count);
            } else {
                [active_enc setComputePipelineState:pso_reduce_sum_mean];
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:buf_out offset:off_out atIndex:1];
                [active_enc setBytes:&s length:sizeof(s) atIndex:2];
                [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
            }
            return HE_OK;
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            [active_enc setComputePipelineState:pso_log_softmax];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
            return HE_OK;
        }
        if (s.op >= HE_REDUCE_MAX && s.op <= HE_ARGMIN) {
            if (s.cols <= 32 && s.count >= 256) {
                [active_enc setComputePipelineState:pso_reduce_small_rows];
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:buf_out offset:off_out atIndex:1];
                [active_enc setBytes:&s length:sizeof(s) atIndex:2];
                dispatch_1d(s.count);
            } else {
                [active_enc setComputePipelineState:pso_reduce_ext];
                [active_enc setBuffer:buf_a offset:off_a atIndex:0];
                [active_enc setBuffer:buf_out offset:off_out atIndex:1];
                [active_enc setBytes:&s length:sizeof(s) atIndex:2];
                [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
            }
            return HE_OK;
        }
        if (s.op == HE_GATHER_AXIS) {
            [active_enc setComputePipelineState:pso_gather_axis];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_b offset:off_b atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_SCATTER_ADD) {
            CountParams cp{s.count, 0};
            [active_enc setComputePipelineState:pso_copy];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&cp length:sizeof(cp) atIndex:2];
            dispatch_1d(s.count);

            const uint64_t work = s.rows * s.cols * s.inner;
            CountParams wp{work, 0};
            [active_enc setComputePipelineState:pso_scatter_add];
            [active_enc setBuffer:buf_b offset:off_b atIndex:0];
            [active_enc setBuffer:buf_c offset:off_c atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            [active_enc setBytes:&wp length:sizeof(wp) atIndex:4];
            dispatch_1d(work);
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            [active_enc setComputePipelineState:pso_index_select];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_b offset:off_b atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            dispatch_1d(s.count);
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            CountParams cp{s.count, 0};
            [active_enc setComputePipelineState:pso_copy];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&cp length:sizeof(cp) atIndex:2];
            dispatch_1d(s.count);

            const uint64_t work = s.rows * s.cols * s.inner;
            CountParams wp{work, 0};
            [active_enc setComputePipelineState:pso_index_add];
            [active_enc setBuffer:buf_b offset:off_b atIndex:0];
            [active_enc setBuffer:buf_c offset:off_c atIndex:1];
            [active_enc setBuffer:buf_out offset:off_out atIndex:2];
            [active_enc setBytes:&s length:sizeof(s) atIndex:3];
            [active_enc setBytes:&wp length:sizeof(wp) atIndex:4];
            dispatch_1d(work);
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            [active_enc setComputePipelineState:pso_topk_indices];
            [active_enc setBuffer:buf_a offset:off_a atIndex:0];
            [active_enc setBuffer:buf_out offset:off_out atIndex:1];
            [active_enc setBytes:&s length:sizeof(s) atIndex:2];
            [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slices), 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
            return HE_OK;
        }
        return HE_INVALID;
    }

    static bool is_external(const MetalScheduleState &st, uint64_t slot_id, uint64_t start) {
        return slot_id < start || (slot_id < st.count && st.slots[slot_id].spec.op == HE_LEAF);
    }

    // --- Fused kernel matchers and dispatchers ---

    bool try_fuse_layernorm_fwd(MetalScheduleState &st, uint64_t &i, int &rc) {
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_MEAN || s0.inner != 1 || s0.cols == 0 || s0.count == 0) return false;
        const uint64_t rows = s0.count;
        const uint64_t cols = s0.cols;
        const uint64_t total = rows * cols;
        const uint64_t x_slot = s0.a;

        uint64_t idx[9];
        idx[0] = i;
        for (unsigned k = 1; k < 9; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const auto &s1 = st.slots[idx[1]].spec;
        const auto &s2 = st.slots[idx[2]].spec;
        const auto &s3 = st.slots[idx[3]].spec;
        const auto &s4 = st.slots[idx[4]].spec;
        const auto &s5 = st.slots[idx[5]].spec;
        const auto &s6 = st.slots[idx[6]].spec;
        const auto &s7 = st.slots[idx[7]].spec;
        const auto &s8 = st.slots[idx[8]].spec;

        if (!is_col_bcast_2d(s1, HE_SUB, rows, cols) || s1.a != x_slot || s1.b != idx[0]) return false;
        if (!is_flat_unary_op(s2, HE_SQUARE, total) || s2.a != idx[1]) return false;
        if (s3.op != HE_MEAN || s3.a != idx[2] || s3.count != rows || s3.cols != cols || s3.inner != 1)
            return false;
        if (!is_right_scalar_op(s4, HE_ADD, rows) || s4.a != idx[3] || !is_external(st, s4.b, i))
            return false;
        if (!is_flat_unary_op(s5, HE_SQRT, rows) || s5.a != idx[4]) return false;
        if (!is_col_bcast_2d(s6, HE_DIV, rows, cols) || s6.a != idx[1] || s6.b != idx[5]) return false;
        if (!is_row_bcast_2d(s7, HE_MUL, rows, cols) || s7.a != idx[6] || !is_external(st, s7.b, i))
            return false;
        if (!is_row_bcast_2d(s8, HE_ADD, rows, cols) || s8.a != idx[7] || !is_external(st, s8.b, i))
            return false;

        id<MTLBuffer> bx = nil, beps = nil, bgam = nil, bbet = nil, bout = nil;
        NSUInteger ox = 0, oeps = 0, ogam = 0, obet = 0, oout = 0;
        if (!resolve(st.slots[x_slot].data, bx, ox) ||
            !resolve(st.slots[s4.b].data, beps, oeps) ||
            !resolve(st.slots[s7.b].data, bgam, ogam) ||
            !resolve(st.slots[s8.b].data, bbet, obet) ||
            !resolve(st.slots[idx[8]].data, bout, oout)) {
            return false;
        }

        id<MTLBuffer> ibuf[8];
        NSUInteger ioff[8];
        bool need_write[8];
        for (unsigned k = 0; k < 8; ++k) {
            need_write[k] = !st.dead_after(idx[k], idx[8]);
            if (need_write[k]) {
                if (!resolve(st.slots[idx[k]].data, ibuf[k], ioff[k])) return false;
            } else {
                ibuf[k] = bout;
                ioff[k] = oout;
            }
        }

        uint32_t write_mask = 0u;
        for (unsigned k = 0; k < 8; ++k) {
            if (need_write[k]) {
                write_mask |= (1u << k);
            } else {
                st.elide_if_dead(idx[k], idx[8]);
            }
        }

        rc = ensure_enc();
        if (rc != HE_OK) return true;
        LayerNormParams lp{rows, cols, write_mask, 0u};
        [active_enc setComputePipelineState:pso_layernorm_fwd];
        [active_enc setBuffer:bx offset:ox atIndex:0];
        [active_enc setBuffer:beps offset:oeps atIndex:1];
        [active_enc setBuffer:bgam offset:ogam atIndex:2];
        [active_enc setBuffer:bbet offset:obet atIndex:3];
        [active_enc setBuffer:bout offset:oout atIndex:4];
        for (unsigned k = 0; k < 8; ++k) {
            [active_enc setBuffer:ibuf[k] offset:ioff[k] atIndex:(5 + k)];
        }
        [active_enc setBytes:&lp length:sizeof(lp) atIndex:13];
        [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
        i = idx[8] + 1;
        return true;
    }

    bool try_fuse_rmsnorm_fwd(MetalScheduleState &st, uint64_t &i, int &rc) {
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_unary_op(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t x_slot = s0.a;
        const uint64_t total = s0.count;

        uint64_t idx[6];
        idx[0] = i;
        for (unsigned k = 1; k < 6; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const auto &s1 = st.slots[idx[1]].spec;
        const auto &s2 = st.slots[idx[2]].spec;
        const auto &s3 = st.slots[idx[3]].spec;
        const auto &s4 = st.slots[idx[4]].spec;
        const auto &s5 = st.slots[idx[5]].spec;

        if (s1.op != HE_MEAN || s1.a != idx[0] || s1.inner != 1 || s1.cols == 0 ||
            s1.count == 0 || s1.count * s1.cols != total) {
            return false;
        }
        const uint64_t rows = s1.count;
        const uint64_t cols = s1.cols;
        if (!is_right_scalar_op(s2, HE_ADD, rows) || s2.a != idx[1] || !is_external(st, s2.b, i))
            return false;
        if (!is_flat_unary_op(s3, HE_RSQRT, rows) || s3.a != idx[2]) return false;
        if (!is_col_bcast_2d(s4, HE_MUL, rows, cols) || s4.a != x_slot || s4.b != idx[3]) return false;
        if (!is_row_bcast_2d(s5, HE_MUL, rows, cols) || s5.a != idx[4] || !is_external(st, s5.b, i))
            return false;

        id<MTLBuffer> bx = nil, beps = nil, bsc = nil, bout = nil;
        NSUInteger ox = 0, oeps = 0, osc = 0, oout = 0;
        if (!resolve(st.slots[x_slot].data, bx, ox) ||
            !resolve(st.slots[s2.b].data, beps, oeps) ||
            !resolve(st.slots[s5.b].data, bsc, osc) ||
            !resolve(st.slots[idx[5]].data, bout, oout)) {
            return false;
        }

        id<MTLBuffer> ibuf[5];
        NSUInteger ioff[5];
        bool need_write[5];
        for (unsigned k = 0; k < 5; ++k) {
            need_write[k] = !st.dead_after(idx[k], idx[5]);
            if (need_write[k]) {
                if (!resolve(st.slots[idx[k]].data, ibuf[k], ioff[k])) return false;
            } else {
                ibuf[k] = bout;
                ioff[k] = oout;
            }
        }

        uint32_t write_mask = 0u;
        for (unsigned k = 0; k < 5; ++k) {
            if (need_write[k]) {
                write_mask |= (1u << k);
            } else {
                st.elide_if_dead(idx[k], idx[5]);
            }
        }

        rc = ensure_enc();
        if (rc != HE_OK) return true;
        RmsNormParams rp{rows, cols, write_mask, 0u};
        [active_enc setComputePipelineState:pso_rmsnorm_fwd];
        [active_enc setBuffer:bx offset:ox atIndex:0];
        [active_enc setBuffer:beps offset:oeps atIndex:1];
        [active_enc setBuffer:bsc offset:osc atIndex:2];
        [active_enc setBuffer:bout offset:oout atIndex:3];
        for (unsigned k = 0; k < 5; ++k) {
            [active_enc setBuffer:ibuf[k] offset:ioff[k] atIndex:(4 + k)];
        }
        [active_enc setBytes:&rp length:sizeof(rp) atIndex:9];
        [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
        i = idx[5] + 1;
        return true;
    }

    bool try_fuse_scale_mask_softmax(MetalScheduleState &st, uint64_t &i, int &rc) {
        const auto &s0 = st.slots[i].spec;
        if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
        const uint64_t x_slot = s0.a;
        const uint64_t scale_slot = s0.b;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;

        const auto &s1 = st.slots[n1].spec;
        bool has_mask = false;
        uint64_t mask_slot = 0, mask_rows = 1;
        uint64_t ls_slot = n1, exp_slot = 0;

        if (s1.op == HE_ADD && s1.a == i && s1.count == s0.count) {
            const uint64_t n2 = st.next_op(n1 + 1);
            const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
            if (n3 >= st.count) return false;
            const auto &s2 = st.slots[n2].spec;
            const auto &s3 = st.slots[n3].spec;
            if (s2.op != HE_LOG_SOFTMAX || s2.a != n1 || s2.inner != 1 ||
                !is_flat_unary_op(s3, HE_EXP, s0.count) || s3.a != n2) {
                return false;
            }
            const uint64_t rows = s2.count / s2.cols;
            if (s1.rank == 2 && s1.left[0] == s1.dims[1] && s1.left[1] == 1 &&
                s1.right[0] == 0 && s1.right[1] == 1 && s1.dims[1] % s2.cols == 0) {
                mask_rows = s1.dims[1] / s2.cols;
            } else if (is_flat_binary_op(s1, HE_ADD, s0.count)) {
                mask_rows = rows;
            } else {
                return false;
            }
            has_mask = true;
            mask_slot = s1.b;
            if (!is_external(st, mask_slot, i)) return false;
            ls_slot = n2;
            exp_slot = n3;
        } else if (s1.op == HE_LOG_SOFTMAX && s1.a == i && s1.inner == 1) {
            const uint64_t n2 = st.next_op(n1 + 1);
            if (n2 >= st.count || !is_flat_unary_op(st.slots[n2].spec, HE_EXP, s0.count) ||
                st.slots[n2].spec.a != n1) {
                return false;
            }
            ls_slot = n1;
            exp_slot = n2;
        } else {
            return false;
        }

        const auto &ls = st.slots[ls_slot].spec;
        const uint64_t cols = ls.cols;
        const uint64_t rows = ls.count / cols;

        id<MTLBuffer> bx = nil, bsc = nil, bmask = nil, bexp = nil;
        NSUInteger ox = 0, osc = 0, omask = 0, oexp = 0;
        if (!resolve(st.slots[x_slot].data, bx, ox) ||
            !resolve(st.slots[scale_slot].data, bsc, osc) ||
            !resolve(st.slots[exp_slot].data, bexp, oexp)) {
            return false;
        }
        if (has_mask) {
            if (!resolve(st.slots[mask_slot].data, bmask, omask)) return false;
        } else {
            bmask = bx;
            omask = ox;
        }

        const bool write_scaled = !st.dead_after(i, exp_slot);
        const bool write_masked = has_mask && !st.dead_after(n1, exp_slot);
        const bool write_log = !st.dead_after(ls_slot, exp_slot);

        id<MTLBuffer> b_scaled = bexp, b_masked = bexp, b_log = bexp;
        NSUInteger o_scaled = oexp, o_masked = oexp, o_log = oexp;
        if (write_scaled && !resolve(st.slots[i].data, b_scaled, o_scaled)) return false;
        if (write_masked && !resolve(st.slots[n1].data, b_masked, o_masked)) return false;
        if (write_log && !resolve(st.slots[ls_slot].data, b_log, o_log)) return false;

        if (!write_scaled) st.elide_if_dead(i, exp_slot);
        if (has_mask && !write_masked) st.elide_if_dead(n1, exp_slot);
        if (!write_log) st.elide_if_dead(ls_slot, exp_slot);

        uint32_t flags = 1u;
        if (has_mask) flags |= 2u;
        if (write_scaled) flags |= 4u;
        if (write_masked) flags |= 8u;
        if (write_log) flags |= 16u;

        rc = ensure_enc();
        if (rc != HE_OK) return true;
        SoftmaxFusedParams sp{rows, cols, mask_rows, flags, 0u};
        [active_enc setComputePipelineState:pso_softmax_fused];
        [active_enc setBuffer:bx offset:ox atIndex:0];
        [active_enc setBuffer:bsc offset:osc atIndex:1];
        [active_enc setBuffer:bmask offset:omask atIndex:2];
        [active_enc setBuffer:bexp offset:oexp atIndex:3];
        [active_enc setBuffer:b_scaled offset:o_scaled atIndex:4];
        [active_enc setBuffer:b_masked offset:o_masked atIndex:5];
        [active_enc setBuffer:b_log offset:o_log atIndex:6];
        [active_enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
        i = exp_slot + 1;
        return true;
    }

    bool try_fuse_softmax(MetalScheduleState &st, uint64_t &i, int &rc) {
        const auto &s = st.slots[i].spec;
        if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !is_flat_unary_op(st.slots[n1].spec, HE_EXP, s.count) ||
            st.slots[n1].spec.a != i) {
            return false;
        }
        const uint64_t x_slot = s.a;
        const uint64_t cols = s.cols;
        const uint64_t rows = s.count / cols;

        id<MTLBuffer> bx = nil, bexp = nil;
        NSUInteger ox = 0, oexp = 0;
        if (!resolve(st.slots[x_slot].data, bx, ox) ||
            !resolve(st.slots[n1].data, bexp, oexp)) {
            return false;
        }

        const bool write_log = !st.dead_after(i, n1);
        id<MTLBuffer> b_log = bexp;
        NSUInteger o_log = oexp;
        if (write_log && !resolve(st.slots[i].data, b_log, o_log)) return false;
        if (!write_log) st.elide_if_dead(i, n1);

        const uint32_t flags = write_log ? 16u : 0u;
        rc = ensure_enc();
        if (rc != HE_OK) return true;
        SoftmaxFusedParams sp{rows, cols, 1ULL, flags, 0u};
        [active_enc setComputePipelineState:pso_softmax_fused];
        [active_enc setBuffer:bx offset:ox atIndex:0];
        [active_enc setBuffer:bx offset:ox atIndex:1];
        [active_enc setBuffer:bx offset:ox atIndex:2];
        [active_enc setBuffer:bexp offset:oexp atIndex:3];
        [active_enc setBuffer:bexp offset:oexp atIndex:4];
        [active_enc setBuffer:bexp offset:oexp atIndex:5];
        [active_enc setBuffer:b_log offset:o_log atIndex:6];
        [active_enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [active_enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(kMetalTgSize, 1, 1)];
        i = n1 + 1;
        return true;
    }

    bool try_fuse_adam_powers(MetalScheduleState &st, uint64_t &i, int &rc) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_binary_op(s0, HE_MUL, 1)) return false;
        const uint64_t k1 = st.next_op(i + 1);
        const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 >= st.count) return false;
        const auto &s1 = st.slots[k1].spec;
        const auto &s2 = st.slots[k2].spec;
        const auto &s3 = st.slots[k3].spec;
        if (!is_flat_binary_op(s1, HE_SUB, 1) || s1.b != i || !is_external(st, s1.a, i) ||
            !is_flat_binary_op(s2, HE_MUL, 1) || !is_external(st, s2.a, i) ||
            !is_external(st, s2.b, i) ||
            !is_flat_binary_op(s3, HE_SUB, 1) || s3.b != k2 || s1.a != s3.a) {
            return false;
        }
        id<MTLBuffer> bp1 = nil, bb1 = nil, bone = nil, bp2 = nil, bb2 = nil;
        id<MTLBuffer> bp1o = nil, bc1o = nil, bp2o = nil, bc2o = nil;
        NSUInteger op1 = 0, ob1 = 0, oone = 0, op2 = 0, ob2 = 0;
        NSUInteger op1o = 0, oc1o = 0, op2o = 0, oc2o = 0;
        if (!resolve(st.slots[s0.a].data, bp1, op1) ||
            !resolve(st.slots[s0.b].data, bb1, ob1) ||
            !resolve(st.slots[s1.a].data, bone, oone) ||
            !resolve(st.slots[s2.a].data, bp2, op2) ||
            !resolve(st.slots[s2.b].data, bb2, ob2) ||
            !resolve(st.slots[i].data, bp1o, op1o) ||
            !resolve(st.slots[k1].data, bc1o, oc1o) ||
            !resolve(st.slots[k2].data, bp2o, op2o) ||
            !resolve(st.slots[k3].data, bc2o, oc2o)) {
            return false;
        }
        const bool chk1 = st.consume_update_check(i);
        const bool chk2 = st.consume_update_check(k2);
        const uint32_t flags = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);

        rc = ensure_enc();
        if (rc != HE_OK) return true;
        AdamPowersParams pp{flags, 0u};
        [active_enc setComputePipelineState:pso_adam_powers];
        [active_enc setBuffer:bp1 offset:op1 atIndex:0];
        [active_enc setBuffer:bb1 offset:ob1 atIndex:1];
        [active_enc setBuffer:bone offset:oone atIndex:2];
        [active_enc setBuffer:bp2 offset:op2 atIndex:3];
        [active_enc setBuffer:bb2 offset:ob2 atIndex:4];
        [active_enc setBuffer:bp1o offset:op1o atIndex:5];
        [active_enc setBuffer:bc1o offset:oc1o atIndex:6];
        [active_enc setBuffer:bp2o offset:op2o atIndex:7];
        [active_enc setBuffer:bc2o offset:oc2o atIndex:8];
        [active_enc setBuffer:invalid_buf offset:0 atIndex:9];
        [active_enc setBytes:&pp length:sizeof(pp) atIndex:10];
        [active_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        i = k3 + 1;
        return true;
    }

    bool try_fuse_adam_step(MetalScheduleState &st, uint64_t &i, int &rc) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_unary_op(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t n = s0.count;

        uint64_t idx[16];
        idx[0] = i;
        unsigned got = 1;
        while (got < 16) {
            const uint64_t nxt = st.next_op(idx[got - 1] + 1);
            if (nxt >= st.count) break;
            idx[got++] = nxt;
        }
        if (got < 14) return false;

        const uint64_t grad = s0.a;
        const auto &o1 = st.slots[idx[1]].spec;
        const auto &o2 = st.slots[idx[2]].spec;
        const auto &o3 = st.slots[idx[3]].spec;
        const auto &o4 = st.slots[idx[4]].spec;
        const auto &o5 = st.slots[idx[5]].spec;
        const auto &o6 = st.slots[idx[6]].spec;
        const auto &o7 = st.slots[idx[7]].spec;
        const auto &o8 = st.slots[idx[8]].spec;
        const auto &o9 = st.slots[idx[9]].spec;
        const auto &o10 = st.slots[idx[10]].spec;
        const auto &o11 = st.slots[idx[11]].spec;
        const bool head_ok =
            is_right_scalar_op(o1, HE_MUL, n) && o1.a == grad && is_external(st, o1.b, i) &&
            is_right_scalar_op(o2, HE_MUL, n) && o2.a == idx[0] && is_external(st, o2.b, i) &&
            is_right_scalar_op(o3, HE_MUL, n) && is_external(st, o3.a, i) && is_external(st, o3.b, i) &&
            is_flat_binary_op(o4, HE_ADD, n) && o4.a == idx[3] && o4.b == idx[1] &&
            is_right_scalar_op(o5, HE_MUL, n) && is_external(st, o5.a, i) && is_external(st, o5.b, i) &&
            is_flat_binary_op(o6, HE_ADD, n) && o6.a == idx[5] && o6.b == idx[2] &&
            is_right_scalar_op(o7, HE_DIV, n) && o7.a == idx[4] && is_external(st, o7.b, i) &&
            is_right_scalar_op(o8, HE_DIV, n) && o8.a == idx[6] && is_external(st, o8.b, i) &&
            is_flat_unary_op(o9, HE_SQRT, n) && o9.a == idx[8] &&
            is_right_scalar_op(o10, HE_ADD, n) && o10.a == idx[9] && is_external(st, o10.b, i) &&
            is_flat_binary_op(o11, HE_DIV, n) && o11.a == idx[7] && o11.b == idx[10];
        if (!head_ok) return false;

        bool matched = false;
        bool has_wd = false;
        uint64_t end_pos = 0, w_slot = 0, lr_slot = 0, wd_slot = 0, w_out_slot = 0;
        const auto &o12 = st.slots[idx[12]].spec;
        const auto &o13 = st.slots[idx[13]].spec;
        if (is_right_scalar_op(o12, HE_MUL, n) && o12.a == idx[11] && is_external(st, o12.b, i) &&
            is_flat_binary_op(o13, HE_SUB, n) && o13.b == idx[12] && is_external(st, o13.a, i)) {
            w_slot = o13.a;
            lr_slot = o12.b;
            w_out_slot = idx[13];
            end_pos = idx[13];
            matched = true;
        } else if (got == 16) {
            const auto &o14 = st.slots[idx[14]].spec;
            const auto &o15 = st.slots[idx[15]].spec;
            if (is_right_scalar_op(o12, HE_MUL, n) && is_external(st, o12.a, i) &&
                is_external(st, o12.b, i) &&
                is_flat_binary_op(o13, HE_ADD, n) && o13.a == idx[11] && o13.b == idx[12] &&
                is_right_scalar_op(o14, HE_MUL, n) && o14.a == idx[13] && is_external(st, o14.b, i) &&
                is_flat_binary_op(o15, HE_SUB, n) && o15.a == o12.a && o15.b == idx[14]) {
                w_slot = o15.a;
                wd_slot = o12.b;
                lr_slot = o14.b;
                w_out_slot = idx[15];
                end_pos = idx[15];
                has_wd = true;
                matched = true;
            }
        }
        if (!matched) return false;

        const unsigned total_ops = has_wd ? 16u : 14u;
        for (unsigned k = 0; k + 1 < total_ops; ++k) {
            if (k == 4 || k == 6) continue;
            if (!st.dead_after(idx[k], end_pos)) return false;
        }

        id<MTLBuffer> bg = nil, bmi = nil, bvi = nil, bwi = nil;
        id<MTLBuffer> bmo = nil, bvo = nil, bwo = nil;
        id<MTLBuffer> ba1 = nil, ba2 = nil, bb1 = nil, bb2 = nil;
        id<MTLBuffer> bc1 = nil, bc2 = nil, beps = nil, blr = nil, bwd = nil;
        NSUInteger og = 0, omi = 0, ovi = 0, owi = 0, omo = 0, ovo = 0, owo = 0;
        NSUInteger oa1 = 0, oa2 = 0, ob1 = 0, ob2 = 0, oc1 = 0, oc2 = 0, oeps = 0, olr = 0, owd = 0;
        if (!resolve(st.slots[grad].data, bg, og) ||
            !resolve(st.slots[o3.a].data, bmi, omi) ||
            !resolve(st.slots[o5.a].data, bvi, ovi) ||
            !resolve(st.slots[w_slot].data, bwi, owi) ||
            !resolve(st.slots[idx[4]].data, bmo, omo) ||
            !resolve(st.slots[idx[6]].data, bvo, ovo) ||
            !resolve(st.slots[w_out_slot].data, bwo, owo) ||
            !resolve(st.slots[o1.b].data, ba1, oa1) ||
            !resolve(st.slots[o2.b].data, ba2, oa2) ||
            !resolve(st.slots[o3.b].data, bb1, ob1) ||
            !resolve(st.slots[o5.b].data, bb2, ob2) ||
            !resolve(st.slots[o7.b].data, bc1, oc1) ||
            !resolve(st.slots[o8.b].data, bc2, oc2) ||
            !resolve(st.slots[o10.b].data, beps, oeps) ||
            !resolve(st.slots[lr_slot].data, blr, olr)) {
            return false;
        }
        if (has_wd) {
            if (!resolve(st.slots[wd_slot].data, bwd, owd)) return false;
        } else {
            bwd = blr;
            owd = olr;
        }

        for (unsigned k = 0; k + 1 < total_ops; ++k) {
            if (k == 4 || k == 6) continue;
            st.elide_if_dead(idx[k], end_pos);
        }
        const bool chk_m = st.consume_update_check(idx[4]);
        const bool chk_v = st.consume_update_check(idx[6]);
        const bool chk_w = st.consume_update_check(w_out_slot);
        const uint32_t flags = (has_wd ? 1u : 0u) | (chk_m ? 2u : 0u) |
                               (chk_v ? 4u : 0u) | (chk_w ? 8u : 0u);

        rc = ensure_enc();
        if (rc != HE_OK) return true;
        AdamParams ap{n, flags, 0u};
        [active_enc setComputePipelineState:pso_adam_step];
        [active_enc setBuffer:bg offset:og atIndex:0];
        [active_enc setBuffer:bmi offset:omi atIndex:1];
        [active_enc setBuffer:bvi offset:ovi atIndex:2];
        [active_enc setBuffer:bwi offset:owi atIndex:3];
        [active_enc setBuffer:bmo offset:omo atIndex:4];
        [active_enc setBuffer:bvo offset:ovo atIndex:5];
        [active_enc setBuffer:bwo offset:owo atIndex:6];
        [active_enc setBuffer:ba1 offset:oa1 atIndex:7];
        [active_enc setBuffer:ba2 offset:oa2 atIndex:8];
        [active_enc setBuffer:bb1 offset:ob1 atIndex:9];
        [active_enc setBuffer:bb2 offset:ob2 atIndex:10];
        [active_enc setBuffer:bc1 offset:oc1 atIndex:11];
        [active_enc setBuffer:bc2 offset:oc2 atIndex:12];
        [active_enc setBuffer:beps offset:oeps atIndex:13];
        [active_enc setBuffer:blr offset:olr atIndex:14];
        [active_enc setBuffer:bwd offset:owd atIndex:15];
        [active_enc setBuffer:invalid_buf offset:0 atIndex:16];
        [active_enc setBytes:&ap length:sizeof(ap) atIndex:17];
        dispatch_1d(n);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_sgd_step(MetalScheduleState &st, uint64_t &i, int &rc) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
        const uint64_t n = s0.count;

        const uint64_t k1 = st.next_op(i + 1);
        if (k1 >= st.count) return false;
        const auto &s1 = st.slots[k1].spec;

        auto dispatch_sgd = [&](uint64_t grad_s, uint64_t m_in_s, uint64_t w_in_s,
                                uint64_t m_out_s, uint64_t w_out_s, uint64_t beta_s,
                                uint64_t lr_s, uint64_t wd_s, bool has_mom, bool has_wd,
                                const uint64_t *elide_list, unsigned elide_n,
                                uint64_t end_pos) -> bool {
            id<MTLBuffer> bg = nil, bmi = nil, bwi = nil, bmo = nil, bwo = nil;
            id<MTLBuffer> bbeta = nil, blr = nil, bwd = nil;
            NSUInteger og = 0, omi = 0, owi = 0, omo = 0, owo = 0, obeta = 0, olr = 0, owd = 0;
            if (!resolve(st.slots[grad_s].data, bg, og) ||
                !resolve(st.slots[w_in_s].data, bwi, owi) ||
                !resolve(st.slots[w_out_s].data, bwo, owo) ||
                !resolve(st.slots[lr_s].data, blr, olr)) {
                return false;
            }
            if (has_mom) {
                if (!resolve(st.slots[m_in_s].data, bmi, omi) ||
                    !resolve(st.slots[m_out_s].data, bmo, omo) ||
                    !resolve(st.slots[beta_s].data, bbeta, obeta)) {
                    return false;
                }
            } else {
                bmi = bg; omi = og;
                bmo = bwo; omo = owo;
                bbeta = blr; obeta = olr;
            }
            if (has_wd) {
                if (!resolve(st.slots[wd_s].data, bwd, owd)) return false;
            } else {
                bwd = blr; owd = olr;
            }

            for (unsigned e = 0; e < elide_n; ++e) st.elide_if_dead(elide_list[e], end_pos);
            const bool chk_m = has_mom ? st.consume_update_check(m_out_s) : false;
            const bool chk_w = st.consume_update_check(w_out_s);
            const uint32_t flags = (has_mom ? 1u : 0u) | (chk_m ? 2u : 0u) |
                                   (chk_w ? 4u : 0u) | (has_wd ? 8u : 0u);

            rc = ensure_enc();
            if (rc != HE_OK) return true;
            SgdParams sp{n, flags, 0u};
            [active_enc setComputePipelineState:pso_sgd_step];
            [active_enc setBuffer:bg offset:og atIndex:0];
            [active_enc setBuffer:bmi offset:omi atIndex:1];
            [active_enc setBuffer:bwi offset:owi atIndex:2];
            [active_enc setBuffer:bmo offset:omo atIndex:3];
            [active_enc setBuffer:bwo offset:owo atIndex:4];
            [active_enc setBuffer:bbeta offset:obeta atIndex:5];
            [active_enc setBuffer:blr offset:olr atIndex:6];
            [active_enc setBuffer:bwd offset:owd atIndex:7];
            [active_enc setBuffer:invalid_buf offset:0 atIndex:8];
            [active_enc setBytes:&sp length:sizeof(sp) atIndex:9];
            dispatch_1d(n);
            i = end_pos + 1;
            return true;
        };

        // Case 1: Plain SGD (step = mul(g, lr); w_next = sub(w, step))
        if (is_flat_binary_op(s1, HE_SUB, n) && s1.b == i && is_external(st, s1.a, i) &&
            st.dead_after(i, k1)) {
            const uint64_t el[1] = {i};
            return dispatch_sgd(s0.a, 0, s1.a, 0, k1, 0, s0.b, 0, false, false, el, 1, k1);
        }

        const uint64_t k2 = st.next_op(k1 + 1);
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 >= st.count) return false;
        const auto &s2 = st.slots[k2].spec;
        const auto &s3 = st.slots[k3].spec;

        // Case 2: Plain SGD + decoupled weight decay
        // (pen = mul(w, wd); delta = add(g, pen); step = mul(delta, lr); w_next = sub(w, step))
        if (is_flat_binary_op(s1, HE_ADD, n) && s1.b == i && is_external(st, s1.a, i) &&
            is_right_scalar_op(s2, HE_MUL, n) && s2.a == k1 && is_external(st, s2.b, i) &&
            is_flat_binary_op(s3, HE_SUB, n) && s3.a == s0.a && s3.b == k2 &&
            st.dead_after(i, k3) && st.dead_after(k1, k3) && st.dead_after(k2, k3)) {
            const uint64_t el[3] = {i, k1, k2};
            return dispatch_sgd(s1.a, 0, s0.a, 0, k3, 0, s2.b, s0.b, false, true, el, 3, k3);
        }

        // Case 3: SGD + momentum
        // (hist = mul(m, beta); m_next = add(hist, g); step = mul(m_next, lr); w_next = sub(w, step))
        if (is_flat_binary_op(s1, HE_ADD, n) && s1.a == i && is_external(st, s1.b, i) &&
            is_right_scalar_op(s2, HE_MUL, n) && s2.a == k1 && is_external(st, s2.b, i) &&
            is_flat_binary_op(s3, HE_SUB, n) && s3.b == k2 && is_external(st, s3.a, i) &&
            st.dead_after(i, k3) && st.dead_after(k2, k3)) {
            const uint64_t el[2] = {i, k2};
            return dispatch_sgd(s1.b, s0.a, s3.a, k1, k3, s0.b, s2.b, 0, true, false, el, 2, k3);
        }

        // Case 4: SGD + momentum + decoupled weight decay
        const uint64_t k4 = st.next_op(k3 + 1);
        const uint64_t k5 = k4 < st.count ? st.next_op(k4 + 1) : st.count;
        if (k5 < st.count) {
            const auto &s4 = st.slots[k4].spec;
            const auto &s5 = st.slots[k5].spec;
            if (is_flat_binary_op(s1, HE_ADD, n) && s1.a == i && is_external(st, s1.b, i) &&
                is_right_scalar_op(s2, HE_MUL, n) && is_external(st, s2.a, i) &&
                is_external(st, s2.b, i) &&
                is_flat_binary_op(s3, HE_ADD, n) && s3.a == k1 && s3.b == k2 &&
                is_right_scalar_op(s4, HE_MUL, n) && s4.a == k3 && is_external(st, s4.b, i) &&
                is_flat_binary_op(s5, HE_SUB, n) && s5.a == s2.a && s5.b == k4 &&
                st.dead_after(i, k5) && st.dead_after(k2, k5) &&
                st.dead_after(k3, k5) && st.dead_after(k4, k5)) {
                const uint64_t el[4] = {i, k2, k3, k4};
                return dispatch_sgd(s1.b, s0.a, s2.a, k1, k5, s0.b, s4.b, s2.b, true, true, el, 4, k5);
            }
        }
        return false;
    }

    // --- Schedule execution ---

    template <class Fn>
    int replay(ReplayKey, Fn &&fn) { return fn(); }

    void record_forward_mask(uint64_t count, uint8_t phase, const std::vector<uint8_t> &mask) {
        for (auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                fm.elided = mask;
                return;
            }
        }
        forward_masks.push_back(ForwardMask{count, phase, mask});
    }

    bool slot_elided(uint64_t count, uint8_t phase, uint64_t slot_id) const {
        if (pool_active) return false;
        for (const auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                return slot_id < fm.elided.size() && fm.elided[slot_id] != 0;
            }
        }
        return false;
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase) {
        const bool allow_fusion = !pool_active && elide_dead;
        MetalScheduleState st(slots, count, training, allow_fusion, updates, changes, objective);

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF) {
                ++i;
                continue;
            }
            if (allow_fusion) {
                int rc = HE_OK;
                if (try_fuse_layernorm_fwd(st, i, rc) ||
                    try_fuse_rmsnorm_fwd(st, i, rc) ||
                    try_fuse_scale_mask_softmax(st, i, rc) ||
                    try_fuse_softmax(st, i, rc) ||
                    try_fuse_adam_powers(st, i, rc) ||
                    try_fuse_adam_step(st, i, rc) ||
                    try_fuse_sgd_step(st, i, rc)) {
                    HE_TRY(rc);
                    continue;
                }
            }
            const bool has_b = has_b_operand(s.op);
            const bool has_c = has_c_operand(s.op);
            const float *pa = slots[s.a].data;
            const uint64_t a_count = slots[s.a].spec.count;
            const float *pb = has_b ? slots[s.b].data : nullptr;
            const uint64_t b_count = has_b ? slots[s.b].spec.count : 0;
            const float *pc = has_c ? slots[s.c].data : nullptr;
            HE_TRY(encode_op(s, pa, a_count, pb, b_count, pc, slots[i].data));
            ++i;
        }

        if (!training && allow_fusion) {
            record_forward_mask(count, fwd_phase, st.elided_slots);
        }

        if (training) {
            HE_TRY(ensure_enc());
            [active_enc setComputePipelineState:pso_finite];
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (st.checked[src]) continue;
                id<MTLBuffer> buf_src = nil;
                NSUInteger off_src = 0;
                if (!resolve(slots[src].data, buf_src, off_src)) return HE_INVALID;
                CountParams fp{slots[src].spec.count, 0};
                [active_enc setBuffer:buf_src offset:off_src atIndex:0];
                [active_enc setBuffer:invalid_buf offset:0 atIndex:1];
                [active_enc setBytes:&fp length:sizeof(fp) atIndex:2];
                dispatch_1d(fp.count);
            }

            id<MTLBuffer> buf_obj = nil;
            NSUInteger off_obj = 0;
            if (!resolve(slots[objective].data, buf_obj, off_obj)) return HE_INVALID;
            [active_enc setComputePipelineState:pso_pack_validation];
            [active_enc setBuffer:invalid_buf offset:0 atIndex:0];
            [active_enc setBuffer:buf_obj offset:off_obj atIndex:1];
            [active_enc setBuffer:val_buf offset:0 atIndex:2];
            [active_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        @autoreleasepool {
            HE_TRY(sync());
            HE_TRY(execute_schedule(slots, count, false, true, nullptr, 0, 0, phase));
            commit_cmd();
            return HE_OK;
        }
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        @autoreleasepool {
            HE_TRY(sync());
            HE_TRY(execute_schedule(slots, count, false, false, nullptr, 0, 0, 0));
            commit_cmd();
            return HE_OK;
        }
    }

    int begin_profile(const Slot *, uint64_t) { return sync(); }

    int profile_step(const Slot *slots, uint64_t, const HemeSpec &s,
                     const float *a, const float *b, const float *c, float *out,
                     uint64_t *elapsed_ns) {
        @autoreleasepool {
            HE_TRY(sync());
            const uint64_t a_count = slots[s.a].spec.count;
            const uint64_t b_count = has_b_operand(s.op) ? slots[s.b].spec.count : 0;
            const auto t0 = std::chrono::steady_clock::now();
            HE_TRY(encode_op(s, a, a_count, b, b_count, c, out));
            id<MTLCommandBuffer> cmd = active_cmd;
            commit_cmd();
            HE_TRY(sync());
            const auto t1 = std::chrono::steady_clock::now();
            const double gpu_s = cmd ? (cmd.GPUEndTime - cmd.GPUStartTime) : 0.0;
            if (gpu_s > 0.0) {
                *elapsed_ns = static_cast<uint64_t>(gpu_s * 1.0e9 + 0.5);
            } else {
                *elapsed_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            }
            return HE_OK;
        }
    }

    static int allreduce_mean(Metal **, float **, size_t, uint64_t) {
        return HE_UNSUPPORTED;
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        @autoreleasepool {
            HE_TRY(sync());
            *static_cast<int32_t *>(invalid_buf.contents) = 0;
            HE_TRY(execute_schedule(slots, size, true, true, updates, changes, objective, 0));
            commit_cmd();
            return HE_OK;
        }
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        const auto *hv = static_cast<const HostValidation *>(val_buf.contents);
        *loss = hv->loss;
        return hv->failed ? HE_NONFINITE : HE_OK;
    }
};

} // namespace
} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Metal>::api();
}
