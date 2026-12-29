// Apple Metal + MetalPerformanceShaders (MPS) native ABI v2 backend for Heme.
// Compiles embedded MSL kernels at runtime via MTLDevice::newLibraryWithSource
// and batches each forward()/train() schedule into a single MTLCommandBuffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "../../cuda/native/engine.hpp"
#include "metal_kernels.inc"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace heme {
namespace {

static_assert(sizeof(HemeSpec) == (10 + 3 * HEME_RANK) * sizeof(uint64_t),
              "HemeSpec layout must match MetalSpec in kernels.metal");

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

    // Compute pipelines for all Heme ABI v2 ops.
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
    id<MTLComputePipelineState> pso_round_bf16_f32 = nil;
    id<MTLComputePipelineState> pso_finite = nil;
    id<MTLComputePipelineState> pso_pack_validation = nil;

    // Active batched command buffer and compute encoder.
    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;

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
            pso_round_bf16_f32    = make_pipeline(@"round_f32_to_bf16_in_f32_kernel");
            pso_finite            = make_pipeline(@"finite_kernel");
            pso_pack_validation   = make_pipeline(@"pack_validation_kernel");

            if (!pso_unary || !pso_binary_flat || !pso_binary_strided || !pso_gather_strided ||
                !pso_copy || !pso_window || !pso_slice || !pso_concat || !pso_pad ||
                !pso_select || !pso_rand_uniform || !pso_reduce_sum_mean || !pso_reduce_part ||
                !pso_reduce_finish || !pso_reduce_small_rows || !pso_log_softmax ||
                !pso_reduce_ext || !pso_gather_axis || !pso_scatter_add || !pso_index_select ||
                !pso_index_add || !pso_topk_indices || !pso_cast_f32_to_f16 ||
                !pso_round_bf16_f32 || !pso_finite || !pso_pack_validation) {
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
        if (!opt || opt->math_mode > HE_MATH_BF16 || opt->enable_buffer_pool > 1) return HE_INVALID;
        math_mode = opt->math_mode;
        return HE_OK;
    }

    void set_pool_active(bool active) { pool_active = active; }
    void invalidate_caches() {}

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
        if (active_cmd) {
            [active_cmd commit];
        }
    }

    int sync() {
        if (active_enc) {
            [active_enc endEncoding];
            active_enc = nil;
            if (active_cmd) [active_cmd commit];
        }
        if (active_cmd) {
            [active_cmd waitUntilCompleted];
            const MTLCommandBufferStatus st = active_cmd.status;
            active_cmd = nil;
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
        } else if (math_mode == HE_MATH_BF16) {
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

    // --- Schedule execution ---

    template <class Fn>
    int replay(ReplayKey, Fn &&fn) { return fn(); }

    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int execute_slots(const Slot *slots, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF) continue;
            const bool has_b = has_b_operand(s.op);
            const bool has_c = has_c_operand(s.op);
            const float *pa = slots[s.a].data;
            const uint64_t a_count = slots[s.a].spec.count;
            const float *pb = has_b ? slots[s.b].data : nullptr;
            const uint64_t b_count = has_b ? slots[s.b].spec.count : 0;
            const float *pc = has_c ? slots[s.c].data : nullptr;
            HE_TRY(encode_op(s, pa, a_count, pb, b_count, pc, slots[i].data));
        }
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t) {
        @autoreleasepool {
            HE_TRY(sync());
            HE_TRY(execute_slots(slots, count));
            commit_cmd();
            return HE_OK;
        }
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_forward(slots, count, 0);
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        @autoreleasepool {
            HE_TRY(sync());
            *static_cast<int32_t *>(invalid_buf.contents) = 0;
            HE_TRY(execute_slots(slots, size));

            HE_TRY(ensure_enc());
            [active_enc setComputePipelineState:pso_finite];
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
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
