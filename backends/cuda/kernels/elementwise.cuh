// Elementwise, broadcast, transpose, head-permute, sliding-window, finiteness,
// and native FP16/BF16 vectorized CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

enum FlatMode : uint8_t {
    FLAT_UNARY = 0,
    FLAT_BINARY = 1,
    FLAT_RIGHT_SCALAR = 2,
    FLAT_LEFT_SCALAR = 3,
    FLAT_FILL = 4
};

// General fallback for strided gathers, arbitrary-rank broadcasts and sliding windows.
__global__ void map_kernel(HemeSpec spec, const float * __restrict__ a,
                           const float * __restrict__ b, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = pointwise_basic(spec, i, a, b);
    }
}

// Contiguous float4-vectorized unary, binary, scalar-broadcast and fill operations (basic subset).
// Hoists FlatMode outside the inner loop and uses read-only ldg4 loads.
__global__ void flat_map_kernel(uint64_t op, uint64_t count, FlatMode mode,
                                const float * __restrict__ a, const float * __restrict__ b,
                                float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const bool need_a4 = mode == FLAT_UNARY || mode == FLAT_BINARY || mode == FLAT_RIGHT_SCALAR;
    const bool need_b4 = mode == FLAT_BINARY || mode == FLAT_LEFT_SCALAR;
    const bool vec = quads > 0 && aligned16(out) && (!need_a4 || aligned16(a)) &&
                     (!need_b4 || aligned16(b));
    const float sa = (mode == FLAT_LEFT_SCALAR || mode == FLAT_FILL) ? a[0] : 0.0f;
    const float sb = mode == FLAT_RIGHT_SCALAR ? b[0] : 0.0f;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;

    auto eval_scalar = [&](uint64_t i) -> float {
        if (mode == FLAT_FILL) return sa;
        if (mode == FLAT_UNARY) return apply_unary_basic(op, a[i]);
        if (mode == FLAT_BINARY) return apply_binary_basic(op, a[i], b[i]);
        if (mode == FLAT_RIGHT_SCALAR) return apply_binary_basic(op, a[i], sb);
        return apply_binary_basic(op, sa, b[i]);
    };

    if (vec) {
        float4 *dst = reinterpret_cast<float4 *>(out);
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        const float4 *pb = reinterpret_cast<const float4 *>(b);
        if (mode == FLAT_FILL) {
            const float4 r = {sa, sa, sa, sa};
            for (uint64_t i = tid; i < quads; i += stride) dst[i] = r;
        } else if (mode == FLAT_UNARY) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = ldg4(&pa[i]);
                dst[i] = {apply_unary_basic(op, x.x), apply_unary_basic(op, x.y),
                          apply_unary_basic(op, x.z), apply_unary_basic(op, x.w)};
            }
        } else if (mode == FLAT_BINARY) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = ldg4(&pa[i]), y = ldg4(&pb[i]);
                dst[i] = {apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                          apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)};
            }
        } else if (mode == FLAT_RIGHT_SCALAR) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = ldg4(&pa[i]);
                dst[i] = {apply_binary_basic(op, x.x, sb), apply_binary_basic(op, x.y, sb),
                          apply_binary_basic(op, x.z, sb), apply_binary_basic(op, x.w, sb)};
            }
        } else {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 y = ldg4(&pb[i]);
                dst[i] = {apply_binary_basic(op, sa, y.x), apply_binary_basic(op, sa, y.y),
                          apply_binary_basic(op, sa, y.z), apply_binary_basic(op, sa, y.w)};
            }
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = eval_scalar(i);
        return;
    }

    for (uint64_t i = tid; i < count; i += stride) out[i] = eval_scalar(i);
}

// Vectorized zero-spill extended unary kernels (transcendentals isolated from algebraic ops).
__global__ void ext_unary_simple_kernel(uint64_t op, uint64_t count,
                                        const float * __restrict__ a, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(a) && aligned16(out)) {
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = ldg4(&pa[i]);
            po[i] = {apply_unary_ext_simple(op, x.x), apply_unary_ext_simple(op, x.y),
                     apply_unary_ext_simple(op, x.z), apply_unary_ext_simple(op, x.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride)
            out[i] = apply_unary_ext_simple(op, a[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = apply_unary_ext_simple(op, a[i]);
}

__global__ void sin_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(a) && aligned16(out)) {
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = ldg4(&pa[i]);
            po[i] = {sinf(x.x), sinf(x.y), sinf(x.z), sinf(x.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = sinf(a[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = sinf(a[i]);
}

__global__ void cos_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(a) && aligned16(out)) {
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = ldg4(&pa[i]);
            po[i] = {cosf(x.x), cosf(x.y), cosf(x.z), cosf(x.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = cosf(a[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = cosf(a[i]);
}

__global__ void erf_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(a) && aligned16(out)) {
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = ldg4(&pa[i]);
            po[i] = {erff(x.x), erff(x.y), erff(x.z), erff(x.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = erff(a[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = erff(a[i]);
}

__global__ void gelu_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    constexpr float inv_sqrt2 = 0.70710678118654752440f;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    auto g1 = [](float x) -> float { return 0.5f * x * (1.0f + erff(x * inv_sqrt2)); };
    if (quads > 0 && aligned16(a) && aligned16(out)) {
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = ldg4(&pa[i]);
            po[i] = {g1(x.x), g1(x.y), g1(x.z), g1(x.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = g1(a[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = g1(a[i]);
}

// Vectorized zero-spill extended binary kernels (Min/Max/Eq/Ne/Lt/Le/Gt/Ge and dedicated Pow).
__global__ void ext_binary_simple_kernel(HemeSpec spec, const float * __restrict__ a,
                                         const float * __restrict__ b, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (spec.rank == 0) {
        const uint64_t quads = spec.count >> 2;
        if (quads > 0 && aligned16(a) && aligned16(b) && aligned16(out)) {
            const float4 *pa = reinterpret_cast<const float4 *>(a);
            const float4 *pb = reinterpret_cast<const float4 *>(b);
            float4 *po = reinterpret_cast<float4 *>(out);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = ldg4(&pa[i]), y = ldg4(&pb[i]);
                po[i] = {apply_binary_ext_simple(spec.op, x.x, y.x),
                         apply_binary_ext_simple(spec.op, x.y, y.y),
                         apply_binary_ext_simple(spec.op, x.z, y.z),
                         apply_binary_ext_simple(spec.op, x.w, y.w)};
            }
            const uint64_t tail = quads << 2;
            for (uint64_t i = tail + tid; i < spec.count; i += stride)
                out[i] = apply_binary_ext_simple(spec.op, a[i], b[i]);
            return;
        }
    }
    for (uint64_t i = tid; i < spec.count; i += stride) {
        uint64_t la = 0, lb = 0;
        offsets(spec, i, la, lb);
        out[i] = apply_binary_ext_simple(spec.op, a[la], b[lb]);
    }
}

__global__ void pow_map_kernel(HemeSpec spec, const float * __restrict__ a,
                               const float * __restrict__ b, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (spec.rank == 0) {
        const uint64_t quads = spec.count >> 2;
        if (quads > 0 && aligned16(a) && aligned16(b) && aligned16(out)) {
            const float4 *pa = reinterpret_cast<const float4 *>(a);
            const float4 *pb = reinterpret_cast<const float4 *>(b);
            float4 *po = reinterpret_cast<float4 *>(out);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = ldg4(&pa[i]), y = ldg4(&pb[i]);
                po[i] = {powf(x.x, y.x), powf(x.y, y.y), powf(x.z, y.z), powf(x.w, y.w)};
            }
            const uint64_t tail = quads << 2;
            for (uint64_t i = tail + tid; i < spec.count; i += stride)
                out[i] = powf(a[i], b[i]);
            return;
        }
    }
    for (uint64_t i = tid; i < spec.count; i += stride) {
        uint64_t la = 0, lb = 0;
        offsets(spec, i, la, lb);
        out[i] = powf(a[la], b[lb]);
    }
}

// Vectorized mixed-precision FP32 -> FP16 / BF16 device cast kernels (float4 -> uint64_t).
__global__ void f32_to_f16_kernel(uint64_t count, const float * __restrict__ src,
                                  uint16_t * __restrict__ dst) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(src) && aligned8(dst)) {
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        uint64_t *pd = reinterpret_cast<uint64_t *>(dst);
        for (uint64_t i = tid; i < quads; i += stride) {
            pd[i] = pack4_f16_bf16<false>(ldg4(&ps[i]));
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) dst[i] = f32_to_f16_rne(src[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) dst[i] = f32_to_f16_rne(src[i]);
}

__global__ void f32_to_bf16_kernel(uint64_t count, const float * __restrict__ src,
                                   uint16_t * __restrict__ dst) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(src) && aligned8(dst)) {
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        uint64_t *pd = reinterpret_cast<uint64_t *>(dst);
        for (uint64_t i = tid; i < quads; i += stride) {
            pd[i] = pack4_f16_bf16<true>(ldg4(&ps[i]));
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) dst[i] = f32_to_bf16_rne(src[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) dst[i] = f32_to_bf16_rne(src[i]);
}

// 2D broadcast where left is contiguous [rows, cols] and right broadcasts
// along rows (col_bcast == false: right[col]) or columns (col_bcast == true: right[row]).
// For row broadcasts, hoist b[q] into registers across multiple rows per thread.
__global__ void broadcast2d_vec4_kernel(uint64_t op, uint64_t rows, uint64_t quads,
                                        bool col_bcast, const float * __restrict__ a,
                                        const float * __restrict__ b, float * __restrict__ out) {
    const float4 *pa = reinterpret_cast<const float4 *>(a);
    float4 *dst = reinterpret_cast<float4 *>(out);
    if (!col_bcast) {
        const float4 *pb4 = reinterpret_cast<const float4 *>(b);
        const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 y = ldg4(&pb4[q]);
            for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
                 r += r_stride) {
                const uint64_t idx = r * quads + q;
                const float4 x = ldg4(&pa[idx]);
                dst[idx] = {apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                            apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)};
            }
        }
        return;
    }
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float bv = b[r];
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 x = ldg4(&pa[base + q]);
            dst[base + q] = {apply_binary_basic(op, x.x, bv), apply_binary_basic(op, x.y, bv),
                             apply_binary_basic(op, x.z, bv), apply_binary_basic(op, x.w, bv)};
        }
    }
}

// Batched 2D matrix transpose: input [batches, dst_cols, dst_rows] -> output [batches, dst_rows, dst_cols].
// Interior full-tile fast path avoids per-element bounds branches.
__global__ void transpose_kernel(uint64_t batches, uint64_t dst_rows, uint64_t dst_cols,
                                 const float * __restrict__ x, float * __restrict__ out) {
    __shared__ float tile[32][33];
    const uint64_t plane = dst_rows * dst_cols;
    const uint64_t bx_r = uint64_t(blockIdx.x) * 32;
    const uint64_t by_c = uint64_t(blockIdx.y) * 32;
    const uint64_t r_in = bx_r + threadIdx.x;
    const uint64_t c_out = by_c + threadIdx.x;
    const uint64_t c_base = by_c + threadIdx.y;
    const uint64_t r_base = bx_r + threadIdx.y;
    const bool full_tile = (bx_r + 32 <= dst_rows) && (by_c + 32 <= dst_cols);
    const bool r_in_ok = r_in < dst_rows;
    const bool c_out_ok = c_out < dst_cols;
    for (uint64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        const float *src = x + batch * plane;
        float *dst = out + batch * plane;
        if (full_tile) {
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                tile[threadIdx.y + k][threadIdx.x] = src[(c_base + k) * dst_rows + r_in];
            }
            __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                dst[(r_base + k) * dst_cols + c_out] = tile[threadIdx.x][threadIdx.y + k];
            }
        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                const uint64_t c_in = c_base + k;
                if (r_in_ok && c_in < dst_cols)
                    tile[threadIdx.y + k][threadIdx.x] = src[c_in * dst_rows + r_in];
            }
            __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                const uint64_t r_out = r_base + k;
                if (r_out < dst_rows && c_out_ok)
                    dst[r_out * dst_cols + c_out] = tile[threadIdx.x][threadIdx.y + k];
            }
        }
        if (batch + gridDim.z < batches) __syncthreads();
    }
}

// Dedicated [0, 2, 1, 3] permute: input [d0, d2, d1, d3] -> output [d0, d1, d2, d3].
// Zero integer divisions; float4-vectorized along contiguous inner d3 when divisible by 4.
template <typename T>
__device__ inline void permute_0213_impl(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t inner,
                                         const T * __restrict__ x, T * __restrict__ out) {
    for (uint64_t i0 = blockIdx.z; i0 < d0; i0 += gridDim.z) {
        for (uint64_t i1 = blockIdx.y; i1 < d1; i1 += gridDim.y) {
            for (uint64_t i2 = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; i2 < d2;
                 i2 += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t src_base = ((i0 * d2 + i2) * d1 + i1) * inner;
                const uint64_t dst_base = ((i0 * d1 + i1) * d2 + i2) * inner;
                for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x)
                    out[dst_base + c] = x[src_base + c];
            }
        }
    }
}

__global__ void permute_0213_kernel(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                                    const float * __restrict__ x, float * __restrict__ out) {
    if ((d3 & 3) == 0 && aligned16(x) && aligned16(out)) {
        permute_0213_impl(d0, d1, d2, d3 >> 2,
                          reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        permute_0213_impl(d0, d1, d2, d3, x, out);
    }
}

// Dedicated NHWC unfold: [B, H, W, C] -> [B, out_r, out_c, kh, kw, C].
// Zero integer divisions; float4-vectorized along contiguous channels C when divisible by 4.
template <typename T, bool General>
__device__ HEME_FORCEINLINE void unfold_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                             uint64_t out_r, uint64_t out_c,
                                             uint64_t kh, uint64_t kw,
                                             uint64_t stride_h, uint64_t stride_w,
                                             uint64_t pad_h, uint64_t pad_w,
                                             uint64_t dil_h, uint64_t dil_w,
                                             const T * __restrict__ x, T * __restrict__ out) {
    if constexpr (!General) {
        (void)stride_w; (void)pad_w; (void)dil_h; (void)dil_w;
    }
    const T zero{};
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t oh = blockIdx.y; oh < out_r; oh += gridDim.y) {
            for (uint64_t ow = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ow < out_c;
                 ow += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t patch_base = ((b * out_r + oh) * out_c + ow) * kh * kw * inner;
                uint64_t k_off = 0;
                for (uint64_t dy = 0; dy < kh; ++dy) {
                    const uint64_t y_pad = General ? (oh * stride_h + dy * dil_h)
                                                   : (oh * stride_h + dy);
                    const bool y_ok = y_pad >= pad_h && (y_pad - pad_h) < H;
                    const uint64_t row_base = y_ok ? (b * H + (y_pad - pad_h)) * W : 0;
                    for (uint64_t dx = 0; dx < kw; ++dx) {
                        const uint64_t x_pad = General ? (ow * stride_w + dx * dil_w)
                                                       : (ow * stride_h + dx);
                        const uint64_t pw = General ? pad_w : pad_h;
                        const bool in_bounds = y_ok && x_pad >= pw && (x_pad - pw) < W;
                        const uint64_t src_base = in_bounds ? (row_base + (x_pad - pw)) * inner : 0;
                        for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x)
                            out[patch_base + k_off + c] = in_bounds ? x[src_base + c] : zero;
                        k_off += inner;
                    }
                }
            }
        }
    }
}

__global__ void unfold_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                              uint64_t out_r, uint64_t out_c,
                              uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad,
                              const float * __restrict__ x, float * __restrict__ out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        unfold_impl<float4, false>(B, H, W, C >> 2, out_r, out_c, kh, kw,
                                   stride, stride, pad, pad, 1, 1,
                                   reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        unfold_impl<float, false>(B, H, W, C, out_r, out_c, kh, kw,
                                  stride, stride, pad, pad, 1, 1, x, out);
    }
}

__global__ void unfold_general_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                                      uint64_t out_r, uint64_t out_c,
                                      uint64_t kh, uint64_t kw,
                                      uint64_t stride_h, uint64_t stride_w,
                                      uint64_t pad_h, uint64_t pad_w,
                                      uint64_t dil_h, uint64_t dil_w,
                                      const float * __restrict__ x, float * __restrict__ out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        unfold_impl<float4, true>(B, H, W, C >> 2, out_r, out_c, kh, kw,
                                  stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                                  reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        unfold_impl<float, true>(B, H, W, C, out_r, out_c, kh, kw,
                                 stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
    }
}

// Dedicated NHWC fold: [B, out_r, out_c, kh, kw, C] -> [B, H, W, C].
// One thread owns each output pixel/channel group (zero atomics), stride==1 specialized with zero divisions.
template <typename T, bool General>
__device__ HEME_FORCEINLINE void fold_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                           uint64_t out_r, uint64_t out_c,
                                           uint64_t kh, uint64_t kw,
                                           uint64_t stride_h, uint64_t stride_w,
                                           uint64_t pad_h, uint64_t pad_w,
                                           uint64_t dil_h, uint64_t dil_w,
                                           const T * __restrict__ x, T * __restrict__ out) {
    if constexpr (!General) {
        (void)stride_w; (void)pad_w; (void)dil_h; (void)dil_w;
    }
    const uint64_t patch_stride = kh * kw;
    const uint64_t sw = General ? stride_w : stride_h;
    const uint64_t pw = General ? pad_w : pad_h;
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t iy = blockIdx.y; iy < H; iy += gridDim.y) {
            const uint64_t yp = iy + pad_h;
            for (uint64_t ix = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ix < W;
                 ix += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t xp = ix + pw;
                const uint64_t dst_base = ((b * H + iy) * W + ix) * inner;
                for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x) {
                    T sum{};
                    for (uint64_t dy = kh; dy-- > 0;) {
                        const uint64_t dy_d = General ? (dy * dil_h) : dy;
                        if (dy_d > yp) continue;
                        const uint64_t ydiff = yp - dy_d;
                        uint64_t r = ydiff;
                        if constexpr (General) {
                            if (ydiff % stride_h) continue;
                            r = ydiff / stride_h;
                        } else if (stride_h != 1) {
                            if (ydiff % stride_h) continue;
                            r = ydiff / stride_h;
                        }
                        if (r >= out_r) continue;
                        const uint64_t r_base = (b * out_r + r) * out_c;
                        for (uint64_t dx = kw; dx-- > 0;) {
                            const uint64_t dx_d = General ? (dx * dil_w) : dx;
                            if (dx_d > xp) continue;
                            const uint64_t xdiff = xp - dx_d;
                            uint64_t col = xdiff;
                            if constexpr (General) {
                                if (xdiff % sw) continue;
                                col = xdiff / sw;
                            } else if (stride_h != 1) {
                                if (xdiff % stride_h) continue;
                                col = xdiff / stride_h;
                            }
                            if (col >= out_c) continue;
                            const uint64_t p_idx =
                                ((r_base + col) * patch_stride + dy * kw + dx) * inner + c;
                            const T v = x[p_idx];
                            if constexpr (std::is_same_v<T, float4>) {
                                sum.x += v.x;
                                sum.y += v.y;
                                sum.z += v.z;
                                sum.w += v.w;
                            } else {
                                sum += v;
                            }
                        }
                    }
                    out[dst_base + c] = sum;
                }
            }
        }
    }
}

__global__ void fold_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                            uint64_t out_r, uint64_t out_c,
                            uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad,
                            const float * __restrict__ x, float * __restrict__ out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        fold_impl<float4, false>(B, H, W, C >> 2, out_r, out_c, kh, kw,
                                 stride, stride, pad, pad, 1, 1,
                                 reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        fold_impl<float, false>(B, H, W, C, out_r, out_c, kh, kw,
                                stride, stride, pad, pad, 1, 1, x, out);
    }
}

__global__ void fold_general_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                                    uint64_t out_r, uint64_t out_c,
                                    uint64_t kh, uint64_t kw,
                                    uint64_t stride_h, uint64_t stride_w,
                                    uint64_t pad_h, uint64_t pad_w,
                                    uint64_t dil_h, uint64_t dil_w,
                                    const float * __restrict__ x, float * __restrict__ out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        fold_impl<float4, true>(B, H, W, C >> 2, out_r, out_c, kh, kw,
                                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                                reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        fold_impl<float, true>(B, H, W, C, out_r, out_c, kh, kw,
                               stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
    }
}

// Vectorized finiteness check: float4 ldg4 + hoisted thread-local flag (at most 1 atomicExch/thread).
__global__ void finite_kernel(const float * __restrict__ x, uint64_t n, int *invalid) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    bool bad = false;
    const uint64_t quads = n >> 2;
    if (quads > 0 && aligned16(x)) {
        const float4 *px = reinterpret_cast<const float4 *>(x);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = ldg4(&px[i]);
            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) bad = true;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            if (!isfinite(x[i])) bad = true;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            if (!isfinite(x[i])) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

// --- Native FP16 / BF16 vectorized elementwise, broadcast, transpose, and head-permute kernels ---
// Eliminates 3-4 F32 staging cast kernels per op when storage_dtype is F16 or BF16!

__device__ HEME_FORCEINLINE float apply_unary_half_fast(uint64_t op, float x) {
    if (op == HE_SILU) {
        const float z = expf(-fabsf(x));
        const float s = x >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
        return x * s;
    }
    if (op == HE_GELU) {
        constexpr float inv_sqrt2 = 0.70710678118654752440f;
        return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
    }
    if (op == HE_ABS) return fabsf(x);
    if (op == HE_RSQRT) return 1.0f / sqrtf(x);
    return apply_unary_basic(op, x);
}

template <bool IsBf16>
__global__ void flat_map_half_kernel(uint64_t op, uint64_t count, FlatMode mode,
                                     const void * __restrict__ a_raw,
                                     const void * __restrict__ b_raw,
                                     uint32_t scalar_dtype,
                                     uint16_t * __restrict__ out) {
    auto dec1 = [](uint16_t h) -> float { return IsBf16 ? bf16_to_f32(h) : f16_to_f32(h); };
    auto enc1 = [](float v) -> uint16_t { return IsBf16 ? f32_to_bf16_rne(v) : f32_to_f16_rne(v); };

    const uint16_t *a = static_cast<const uint16_t *>(a_raw);
    const uint16_t *b = static_cast<const uint16_t *>(b_raw);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    const bool need_a4 = mode == FLAT_UNARY || mode == FLAT_BINARY || mode == FLAT_RIGHT_SCALAR;
    const bool need_b4 = mode == FLAT_BINARY || mode == FLAT_LEFT_SCALAR;
    const bool vec = quads > 0 && aligned8(out) && (!need_a4 || aligned8(a)) &&
                     (!need_b4 || aligned8(b));
    const float sa = (mode == FLAT_LEFT_SCALAR || mode == FLAT_FILL)
                         ? load_scalar_as_f32(a_raw, scalar_dtype, 0) : 0.0f;
    const float sb = (mode == FLAT_RIGHT_SCALAR)
                         ? load_scalar_as_f32(b_raw, scalar_dtype, 0) : 0.0f;
    const uint16_t fill_h = (mode == FLAT_FILL) ? enc1(sa) : uint16_t(0);

    auto eval_scalar = [&](uint64_t i) -> uint16_t {
        if (mode == FLAT_FILL) return fill_h;
        if (mode == FLAT_UNARY) return enc1(apply_unary_half_fast(op, dec1(a[i])));
        if (mode == FLAT_BINARY) return enc1(apply_binary_basic(op, dec1(a[i]), dec1(b[i])));
        if (mode == FLAT_RIGHT_SCALAR) return enc1(apply_binary_basic(op, dec1(a[i]), sb));
        return enc1(apply_binary_basic(op, sa, dec1(b[i])));
    };

    if (vec) {
        const uint64_t *pa = reinterpret_cast<const uint64_t *>(a);
        const uint64_t *pb = reinterpret_cast<const uint64_t *>(b);
        uint64_t *po = reinterpret_cast<uint64_t *>(out);
        if (mode == FLAT_FILL) {
            const uint64_t h = fill_h;
            const uint64_t r = h | (h << 16) | (h << 32) | (h << 48);
            for (uint64_t i = tid; i < quads; i += stride) po[i] = r;
        } else if (mode == FLAT_UNARY) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = unpack4_f16_bf16<IsBf16>(ldg_u64(&pa[i]));
                po[i] = pack4_f16_bf16<IsBf16>({
                    apply_unary_half_fast(op, x.x), apply_unary_half_fast(op, x.y),
                    apply_unary_half_fast(op, x.z), apply_unary_half_fast(op, x.w)});
            }
        } else if (mode == FLAT_BINARY) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = unpack4_f16_bf16<IsBf16>(ldg_u64(&pa[i]));
                const float4 y = unpack4_f16_bf16<IsBf16>(ldg_u64(&pb[i]));
                po[i] = pack4_f16_bf16<IsBf16>({
                    apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                    apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)});
            }
        } else if (mode == FLAT_RIGHT_SCALAR) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 x = unpack4_f16_bf16<IsBf16>(ldg_u64(&pa[i]));
                po[i] = pack4_f16_bf16<IsBf16>({
                    apply_binary_basic(op, x.x, sb), apply_binary_basic(op, x.y, sb),
                    apply_binary_basic(op, x.z, sb), apply_binary_basic(op, x.w, sb)});
            }
        } else {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 y = unpack4_f16_bf16<IsBf16>(ldg_u64(&pb[i]));
                po[i] = pack4_f16_bf16<IsBf16>({
                    apply_binary_basic(op, sa, y.x), apply_binary_basic(op, sa, y.y),
                    apply_binary_basic(op, sa, y.z), apply_binary_basic(op, sa, y.w)});
            }
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = eval_scalar(i);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = eval_scalar(i);
}

template <bool IsBf16>
__global__ void broadcast2d_half_kernel(uint64_t op, uint64_t rows, uint64_t quads,
                                        bool col_bcast, const uint16_t * __restrict__ a,
                                        const uint16_t * __restrict__ b,
                                        uint16_t * __restrict__ out) {
    const uint64_t *pa = reinterpret_cast<const uint64_t *>(a);
    uint64_t *dst = reinterpret_cast<uint64_t *>(out);
    if (!col_bcast) {
        const uint64_t *pb = reinterpret_cast<const uint64_t *>(b);
        const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 y = unpack4_f16_bf16<IsBf16>(ldg_u64(&pb[q]));
            for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
                 r += r_stride) {
                const uint64_t idx = r * quads + q;
                const float4 x = unpack4_f16_bf16<IsBf16>(ldg_u64(&pa[idx]));
                dst[idx] = pack4_f16_bf16<IsBf16>({
                    apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                    apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)});
            }
        }
        return;
    }
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float bv = IsBf16 ? bf16_to_f32(b[r]) : f16_to_f32(b[r]);
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 x = unpack4_f16_bf16<IsBf16>(ldg_u64(&pa[base + q]));
            dst[base + q] = pack4_f16_bf16<IsBf16>({
                apply_binary_basic(op, x.x, bv), apply_binary_basic(op, x.y, bv),
                apply_binary_basic(op, x.z, bv), apply_binary_basic(op, x.w, bv)});
        }
    }
}

// Native 16-bit (FP16 / BF16) batched 2D matrix transpose (2x less HBM traffic, zero casts!).
__global__ void transpose_half_kernel(uint64_t batches, uint64_t dst_rows, uint64_t dst_cols,
                                      const uint16_t * __restrict__ x,
                                      uint16_t * __restrict__ out) {
    __shared__ uint16_t tile[32][33];
    const uint64_t plane = dst_rows * dst_cols;
    const uint64_t bx_r = uint64_t(blockIdx.x) * 32;
    const uint64_t by_c = uint64_t(blockIdx.y) * 32;
    const uint64_t r_in = bx_r + threadIdx.x;
    const uint64_t c_out = by_c + threadIdx.x;
    const uint64_t c_base = by_c + threadIdx.y;
    const uint64_t r_base = bx_r + threadIdx.y;
    const bool full_tile = (bx_r + 32 <= dst_rows) && (by_c + 32 <= dst_cols);
    const bool r_in_ok = r_in < dst_rows;
    const bool c_out_ok = c_out < dst_cols;
    for (uint64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        const uint16_t *src = x + batch * plane;
        uint16_t *dst = out + batch * plane;
        if (full_tile) {
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                tile[threadIdx.y + k][threadIdx.x] = src[(c_base + k) * dst_rows + r_in];
            }
            __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                dst[(r_base + k) * dst_cols + c_out] = tile[threadIdx.x][threadIdx.y + k];
            }
        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                const uint64_t c_in = c_base + k;
                if (r_in_ok && c_in < dst_cols)
                    tile[threadIdx.y + k][threadIdx.x] = src[c_in * dst_rows + r_in];
            }
            __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
            for (unsigned k = 0; k < 32; k += 8) {
                const uint64_t r_out = r_base + k;
                if (r_out < dst_rows && c_out_ok)
                    dst[r_out * dst_cols + c_out] = tile[threadIdx.x][threadIdx.y + k];
            }
        }
        if (batch + gridDim.z < batches) __syncthreads();
    }
}

// Native 16-bit (FP16 / BF16) [0, 2, 1, 3] head permute (64-bit vectorized along d3).
__global__ void permute_0213_half_kernel(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                                         const uint16_t * __restrict__ x,
                                         uint16_t * __restrict__ out) {
    if ((d3 & 3) == 0 && aligned8(x) && aligned8(out)) {
        permute_0213_impl(d0, d1, d2, d3 >> 2,
                          reinterpret_cast<const uint64_t *>(x),
                          reinterpret_cast<uint64_t *>(out));
    } else {
        permute_0213_impl(d0, d1, d2, d3, x, out);
    }
}

} // namespace heme
