// Elementwise, broadcast, transpose, head-permute, sliding-window, and finiteness CUDA kernels.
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
__global__ void map_kernel(HemeSpec spec, const float *a, const float *b, float *out) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < spec.count;
         i += gridDim.x * blockDim.x) {
        out[i] = pointwise_basic(spec, i, a, b);
    }
}

// Contiguous float4-vectorized unary, binary, scalar-broadcast and fill operations (basic subset).
__global__ void flat_map_kernel(uint64_t op, uint64_t count, FlatMode mode,
                                const float *a, const float *b, float *out) {
    const uint64_t quads = count >> 2;
    const bool need_a4 = mode == FLAT_UNARY || mode == FLAT_BINARY || mode == FLAT_RIGHT_SCALAR;
    const bool need_b4 = mode == FLAT_BINARY || mode == FLAT_LEFT_SCALAR;
    const bool vec = quads > 0 && aligned16(out) && (!need_a4 || aligned16(a)) &&
                     (!need_b4 || aligned16(b));
    const float sa = (mode == FLAT_LEFT_SCALAR || mode == FLAT_FILL) ? a[0] : 0.0f;
    const float sb = mode == FLAT_RIGHT_SCALAR ? b[0] : 0.0f;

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
        const float4 *pb = mode == FLAT_BINARY ? reinterpret_cast<const float4 *>(b) : nullptr;
        for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < quads;
             i += gridDim.x * blockDim.x) {
            float4 r{};
            if (mode == FLAT_FILL) {
                r = {sa, sa, sa, sa};
            } else if (mode == FLAT_UNARY) {
                const float4 x = pa[i];
                r = {apply_unary_basic(op, x.x), apply_unary_basic(op, x.y),
                     apply_unary_basic(op, x.z), apply_unary_basic(op, x.w)};
            } else if (mode == FLAT_BINARY) {
                const float4 x = pa[i], y = pb[i];
                r = {apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                     apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)};
            } else if (mode == FLAT_RIGHT_SCALAR) {
                const float4 x = pa[i];
                r = {apply_binary_basic(op, x.x, sb), apply_binary_basic(op, x.y, sb),
                     apply_binary_basic(op, x.z, sb), apply_binary_basic(op, x.w, sb)};
            } else {
                const float4 y = reinterpret_cast<const float4 *>(b)[i];
                r = {apply_binary_basic(op, sa, y.x), apply_binary_basic(op, sa, y.y),
                     apply_binary_basic(op, sa, y.z), apply_binary_basic(op, sa, y.w)};
            }
            dst[i] = r;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += gridDim.x * blockDim.x) {
            out[i] = eval_scalar(i);
        }
        return;
    }

    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        out[i] = eval_scalar(i);
    }
}

// Lightweight zero-spill extended unary kernels (transcendentals isolated from algebraic ops).
__global__ void ext_unary_simple_kernel(uint64_t op, uint64_t count,
                                        const float * __restrict__ a, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = apply_unary_ext_simple(op, a[i]);
    }
}

__global__ void sin_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = sinf(a[i]);
    }
}

__global__ void cos_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = cosf(a[i]);
    }
}

__global__ void erf_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = erff(a[i]);
    }
}

__global__ void gelu_kernel(uint64_t count, const float * __restrict__ a, float * __restrict__ out) {
    constexpr float inv_sqrt2 = 0.70710678118654752440f;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float x = a[i];
        out[i] = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
    }
}

// Lightweight zero-spill extended binary kernels (Min/Max/Eq/Ne/Lt/Le/Gt/Ge and dedicated Pow).
__global__ void ext_binary_simple_kernel(HemeSpec spec, const float * __restrict__ a,
                                         const float * __restrict__ b, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t la = 0, lb = 0;
        offsets(spec, i, la, lb);
        out[i] = apply_binary_ext_simple(spec.op, a[la], b[lb]);
    }
}

__global__ void pow_map_kernel(HemeSpec spec, const float * __restrict__ a,
                               const float * __restrict__ b, float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t la = 0, lb = 0;
        offsets(spec, i, la, lb);
        out[i] = powf(a[la], b[lb]);
    }
}

// Mixed-precision FP32 -> FP16 / BF16 device cast kernels for Tensor Core GEMM operands.
__global__ void f32_to_f16_kernel(uint64_t count, const float * __restrict__ src,
                                  uint16_t * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f32_to_f16_rne(src[i]);
    }
}

__global__ void f32_to_bf16_kernel(uint64_t count, const float * __restrict__ src,
                                   uint16_t * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

// 2D broadcast where left is contiguous [rows, cols] and right broadcasts
// along rows (col_bcast == false: right[col]) or columns (col_bcast == true: right[row]).
// For row broadcasts, hoist b[q] into registers across multiple rows per thread.
__global__ void broadcast2d_vec4_kernel(uint64_t op, uint64_t rows, uint64_t quads,
                                        bool col_bcast, const float *a, const float *b, float *out) {
    const float4 *pa = reinterpret_cast<const float4 *>(a);
    float4 *dst = reinterpret_cast<float4 *>(out);
    if (!col_bcast) {
        const float4 *pb4 = reinterpret_cast<const float4 *>(b);
        const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 y = pb4[q];
            for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
                 r += r_stride) {
                const uint64_t idx = r * quads + q;
                const float4 x = pa[idx];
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
            const float4 x = pa[base + q];
            dst[base + q] = {apply_binary_basic(op, x.x, bv), apply_binary_basic(op, x.y, bv),
                             apply_binary_basic(op, x.z, bv), apply_binary_basic(op, x.w, bv)};
        }
    }
}

// Batched 2D matrix transpose: input [batches, dst_cols, dst_rows] -> output [batches, dst_rows, dst_cols].
__global__ void transpose_kernel(uint64_t batches, uint64_t dst_rows, uint64_t dst_cols,
                                 const float *x, float *out) {
    __shared__ float tile[32][33];
    const uint64_t plane = dst_rows * dst_cols;
    const uint64_t r_in = uint64_t(blockIdx.x) * 32 + threadIdx.x;
    const uint64_t c_out = uint64_t(blockIdx.y) * 32 + threadIdx.x;
    const uint64_t c_base = uint64_t(blockIdx.y) * 32 + threadIdx.y;
    const uint64_t r_base = uint64_t(blockIdx.x) * 32 + threadIdx.y;
    const bool r_in_ok = r_in < dst_rows;
    const bool c_out_ok = c_out < dst_cols;
    for (uint64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        const float *src = x + batch * plane;
        float *dst = out + batch * plane;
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
        if (batch + gridDim.z < batches) __syncthreads();
    }
}

// Dedicated [0, 2, 1, 3] permute: input [d0, d2, d1, d3] -> output [d0, d1, d2, d3].
// Zero integer divisions; float4-vectorized along contiguous inner d3 when divisible by 4.
template <typename T>
__device__ inline void permute_0213_impl(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t inner,
                                         const T *x, T *out) {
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
                                    const float *x, float *out) {
    if ((d3 & 3) == 0 && aligned16(x) && aligned16(out)) {
        permute_0213_impl(d0, d1, d2, d3 >> 2,
                          reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        permute_0213_impl(d0, d1, d2, d3, x, out);
    }
}

// Dedicated NHWC unfold: [B, H, W, C] -> [B, out_r, out_c, kh, kw, C].
// Zero integer divisions; float4-vectorized along contiguous channels C when divisible by 4.
template <typename T>
__device__ inline void unfold_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                   uint64_t out_r, uint64_t out_c,
                                   uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad,
                                   const T *x, T *out) {
    const T zero{};
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t oh = blockIdx.y; oh < out_r; oh += gridDim.y) {
            for (uint64_t ow = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ow < out_c;
                 ow += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t patch_base = ((b * out_r + oh) * out_c + ow) * kh * kw * inner;
                uint64_t k_off = 0;
                for (uint64_t dy = 0; dy < kh; ++dy) {
                    const uint64_t y_pad = oh * stride + dy;
                    const bool y_ok = y_pad >= pad && (y_pad - pad) < H;
                    const uint64_t row_base = y_ok ? (b * H + (y_pad - pad)) * W : 0;
                    for (uint64_t dx = 0; dx < kw; ++dx) {
                        const uint64_t x_pad = ow * stride + dx;
                        const bool in_bounds = y_ok && x_pad >= pad && (x_pad - pad) < W;
                        const uint64_t src_base = in_bounds ? (row_base + (x_pad - pad)) * inner : 0;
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
                              const float *x, float *out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        unfold_impl(B, H, W, C >> 2, out_r, out_c, kh, kw, stride, pad,
                    reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        unfold_impl(B, H, W, C, out_r, out_c, kh, kw, stride, pad, x, out);
    }
}

// Dedicated NHWC fold: [B, out_r, out_c, kh, kw, C] -> [B, H, W, C].
// One thread owns each output pixel/channel group (zero atomics), stride==1 specialized with zero divisions.
template <typename T>
__device__ inline void fold_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                 uint64_t out_r, uint64_t out_c,
                                 uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad,
                                 const T *x, T *out) {
    const uint64_t patch_stride = kh * kw;
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t iy = blockIdx.y; iy < H; iy += gridDim.y) {
            const uint64_t yp = iy + pad;
            for (uint64_t ix = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ix < W;
                 ix += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t xp = ix + pad;
                const uint64_t dst_base = ((b * H + iy) * W + ix) * inner;
                for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x) {
                    T sum{};
                    for (uint64_t dy = kh; dy-- > 0;) {
                        if (dy > yp) continue;
                        const uint64_t ydiff = yp - dy;
                        uint64_t r = ydiff;
                        if (stride != 1) {
                            if (ydiff % stride) continue;
                            r = ydiff / stride;
                        }
                        if (r >= out_r) continue;
                        const uint64_t r_base = (b * out_r + r) * out_c;
                        for (uint64_t dx = kw; dx-- > 0;) {
                            if (dx > xp) continue;
                            const uint64_t xdiff = xp - dx;
                            uint64_t col = xdiff;
                            if (stride != 1) {
                                if (xdiff % stride) continue;
                                col = xdiff / stride;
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
                            const float *x, float *out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        fold_impl(B, H, W, C >> 2, out_r, out_c, kh, kw, stride, pad,
                  reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        fold_impl(B, H, W, C, out_r, out_c, kh, kw, stride, pad, x, out);
    }
}

// General NHWC unfold supporting asymmetric stride/padding and spatial dilation.
template <typename T>
__device__ inline void unfold_general_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                           uint64_t out_r, uint64_t out_c,
                                           uint64_t kh, uint64_t kw,
                                           uint64_t stride_h, uint64_t stride_w,
                                           uint64_t pad_h, uint64_t pad_w,
                                           uint64_t dil_h, uint64_t dil_w,
                                           const T *x, T *out) {
    const T zero{};
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t oh = blockIdx.y; oh < out_r; oh += gridDim.y) {
            for (uint64_t ow = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ow < out_c;
                 ow += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t patch_base = ((b * out_r + oh) * out_c + ow) * kh * kw * inner;
                uint64_t k_off = 0;
                for (uint64_t dy = 0; dy < kh; ++dy) {
                    const uint64_t y_pad = oh * stride_h + dy * dil_h;
                    const bool y_ok = y_pad >= pad_h && (y_pad - pad_h) < H;
                    const uint64_t row_base = y_ok ? (b * H + (y_pad - pad_h)) * W : 0;
                    for (uint64_t dx = 0; dx < kw; ++dx) {
                        const uint64_t x_pad = ow * stride_w + dx * dil_w;
                        const bool in_bounds = y_ok && x_pad >= pad_w && (x_pad - pad_w) < W;
                        const uint64_t src_base = in_bounds ? (row_base + (x_pad - pad_w)) * inner : 0;
                        for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x)
                            out[patch_base + k_off + c] = in_bounds ? x[src_base + c] : zero;
                        k_off += inner;
                    }
                }
            }
        }
    }
}

__global__ void unfold_general_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                                      uint64_t out_r, uint64_t out_c,
                                      uint64_t kh, uint64_t kw,
                                      uint64_t stride_h, uint64_t stride_w,
                                      uint64_t pad_h, uint64_t pad_w,
                                      uint64_t dil_h, uint64_t dil_w,
                                      const float *x, float *out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        unfold_general_impl(B, H, W, C >> 2, out_r, out_c, kh, kw,
                            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                            reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        unfold_general_impl(B, H, W, C, out_r, out_c, kh, kw,
                            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
    }
}

// General NHWC fold supporting asymmetric stride/padding and spatial dilation (zero atomics).
template <typename T>
__device__ inline void fold_general_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                         uint64_t out_r, uint64_t out_c,
                                         uint64_t kh, uint64_t kw,
                                         uint64_t stride_h, uint64_t stride_w,
                                         uint64_t pad_h, uint64_t pad_w,
                                         uint64_t dil_h, uint64_t dil_w,
                                         const T *x, T *out) {
    const uint64_t patch_stride = kh * kw;
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t iy = blockIdx.y; iy < H; iy += gridDim.y) {
            const uint64_t yp = iy + pad_h;
            for (uint64_t ix = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ix < W;
                 ix += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t xp = ix + pad_w;
                const uint64_t dst_base = ((b * H + iy) * W + ix) * inner;
                for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x) {
                    T sum{};
                    for (uint64_t dy = kh; dy-- > 0;) {
                        const uint64_t dy_d = dy * dil_h;
                        if (dy_d > yp) continue;
                        const uint64_t ydiff = yp - dy_d;
                        if (ydiff % stride_h) continue;
                        const uint64_t r = ydiff / stride_h;
                        if (r >= out_r) continue;
                        const uint64_t r_base = (b * out_r + r) * out_c;
                        for (uint64_t dx = kw; dx-- > 0;) {
                            const uint64_t dx_d = dx * dil_w;
                            if (dx_d > xp) continue;
                            const uint64_t xdiff = xp - dx_d;
                            if (xdiff % stride_w) continue;
                            const uint64_t col = xdiff / stride_w;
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

__global__ void fold_general_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                                    uint64_t out_r, uint64_t out_c,
                                    uint64_t kh, uint64_t kw,
                                    uint64_t stride_h, uint64_t stride_w,
                                    uint64_t pad_h, uint64_t pad_w,
                                    uint64_t dil_h, uint64_t dil_w,
                                    const float *x, float *out) {
    if ((C & 3) == 0 && aligned16(x) && aligned16(out)) {
        fold_general_impl(B, H, W, C >> 2, out_r, out_c, kh, kw,
                          stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                          reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        fold_general_impl(B, H, W, C, out_r, out_c, kh, kw,
                          stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
    }
}

__global__ void finite_kernel(const float *x, uint64_t n, int *invalid) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(x[i])) atomicExch(invalid, 1);
}

} // namespace heme
