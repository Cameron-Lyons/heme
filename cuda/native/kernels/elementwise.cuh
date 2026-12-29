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
        out[i] = pointwise(spec, i, a, b);
    }
}

// Contiguous float4-vectorized unary, binary, scalar-broadcast and fill operations.
__global__ void flat_map_kernel(uint64_t op, uint64_t count, FlatMode mode,
                                const float *a, const float *b, float *out) {
    const uint64_t quads = count >> 2;
    const bool need_a4 = mode == FLAT_UNARY || mode == FLAT_BINARY || mode == FLAT_RIGHT_SCALAR;
    const bool need_b4 = mode == FLAT_BINARY || mode == FLAT_LEFT_SCALAR;
    const bool vec = quads > 0 && aligned16(out) && (!need_a4 || aligned16(a)) &&
                     (!need_b4 || aligned16(b));
    const float sa = (mode == FLAT_LEFT_SCALAR || mode == FLAT_FILL) ? a[0] : 0.0f;
    const float sb = mode == FLAT_RIGHT_SCALAR ? b[0] : 0.0f;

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
                r = {apply_unary(op, x.x), apply_unary(op, x.y),
                     apply_unary(op, x.z), apply_unary(op, x.w)};
            } else if (mode == FLAT_BINARY) {
                const float4 x = pa[i], y = pb[i];
                r = {apply_binary(op, x.x, y.x), apply_binary(op, x.y, y.y),
                     apply_binary(op, x.z, y.z), apply_binary(op, x.w, y.w)};
            } else if (mode == FLAT_RIGHT_SCALAR) {
                const float4 x = pa[i];
                r = {apply_binary(op, x.x, sb), apply_binary(op, x.y, sb),
                     apply_binary(op, x.z, sb), apply_binary(op, x.w, sb)};
            } else {
                const float4 y = reinterpret_cast<const float4 *>(b)[i];
                r = {apply_binary(op, sa, y.x), apply_binary(op, sa, y.y),
                     apply_binary(op, sa, y.z), apply_binary(op, sa, y.w)};
            }
            dst[i] = r;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += gridDim.x * blockDim.x) {
            if (mode == FLAT_FILL) out[i] = sa;
            else if (mode == FLAT_UNARY) out[i] = apply_unary(op, a[i]);
            else if (mode == FLAT_BINARY) out[i] = apply_binary(op, a[i], b[i]);
            else if (mode == FLAT_RIGHT_SCALAR) out[i] = apply_binary(op, a[i], sb);
            else out[i] = apply_binary(op, sa, b[i]);
        }
        return;
    }

    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        if (mode == FLAT_FILL) out[i] = sa;
        else if (mode == FLAT_UNARY) out[i] = apply_unary(op, a[i]);
        else if (mode == FLAT_BINARY) out[i] = apply_binary(op, a[i], b[i]);
        else if (mode == FLAT_RIGHT_SCALAR) out[i] = apply_binary(op, a[i], sb);
        else out[i] = apply_binary(op, sa, b[i]);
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
                dst[idx] = {apply_binary(op, x.x, y.x), apply_binary(op, x.y, y.y),
                            apply_binary(op, x.z, y.z), apply_binary(op, x.w, y.w)};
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
            dst[base + q] = {apply_binary(op, x.x, bv), apply_binary(op, x.y, bv),
                             apply_binary(op, x.z, bv), apply_binary(op, x.w, bv)};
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
__global__ void permute_0213_kernel(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                                    const float *x, float *out) {
    const bool vec4 = (d3 & 3) == 0 && aligned16(x) && aligned16(out);
    if (vec4) {
        const uint64_t q3 = d3 >> 2;
        const float4 *px = reinterpret_cast<const float4 *>(x);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i0 = blockIdx.z; i0 < d0; i0 += gridDim.z) {
            for (uint64_t i1 = blockIdx.y; i1 < d1; i1 += gridDim.y) {
                for (uint64_t i2 = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; i2 < d2;
                     i2 += uint64_t(gridDim.x) * blockDim.y) {
                    const uint64_t src_base = ((i0 * d2 + i2) * d1 + i1) * q3;
                    const uint64_t dst_base = ((i0 * d1 + i1) * d2 + i2) * q3;
                    for (uint64_t q = threadIdx.x; q < q3; q += blockDim.x)
                        po[dst_base + q] = px[src_base + q];
                }
            }
        }
        return;
    }
    for (uint64_t i0 = blockIdx.z; i0 < d0; i0 += gridDim.z) {
        for (uint64_t i1 = blockIdx.y; i1 < d1; i1 += gridDim.y) {
            for (uint64_t i2 = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; i2 < d2;
                 i2 += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t src_base = ((i0 * d2 + i2) * d1 + i1) * d3;
                const uint64_t dst_base = ((i0 * d1 + i1) * d2 + i2) * d3;
                for (uint64_t c = threadIdx.x; c < d3; c += blockDim.x)
                    out[dst_base + c] = x[src_base + c];
            }
        }
    }
}

// Dedicated NHWC unfold: [B, H, W, C] -> [B, out_r, out_c, kh, kw, C].
// Zero integer divisions; float4-vectorized along contiguous channels C when divisible by 4.
__global__ void unfold_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                              uint64_t out_r, uint64_t out_c,
                              uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad,
                              const float *x, float *out) {
    const bool vec4 = (C & 3) == 0 && aligned16(x) && aligned16(out);
    if (vec4) {
        const uint64_t qC = C >> 2;
        const float4 *px = reinterpret_cast<const float4 *>(x);
        float4 *po = reinterpret_cast<float4 *>(out);
        const float4 zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
            for (uint64_t oh = blockIdx.y; oh < out_r; oh += gridDim.y) {
                for (uint64_t ow = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ow < out_c;
                     ow += uint64_t(gridDim.x) * blockDim.y) {
                    const uint64_t patch_base = ((b * out_r + oh) * out_c + ow) * kh * kw * qC;
                    uint64_t k_off = 0;
                    for (uint64_t dy = 0; dy < kh; ++dy) {
                        const uint64_t y_pad = oh * stride + dy;
                        const bool y_ok = y_pad >= pad && (y_pad - pad) < H;
                        const uint64_t row_base = y_ok ? (b * H + (y_pad - pad)) * W : 0;
                        for (uint64_t dx = 0; dx < kw; ++dx) {
                            const uint64_t x_pad = ow * stride + dx;
                            const bool in_bounds = y_ok && x_pad >= pad && (x_pad - pad) < W;
                            const uint64_t src_base = in_bounds ? (row_base + (x_pad - pad)) * qC : 0;
                            for (uint64_t q = threadIdx.x; q < qC; q += blockDim.x)
                                po[patch_base + k_off + q] = in_bounds ? px[src_base + q] : zero4;
                            k_off += qC;
                        }
                    }
                }
            }
        }
        return;
    }
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t oh = blockIdx.y; oh < out_r; oh += gridDim.y) {
            for (uint64_t ow = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ow < out_c;
                 ow += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t patch_base = ((b * out_r + oh) * out_c + ow) * kh * kw * C;
                uint64_t k_off = 0;
                for (uint64_t dy = 0; dy < kh; ++dy) {
                    const uint64_t y_pad = oh * stride + dy;
                    const bool y_ok = y_pad >= pad && (y_pad - pad) < H;
                    const uint64_t row_base = y_ok ? (b * H + (y_pad - pad)) * W : 0;
                    for (uint64_t dx = 0; dx < kw; ++dx) {
                        const uint64_t x_pad = ow * stride + dx;
                        const bool in_bounds = y_ok && x_pad >= pad && (x_pad - pad) < W;
                        const uint64_t src_base = in_bounds ? (row_base + (x_pad - pad)) * C : 0;
                        for (uint64_t c = threadIdx.x; c < C; c += blockDim.x)
                            out[patch_base + k_off + c] = in_bounds ? x[src_base + c] : 0.0f;
                        k_off += C;
                    }
                }
            }
        }
    }
}

// Dedicated NHWC fold: [B, out_r, out_c, kh, kw, C] -> [B, H, W, C].
// One thread owns each output pixel/channel group (zero atomics), stride==1 specialized with zero divisions.
__global__ void fold_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                            uint64_t out_r, uint64_t out_c,
                            uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad,
                            const float *x, float *out) {
    const bool vec4 = (C & 3) == 0 && aligned16(x) && aligned16(out);
    const uint64_t patch_stride = kh * kw;
    if (vec4) {
        const uint64_t qC = C >> 2;
        const float4 *px = reinterpret_cast<const float4 *>(x);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
            for (uint64_t iy = blockIdx.y; iy < H; iy += gridDim.y) {
                const uint64_t yp = iy + pad;
                for (uint64_t ix = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ix < W;
                     ix += uint64_t(gridDim.x) * blockDim.y) {
                    const uint64_t xp = ix + pad;
                    const uint64_t dst_base = ((b * H + iy) * W + ix) * qC;
                    for (uint64_t q = threadIdx.x; q < qC; q += blockDim.x) {
                        float4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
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
                                    ((r_base + col) * patch_stride + dy * kw + dx) * qC + q;
                                const float4 v = px[p_idx];
                                sum.x += v.x;
                                sum.y += v.y;
                                sum.z += v.z;
                                sum.w += v.w;
                            }
                        }
                        po[dst_base + q] = sum;
                    }
                }
            }
        }
        return;
    }
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t iy = blockIdx.y; iy < H; iy += gridDim.y) {
            const uint64_t yp = iy + pad;
            for (uint64_t ix = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ix < W;
                 ix += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t xp = ix + pad;
                const uint64_t dst_base = ((b * H + iy) * W + ix) * C;
                for (uint64_t c = threadIdx.x; c < C; c += blockDim.x) {
                    float sum = 0.0f;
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
                                ((r_base + col) * patch_stride + dy * kw + dx) * C + c;
                            sum += x[p_idx];
                        }
                    }
                    out[dst_base + c] = sum;
                }
            }
        }
    }
}

__global__ void finite_kernel(const float *x, uint64_t n, int *invalid) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(x[i])) atomicExch(invalid, 1);
}

} // namespace heme
