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
__global__ void broadcast2d_vec4_kernel(uint64_t op, uint64_t rows, uint64_t quads,
                                        bool col_bcast, const float *a, const float *b, float *out) {
    const float4 *pa = reinterpret_cast<const float4 *>(a);
    const float4 *pb4 = col_bcast ? nullptr : reinterpret_cast<const float4 *>(b);
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float bv = col_bcast ? b[r] : 0.0f;
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 x = pa[base + q];
            if (col_bcast) {
                dst[base + q] = {apply_binary(op, x.x, bv), apply_binary(op, x.y, bv),
                                 apply_binary(op, x.z, bv), apply_binary(op, x.w, bv)};
            } else {
                const float4 y = pb4[q];
                dst[base + q] = {apply_binary(op, x.x, y.x), apply_binary(op, x.y, y.y),
                                 apply_binary(op, x.z, y.z), apply_binary(op, x.w, y.w)};
            }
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
    for (uint64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        const float *src = x + batch * plane;
        float *dst = out + batch * plane;
        for (unsigned k = 0; k < 32; k += 8) {
            const uint64_t c_in = uint64_t(blockIdx.y) * 32 + threadIdx.y + k;
            if (r_in < dst_rows && c_in < dst_cols)
                tile[threadIdx.y + k][threadIdx.x] = src[c_in * dst_rows + r_in];
        }
        __syncthreads();
        for (unsigned k = 0; k < 32; k += 8) {
            const uint64_t r_out = uint64_t(blockIdx.x) * 32 + threadIdx.y + k;
            if (r_out < dst_rows && c_out < dst_cols)
                dst[r_out * dst_cols + c_out] = tile[threadIdx.x][threadIdx.y + k];
        }
        __syncthreads();
    }
}

__global__ void finite_kernel(const float *x, uint64_t n, int *invalid) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(x[i])) atomicExch(invalid, 1);
}

} // namespace heme
