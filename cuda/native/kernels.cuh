#pragma once

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math_constants.h>
#endif
#include "math.hpp"
#include <type_traits>

namespace heme {

constexpr unsigned block_size = 256;
constexpr unsigned warp_size = 32;
constexpr unsigned max_warps = block_size / warp_size;
constexpr unsigned max_reduce_rows = 32;
constexpr unsigned max_reduce_parts = 256;

#ifdef __CUDACC__
constexpr unsigned scratch_size = max_warps;
#else
constexpr unsigned scratch_size = block_size;
#endif

// With enough independent rows, smaller blocks spend less time at barriers.
// Keep the full block for small grids, long reductions and wide-over-tall shapes.
inline unsigned row_threads(uint64_t rows, uint64_t cols) {
    if (rows < 512 || cols > 1024 || cols > rows) return block_size;
    return cols <= 128 ? 32 : 128;
}

inline unsigned grid_size(uint64_t n) {
    return static_cast<unsigned>(n < 65535 ? n : 65535);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

enum FlatMode : uint8_t {
    FLAT_UNARY = 0,
    FLAT_BINARY = 1,
    FLAT_RIGHT_SCALAR = 2,
    FLAT_LEFT_SCALAR = 3,
    FLAT_FILL = 4
};

__global__ void map_kernel(HemeSpec spec, const float *a, const float *b, float *out) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < spec.count;
         i += gridDim.x * blockDim.x) {
        out[i] = pointwise(spec, i, a, b);
    }
}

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

// Fused 2D broadcast binary + unary (e.g. Linear bias + ReLU, Conv bias + square,
// LayerNorm x - mean then square). Optional mid_out is written only when non-null.
__global__ void broadcast2d_unary_vec4_kernel(uint64_t bin_op, uint64_t un_op,
                                              uint64_t rows, uint64_t quads, bool col_bcast,
                                              const float *a, const float *b,
                                              float *mid_out, float *out) {
    const float4 *pa = reinterpret_cast<const float4 *>(a);
    const float4 *pb4 = col_bcast ? nullptr : reinterpret_cast<const float4 *>(b);
    float4 *mid = mid_out ? reinterpret_cast<float4 *>(mid_out) : nullptr;
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float bv = col_bcast ? b[r] : 0.0f;
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 x = pa[base + q];
            float4 m{};
            if (col_bcast) {
                m = {apply_binary(bin_op, x.x, bv), apply_binary(bin_op, x.y, bv),
                     apply_binary(bin_op, x.z, bv), apply_binary(bin_op, x.w, bv)};
            } else {
                const float4 y = pb4[q];
                m = {apply_binary(bin_op, x.x, y.x), apply_binary(bin_op, x.y, y.y),
                     apply_binary(bin_op, x.z, y.z), apply_binary(bin_op, x.w, y.w)};
            }
            if (mid) mid[base + q] = m;
            dst[base + q] = {apply_unary(un_op, m.x), apply_unary(un_op, m.y),
                             apply_unary(un_op, m.z), apply_unary(un_op, m.w)};
        }
    }
}

// Fused LayerNorm affine tail: ((x / std[r]) * gamma[c]) + beta[c].
__global__ void norm_affine_vec4_kernel(uint64_t rows, uint64_t quads,
                                        const float *x, const float *std_col,
                                        const float *gamma, const float *beta,
                                        float *norm_out, float *scaled_out, float *out) {
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pg = reinterpret_cast<const float4 *>(gamma);
    const float4 *pb = reinterpret_cast<const float4 *>(beta);
    float4 *on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 *os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float sd = std_col[r];
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 v = px[base + q];
            const float4 n4 = {v.x / sd, v.y / sd, v.z / sd, v.w / sd};
            if (on) on[base + q] = n4;
            const float4 g4 = pg[q];
            const float4 s4 = {n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
            if (os) os[base + q] = s4;
            const float4 b4 = pb[q];
            dst[base + q] = {s4.x + b4.x, s4.y + b4.y, s4.z + b4.z, s4.w + b4.w};
        }
    }
}

// Fused attention scale + causal/bias mask add: (x * scalar) + row[c].
__global__ void scale_add_row_vec4_kernel(uint64_t rows, uint64_t quads,
                                          const float *x, const float *scale_ptr, const float *row_b,
                                          float *scaled_out, float *out) {
    const float sc = *scale_ptr;
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pb = reinterpret_cast<const float4 *>(row_b);
    float4 *os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 v = px[base + q];
            const float4 s4 = {v.x * sc, v.y * sc, v.z * sc, v.w * sc};
            if (os) os[base + q] = s4;
            const float4 b4 = pb[q];
            dst[base + q] = {s4.x + b4.x, s4.y + b4.y, s4.z + b4.z, s4.w + b4.w};
        }
    }
}

// Fused Adam / AdamW update for one parameter tensor, with inline finiteness check.
// Uses the exact arithmetic order of Heme's optimizer graph.
__global__ void adam_step_kernel(
    uint64_t n, const float *grad, const float *m_in, const float *v_in, const float *w_in,
    float *m_out, float *v_out, float *w_out,
    const float *a1p, const float *a2p, const float *b1p, const float *b2p,
    const float *c1p, const float *c2p, const float *epsp, const float *lrp,
    const float *wdp, bool check_m, bool check_v, bool check_w, int *invalid) {
    const float a1 = *a1p, a2 = *a2p, b1 = *b1p, b2 = *b2p;
    const float c1 = *c1p, c2 = *c2p, eps = *epsp, lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    auto update_one = [&](float g, float m, float v, float w, float &mn, float &vn, float &wn) {
        const float sq = g * g;
        mn = m * b1 + g * a1;
        vn = v * b2 + sq * a2;
        const float dir = (mn / c1) / (sqrtf(vn / c2) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_m && !isfinite(mn)) || (check_v && !isfinite(vn)) || (check_w && !isfinite(wn)))
            atomicExch(invalid, 1);
    };
    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(grad) && aligned16(m_in) && aligned16(v_in) &&
                      aligned16(w_in) && aligned16(m_out) && aligned16(v_out) && aligned16(w_out);
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(grad);
        const float4 *pm = reinterpret_cast<const float4 *>(m_in);
        const float4 *pv = reinterpret_cast<const float4 *>(v_in);
        const float4 *pw = reinterpret_cast<const float4 *>(w_in);
        float4 *om = reinterpret_cast<float4 *>(m_out);
        float4 *ov = reinterpret_cast<float4 *>(v_out);
        float4 *ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float4 g4 = pg[i], m4 = pm[i], v4 = pv[i], w4 = pw[i];
            float4 mn4{}, vn4{}, wn4{};
            update_one(g4.x, m4.x, v4.x, w4.x, mn4.x, vn4.x, wn4.x);
            update_one(g4.y, m4.y, v4.y, w4.y, mn4.y, vn4.y, wn4.y);
            update_one(g4.z, m4.z, v4.z, w4.z, mn4.z, vn4.z, wn4.z);
            update_one(g4.w, m4.w, v4.w, w4.w, mn4.w, vn4.w, wn4.w);
            om[i] = mn4;
            ov[i] = vn4;
            ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += uint64_t(gridDim.x) * blockDim.x) {
            float mn, vn, wn;
            update_one(grad[i], m_in[i], v_in[i], w_in[i], mn, vn, wn);
            m_out[i] = mn;
            v_out[i] = vn;
            w_out[i] = wn;
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        float mn, vn, wn;
        update_one(grad[i], m_in[i], v_in[i], w_in[i], mn, vn, wn);
        m_out[i] = mn;
        v_out[i] = vn;
        w_out[i] = wn;
    }
}

// Fused SGD / SGD+momentum / SGD+weight_decay update with inline finiteness check.
__global__ void sgd_step_kernel(
    uint64_t n, const float *grad, const float *m_in, const float *w_in,
    float *m_out, float *w_out,
    const float *betap, const float *lrp, const float *wdp,
    bool check_m, bool check_w, int *invalid) {
    const float beta = betap ? *betap : 0.0f;
    const float lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_mom = m_in != nullptr;
    const bool has_wd = wdp != nullptr;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float g = grad[i];
        const float w = w_in[i];
        float dir = g;
        if (has_mom) {
            dir = m_in[i] * beta + g;
            m_out[i] = dir;
            if (check_m && !isfinite(dir)) atomicExch(invalid, 1);
        }
        const float delta = has_wd ? (dir + w * wd) : dir;
        const float wn = w - delta * lr;
        w_out[i] = wn;
        if (check_w && !isfinite(wn)) atomicExch(invalid, 1);
    }
}

// Fused Adam bias-correction power update: p1_next = p1*b1, c1 = one - p1_next,
// p2_next = p2*b2, c2 = one - p2_next, with inline finiteness check.
__global__ void adam_powers_kernel(const float *p1, const float *b1, const float *one,
                                   float *p1_out, float *c1_out, bool check_p1,
                                   const float *p2, const float *b2,
                                   float *p2_out, float *c2_out, bool check_p2, int *invalid) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float o = *one;
        const float n1 = (*p1) * (*b1);
        *p1_out = n1;
        *c1_out = o - n1;
        const float n2 = (*p2) * (*b2);
        *p2_out = n2;
        *c2_out = o - n2;
        if ((check_p1 && !isfinite(n1)) || (check_p2 && !isfinite(n2)))
            atomicExch(invalid, 1);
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

template <typename T, bool maximum>
__device__ inline T combine_pair(T a, T b) {
    if constexpr (maximum) {
        if constexpr (std::is_same_v<T, float>) return fmaxf(a, b);
        else return fmax(a, b);
    }
    return a + b;
}

// One block per logical row. blockDim.x must be a power-of-two multiple of 32
// (32, 64, 128, or 256) and at most block_size. All threads must participate.
template <typename T, bool maximum>
__device__ T combine_block(T value, T *scratch) {
#ifdef __CUDACC__
    for (unsigned n = warp_size / 2; n; n >>= 1)
        value = combine_pair<T, maximum>(value, __shfl_xor_sync(0xffffffffu, value, n));
    if (blockDim.x == warp_size) return value;
    const unsigned lane = threadIdx.x & (warp_size - 1);
    const unsigned warp = threadIdx.x / warp_size;
    const unsigned warps = blockDim.x / warp_size;
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        T v = lane < warps ? scratch[lane] : T(0);
        for (unsigned n = warps / 2; n; n >>= 1)
            v = combine_pair<T, maximum>(v, __shfl_xor_sync(0xffffffffu, v, n));
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
#else
    const unsigned t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (unsigned n = blockDim.x / 2; n; n >>= 1) {
        if (t < n) scratch[t] = combine_pair<T, maximum>(scratch[t], scratch[t + n]);
        __syncthreads();
    }
    const T result = scratch[0];
    __syncthreads();
    return result;
#endif
}

__global__ void reduce_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ double scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        double local = 0;
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                const float4 v = src[j];
                local += static_cast<double>(v.x) + static_cast<double>(v.y) +
                         static_cast<double>(v.z) + static_cast<double>(v.w);
            }
        } else if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += src[j];
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += x[start + j * inner];
        }
        const double sum = combine_block<double, false>(local, scratch);
        if (!threadIdx.x) out[row] = static_cast<float>(spec.op == HE_SUM ? sum : sum / cols);
    }
}

// Two-stage parallel reduction for wide contiguous rows (e.g. scalar loss mean).
__global__ void reduce_part_kernel(const float *x, double *partial, uint64_t cols, uint64_t parts) {
    __shared__ double scratch[scratch_size];
    const uint64_t row = blockIdx.y;
    const uint64_t part = blockIdx.x;
    const bool vec4 = (cols & 3) == 0 && aligned16(x);
    double local = 0;
    if (vec4) {
        const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
        const uint64_t quads = cols >> 2;
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < quads; j += stride) {
            const float4 v = src[j];
            local += static_cast<double>(v.x) + static_cast<double>(v.y) +
                     static_cast<double>(v.z) + static_cast<double>(v.w);
        }
    } else {
        const float *src = x + row * cols;
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < cols; j += stride)
            local += src[j];
    }
    const double sum = combine_block<double, false>(local, scratch);
    if (!threadIdx.x) partial[row * parts + part] = sum;
}

__global__ void reduce_finish_kernel(const double *partial, float *out,
                                     uint64_t parts, uint64_t cols, bool mean) {
    __shared__ double scratch[scratch_size];
    const uint64_t row = blockIdx.x;
    const double *src = partial + row * parts;
    double local = 0;
    for (uint64_t j = threadIdx.x; j < parts; j += blockDim.x) local += src[j];
    const double sum = combine_block<double, false>(local, scratch);
    if (!threadIdx.x) out[row] = static_cast<float>(mean ? sum / cols : sum);
}

// Coalesced strided reductions (inner > 1): adjacent lanes read adjacent output columns.
__global__ void reduce_strided_1d_kernel(HemeSpec spec, const float *x, float *out) {
    const uint64_t cols = spec.cols, inner = spec.inner;
    const uint64_t outer_count = spec.count / inner;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; col < inner;
             col += uint64_t(gridDim.x) * blockDim.x) {
            double sum = 0;
            for (uint64_t j = 0; j < cols; ++j) sum += plane[j * inner + col];
            dst[col] = static_cast<float>(spec.op == HE_SUM ? sum : sum / cols);
        }
    }
}

__global__ void reduce_strided_2d_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ double smem[8][32];
    const uint64_t cols = spec.cols, inner = spec.inner;
    const uint64_t outer_count = spec.count / inner;
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col_base = uint64_t(blockIdx.x) * 32; col_base < inner;
             col_base += uint64_t(gridDim.x) * 32) {
            const uint64_t col = col_base + tx;
            double local = 0;
            if (col < inner) {
                for (uint64_t j = ty; j < cols; j += 8) local += plane[j * inner + col];
            }
            smem[ty][tx] = local;
            __syncthreads();
            if (ty == 0 && col < inner) {
                const double sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx] +
                                   smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
                dst[col] = static_cast<float>(spec.op == HE_SUM ? sum : sum / cols);
            }
            __syncthreads();
        }
    }
}

// Single-read, zero-spill register-cached log-softmax (and optional fused exp)
// for contiguous rows with cols <= Items * blockDim.x. Compile-time unrolling
// keeps vals[Items] strictly in registers (0 bytes local stack).
template <unsigned Items>
__global__ void log_softmax_reg_kernel(HemeSpec spec, const float *x,
                                       float *log_out, float *exp_out) {
    __shared__ float scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float *src = x + row * cols;
        float *ldst = log_out ? log_out + row * cols : nullptr;
        float *edst = exp_out ? exp_out + row * cols : nullptr;
        float vals[Items];
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            const float v = j < cols ? src[j] : -CUDART_INF_F;
            vals[k] = v;
            local_max = fmaxf(local_max, v);
        }
        const float peak = combine_block<float, true>(local_max, scratch);
        float local = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                const float centered = vals[k] - peak;
                vals[k] = centered;
                local += expf(centered);
            }
        }
        const float shift = logf(combine_block<float, false>(local, scratch));
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                const float lv = vals[k] - shift;
                if (ldst) ldst[j] = lv;
                if (edst) edst[j] = expf(lv);
            }
        }
    }
}

__global__ void log_softmax_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ double sum_scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const uint64_t rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (inner == 1) {
            const float *src = x + row * cols;
            float *dst = out + row * cols;
            float local_max = -CUDART_INF_F;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local_max = fmaxf(local_max, src[j]);
            const float peak = combine_block<float, true>(local_max, max_scratch);
            double local = 0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += expf(src[j] - peak);
            const float shift = static_cast<float>(log(combine_block<double, false>(local, sum_scratch)));
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                dst[j] = (src[j] - peak) - shift;
        } else {
            const uint64_t start = row_start(spec, row);
            float local_max = -CUDART_INF_F;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local_max = fmaxf(local_max, x[start + j * inner]);
            const float peak = combine_block<float, true>(local_max, max_scratch);
            double local = 0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += expf(x[start + j * inner] - peak);
            const float shift = static_cast<float>(log(combine_block<double, false>(local, sum_scratch)));
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                const uint64_t i = start + j * inner;
                out[i] = (x[i] - peak) - shift;
            }
        }
    }
}

__global__ void finite_kernel(const float *x, uint64_t n, int *invalid) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(x[i])) atomicExch(invalid, 1);
}

} // namespace heme
