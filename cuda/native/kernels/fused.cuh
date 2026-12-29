#pragma once

#include "common.cuh"

namespace heme {

struct HostValidation {
    int failed;
    float loss;
};

#ifdef __CUDACC__
constexpr unsigned wide_scratch_size = 16; // up to 512 threads (16 warps)
#else
constexpr unsigned wide_scratch_size = 512;
#endif

template <typename T>
__device__ inline T combine_block_wide(T value, T *scratch) {
#ifdef __CUDACC__
    for (unsigned n = warp_size / 2; n; n >>= 1)
        value = combine_pair<T, false>(value, shfl_xor(value, n));
    if (blockDim.x == warp_size) return value;
    const unsigned lane = threadIdx.x & (warp_size - 1);
    const unsigned warp = threadIdx.x / warp_size;
    const unsigned warps = blockDim.x / warp_size;
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        T v = lane < warps ? scratch[lane] : zero_value<T>();
        for (unsigned n = warps / 2; n; n >>= 1)
            v = combine_pair<T, false>(v, shfl_xor(v, n));
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
#else
    const unsigned t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (unsigned n = blockDim.x / 2; n; n >>= 1) {
        if (t < n) scratch[t] = combine_pair<T, false>(scratch[t], scratch[t + n]);
        __syncthreads();
    }
    const T result = scratch[0];
    __syncthreads();
    return result;
#endif
}

// --- Fused layer and attention kernels ---

__global__ void broadcast2d_unary_vec4_kernel(uint64_t bin_op, uint64_t un_op,
                                              uint64_t rows, uint64_t quads, bool col_bcast,
                                              const float * __restrict__ a,
                                              const float * __restrict__ b,
                                              float * __restrict__ mid_out,
                                              float * __restrict__ out) {
    const float4 *pa = reinterpret_cast<const float4 *>(a);
    float4 *mid = mid_out ? reinterpret_cast<float4 *>(mid_out) : nullptr;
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
                const float4 m = {apply_binary(bin_op, x.x, y.x), apply_binary(bin_op, x.y, y.y),
                                  apply_binary(bin_op, x.z, y.z), apply_binary(bin_op, x.w, y.w)};
                if (mid) mid[idx] = m;
                dst[idx] = {apply_unary(un_op, m.x), apply_unary(un_op, m.y),
                            apply_unary(un_op, m.z), apply_unary(un_op, m.w)};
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
            const float4 m = {apply_binary(bin_op, x.x, bv), apply_binary(bin_op, x.y, bv),
                              apply_binary(bin_op, x.z, bv), apply_binary(bin_op, x.w, bv)};
            if (mid) mid[base + q] = m;
            dst[base + q] = {apply_unary(un_op, m.x), apply_unary(un_op, m.y),
                             apply_unary(un_op, m.z), apply_unary(un_op, m.w)};
        }
    }
}

// Fused scalar binary op + broadcast fill (e.g. mean backward: scale = seed * inv_n; fill(scale)).
__global__ void scalar_op_fill_kernel(uint64_t op, uint64_t count,
                                      const float * __restrict__ a, const float * __restrict__ b,
                                      float * __restrict__ scalar_out, float * __restrict__ out) {
    const float v = apply_binary(op, a[0], b[0]);
    if (scalar_out && blockIdx.x == 0 && threadIdx.x == 0) scalar_out[0] = v;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(out)) {
        float4 *dst = reinterpret_cast<float4 *>(out);
        const float4 v4 = {v, v, v, v};
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = v4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            out[i] = v;
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = v;
    }
}

// Fused consecutive flat elementwise pair when intermediate is dead (training backward chains).
// Mode 0: op2(op1(a, b))       [binary -> unary]
// Mode 1: op2(op1(a), b)       [unary -> binary(mid, b)]
// Mode 2: op2(b, op1(a))       [unary -> binary(b, mid)]
// Mode 3: op2(op1(a, b), c)    [binary -> binary(mid, c)]
// Mode 4: op2(c, op1(a, b))    [binary -> binary(c, mid)]
// Mode 5: op2(op1(a, b), *sc)  [binary -> right-scalar]
__global__ void flat_pair_kernel(uint8_t mode, uint64_t op1, uint64_t op2, uint64_t count,
                                 const float * __restrict__ a, const float * __restrict__ b,
                                 const float * __restrict__ c, float * __restrict__ out) {
    const float sc = (mode == 5) ? c[0] : 0.0f;
    auto eval = [&](float va, float vb, float vc) -> float {
        if (mode == 0) return apply_unary(op2, apply_binary(op1, va, vb));
        if (mode == 1) return apply_binary(op2, apply_unary(op1, va), vb);
        if (mode == 2) return apply_binary(op2, vb, apply_unary(op1, va));
        if (mode == 3) return apply_binary(op2, apply_binary(op1, va, vb), vc);
        if (mode == 4) return apply_binary(op2, vc, apply_binary(op1, va, vb));
        return apply_binary(op2, apply_binary(op1, va, vb), sc);
    };
    const uint64_t quads = count >> 2;
    const bool need_c = (mode == 3 || mode == 4);
    const bool vec = quads > 0 && aligned16(a) && aligned16(b) && aligned16(out) &&
                     (!need_c || aligned16(c));
    if (vec) {
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        const float4 *pb = reinterpret_cast<const float4 *>(b);
        const float4 *pc = need_c ? reinterpret_cast<const float4 *>(c) : nullptr;
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float4 xa = ldg4(&pa[i]), xb = ldg4(&pb[i]);
            const float4 xc = pc ? ldg4(&pc[i]) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            po[i] = {eval(xa.x, xb.x, xc.x), eval(xa.y, xb.y, xc.y),
                     eval(xa.z, xb.z, xc.z), eval(xa.w, xb.w, xc.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            out[i] = eval(a[i], b[i], need_c ? c[i] : 0.0f);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = eval(a[i], b[i], need_c ? c[i] : 0.0f);
    }
}

// Fused LayerNorm affine tail: ((x / std[r]) * gamma[c]) + beta[c].
__global__ void norm_affine_vec4_kernel(uint64_t rows, uint64_t quads,
                                        const float * __restrict__ x,
                                        const float * __restrict__ std_col,
                                        const float * __restrict__ gamma,
                                        const float * __restrict__ beta,
                                        float * __restrict__ norm_out,
                                        float * __restrict__ scaled_out,
                                        float * __restrict__ out) {
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pg = reinterpret_cast<const float4 *>(gamma);
    const float4 *pb = reinterpret_cast<const float4 *>(beta);
    float4 *on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 *os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float inv_sd = 1.0f / std_col[r];
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 v = ldg4(&px[base + q]);
            const float4 n4 = {v.x * inv_sd, v.y * inv_sd, v.z * inv_sd, v.w * inv_sd};
            if (on) on[base + q] = n4;
            const float4 g4 = ldg4(&pg[q]);
            const float4 s4 = {n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
            if (os) os[base + q] = s4;
            const float4 b4 = ldg4(&pb[q]);
            dst[base + q] = {s4.x + b4.x, s4.y + b4.y, s4.z + b4.z, s4.w + b4.w};
        }
    }
}

// Single-pass zero-barrier warp LayerNorm for cols <= 256 (Quads = 1 or 2, blockDim = (32, 4)).
template <unsigned Quads>
__global__ void layernorm_full_vec4_warp_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ eps_ptr,
    const float * __restrict__ gamma, const float * __restrict__ beta,
    float * __restrict__ mean_out, float * __restrict__ centered_out, float * __restrict__ sq_out,
    float * __restrict__ var_out, float * __restrict__ stab_out, float * __restrict__ dev_out,
    float * __restrict__ norm_out, float * __restrict__ scaled_out, float * __restrict__ out) {
#ifndef __CUDACC__
    __shared__ DS host_scratch[block_size];
    __shared__ float host_fscratch[block_size];
#else
    DS *host_scratch = nullptr;
    float *host_fscratch = nullptr;
#endif
    const uint64_t cols = quads << 2;
    const double inv_cols_d = 1.0 / double(cols);
    const float inv_cols_f = 1.0f / float(cols);
    const float eps = *eps_ptr;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(beta);
    float4 * __restrict__ oc = centered_out ? reinterpret_cast<float4 *>(centered_out) : nullptr;
    float4 * __restrict__ osq = sq_out ? reinterpret_cast<float4 *>(sq_out) : nullptr;
    float4 * __restrict__ on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 * __restrict__ osc = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);

    for (uint64_t base_row = uint64_t(blockIdx.x) * blockDim.y; base_row < rows;
         base_row += uint64_t(gridDim.x) * blockDim.y) {
        const uint64_t row = base_row + threadIdx.y;
        const bool active = row < rows;
        const uint64_t rbase = row * quads;
        float4 vals[Quads]{};
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f};
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * warp_size;
            if (active && q < quads) {
                const float4 v = ldg4(&px[rbase + q]);
                vals[k] = v;
                s0 = ds_add_f(ds_add_f(s0, v.x), v.y);
                s1 = ds_add_f(ds_add_f(s1, v.z), v.w);
            }
        }
        const DS total_sum = combine_subwarp<DS, false, warp_size>(ds_add(s0, s1), host_scratch);
        const float mean = static_cast<float>(ds_to_double(total_sum) * inv_cols_d);

        // Squares c^2 are non-negative (no cancellation), so FP32 accumulation is accurate and lean.
        float vsum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * warp_size;
            if (active && q < quads) {
                const float4 c = {vals[k].x - mean, vals[k].y - mean,
                                  vals[k].z - mean, vals[k].w - mean};
                vals[k] = c;
                if (oc) oc[rbase + q] = c;
                const float4 s2v = {c.x * c.x, c.y * c.y, c.z * c.z, c.w * c.w};
                if (osq) osq[rbase + q] = s2v;
                vsum += (s2v.x + s2v.y) + (s2v.z + s2v.w);
            }
        }
        const float total_vsum = combine_subwarp<float, false, warp_size>(vsum, host_fscratch);
        const float var = total_vsum * inv_cols_f;
        const float stab = var + eps;
        const float dev = sqrtf(stab);
        const float inv_dev = 1.0f / dev;

        if (active && threadIdx.x == 0) {
            if (mean_out) mean_out[row] = mean;
            if (var_out) var_out[row] = var;
            if (stab_out) stab_out[row] = stab;
            if (dev_out) dev_out[row] = dev;
        }
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * warp_size;
            if (active && q < quads) {
                const float4 n4 = {vals[k].x * inv_dev, vals[k].y * inv_dev,
                                   vals[k].z * inv_dev, vals[k].w * inv_dev};
                if (on) on[rbase + q] = n4;
                const float4 g4 = ldg4(&pg[q]);
                const float4 sc4 = {n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
                if (osc) osc[rbase + q] = sc4;
                const float4 b4 = ldg4(&pb[q]);
                dst[rbase + q] = {sc4.x + b4.x, sc4.y + b4.y, sc4.z + b4.z, sc4.w + b4.w};
            }
        }
    }
}

// Single-pass block LayerNorm for 256 < cols <= 2048 (Quads = 1 or 2, blockDim = 128 or 256).
template <unsigned Quads>
__global__ void layernorm_full_vec4_block_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ eps_ptr,
    const float * __restrict__ gamma, const float * __restrict__ beta,
    float * __restrict__ mean_out, float * __restrict__ centered_out, float * __restrict__ sq_out,
    float * __restrict__ var_out, float * __restrict__ stab_out, float * __restrict__ dev_out,
    float * __restrict__ norm_out, float * __restrict__ scaled_out, float * __restrict__ out) {
    __shared__ DS scratch[scratch_size];
    __shared__ float fscratch[scratch_size];
    const uint64_t cols = quads << 2;
    const double inv_cols_d = 1.0 / double(cols);
    const float inv_cols_f = 1.0f / float(cols);
    const float eps = *eps_ptr;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(beta);
    float4 * __restrict__ oc = centered_out ? reinterpret_cast<float4 *>(centered_out) : nullptr;
    float4 * __restrict__ osq = sq_out ? reinterpret_cast<float4 *>(sq_out) : nullptr;
    float4 * __restrict__ on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 * __restrict__ osc = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 vals[Quads]{};
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f};
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 v = ldg4(&px[rbase + q]);
                vals[k] = v;
                s0 = ds_add_f(ds_add_f(s0, v.x), v.y);
                s1 = ds_add_f(ds_add_f(s1, v.z), v.w);
            }
        }
        const DS total_sum = combine_block<DS, false>(ds_add(s0, s1), scratch);
        const float mean = static_cast<float>(ds_to_double(total_sum) * inv_cols_d);

        float vsum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 c = {vals[k].x - mean, vals[k].y - mean,
                                  vals[k].z - mean, vals[k].w - mean};
                vals[k] = c;
                if (oc) oc[rbase + q] = c;
                const float4 s2v = {c.x * c.x, c.y * c.y, c.z * c.z, c.w * c.w};
                if (osq) osq[rbase + q] = s2v;
                vsum += (s2v.x + s2v.y) + (s2v.z + s2v.w);
            }
        }
        const float total_vsum = combine_block<float, false>(vsum, fscratch);
        const float var = total_vsum * inv_cols_f;
        const float stab = var + eps;
        const float dev = sqrtf(stab);
        const float inv_dev = 1.0f / dev;

        if (threadIdx.x == 0) {
            if (mean_out) mean_out[row] = mean;
            if (var_out) var_out[row] = var;
            if (stab_out) stab_out[row] = stab;
            if (dev_out) dev_out[row] = dev;
        }
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 n4 = {vals[k].x * inv_dev, vals[k].y * inv_dev,
                                   vals[k].z * inv_dev, vals[k].w * inv_dev};
                if (on) on[rbase + q] = n4;
                const float4 g4 = ldg4(&pg[q]);
                const float4 sc4 = {n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
                if (osc) osc[rbase + q] = sc4;
                const float4 b4 = ldg4(&pb[q]);
                dst[rbase + q] = {sc4.x + b4.x, sc4.y + b4.y, sc4.z + b4.z, sc4.w + b4.w};
            }
        }
    }
}

// Fused LayerNorm backward d_x (zero-barrier warp kernel for cols <= 256, blockDim = (32, 4)).
template <unsigned Quads>
__global__ void layernorm_bwd_dx_warp_kernel(uint64_t rows, uint64_t quads,
                                             const float * __restrict__ dy,
                                             const float * __restrict__ norm,
                                             const float * __restrict__ dev,
                                             const float * __restrict__ gamma,
                                             float * __restrict__ dx) {
#ifndef __CUDACC__
    __shared__ float host_scratch[block_size];
#else
    float *host_scratch = nullptr;
#endif
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    float4 * __restrict__ pdx = reinterpret_cast<float4 *>(dx);
    const float inv_cols = 1.0f / float(quads << 2);

    for (uint64_t base_r = uint64_t(blockIdx.x) * blockDim.y; base_r < rows;
         base_r += uint64_t(gridDim.x) * blockDim.y) {
        const uint64_t row = base_r + threadIdx.y;
        const bool active = row < rows;
        const uint64_t rbase = row * quads;
        float4 dn[Quads]{};
        float4 nv[Quads]{};
        float s1 = 0.0f, s2 = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * warp_size;
            if (active && q < quads) {
                const float4 g = ldg4(&pg[q]);
                const float4 d = ldg4(&pdy[rbase + q]);
                const float4 n = ldg4(&pn[rbase + q]);
                const float4 dg = {d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w};
                dn[k] = dg;
                nv[k] = n;
                s1 += (dg.x + dg.y) + (dg.z + dg.w);
                s2 += (dg.x * n.x + dg.y * n.y) + (dg.z * n.z + dg.w * n.w);
            }
        }
        const float sum1 = combine_subwarp<float, false, warp_size>(s1, host_scratch);
        const float sum2 = combine_subwarp<float, false, warp_size>(s2, host_scratch);
        const float m1 = sum1 * inv_cols;
        const float m2 = sum2 * inv_cols;
        const float inv_d = active ? (1.0f / dev[row]) : 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * warp_size;
            if (active && q < quads) {
                pdx[rbase + q] = {
                    (dn[k].x - m1 - nv[k].x * m2) * inv_d,
                    (dn[k].y - m1 - nv[k].y * m2) * inv_d,
                    (dn[k].z - m1 - nv[k].z * m2) * inv_d,
                    (dn[k].w - m1 - nv[k].w * m2) * inv_d
                };
            }
        }
    }
}

// Fused LayerNorm backward d_x (block kernel for 256 < cols <= 2048).
template <unsigned Quads>
__global__ void layernorm_bwd_dx_block_kernel(uint64_t rows, uint64_t quads,
                                              const float * __restrict__ dy,
                                              const float * __restrict__ norm,
                                              const float * __restrict__ dev,
                                              const float * __restrict__ gamma,
                                              float * __restrict__ dx) {
    __shared__ float scratch[scratch_size];
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    float4 * __restrict__ pdx = reinterpret_cast<float4 *>(dx);
    const float inv_cols = 1.0f / float(quads << 2);

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 dn[Quads]{};
        float4 nv[Quads]{};
        float s1 = 0.0f, s2 = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 g = ldg4(&pg[q]);
                const float4 d = ldg4(&pdy[rbase + q]);
                const float4 n = ldg4(&pn[rbase + q]);
                const float4 dg = {d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w};
                dn[k] = dg;
                nv[k] = n;
                s1 += (dg.x + dg.y) + (dg.z + dg.w);
                s2 += (dg.x * n.x + dg.y * n.y) + (dg.z * n.z + dg.w * n.w);
            }
        }
        const float sum1 = combine_block<float, false>(s1, scratch);
        const float sum2 = combine_block<float, false>(s2, scratch);
        const float m1 = sum1 * inv_cols;
        const float m2 = sum2 * inv_cols;
        const float inv_d = 1.0f / dev[row];
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                pdx[rbase + q] = {
                    (dn[k].x - m1 - nv[k].x * m2) * inv_d,
                    (dn[k].y - m1 - nv[k].y * m2) * inv_d,
                    (dn[k].z - m1 - nv[k].z * m2) * inv_d,
                    (dn[k].w - m1 - nv[k].w * m2) * inv_d
                };
            }
        }
    }
}

// Fused LayerNorm backward d_gamma + d_beta in one multi-block strided pass.
__global__ void layernorm_bwd_dgb_kernel(uint64_t rows, uint64_t quads,
                                         const float * __restrict__ dy,
                                         const float * __restrict__ norm,
                                         float * __restrict__ dgamma,
                                         float * __restrict__ dbeta) {
    __shared__ float smem[block_size * 8];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned bx_w = blockDim.x, by_h = blockDim.y;
    const unsigned tid = ty * bx_w + tx;
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    float4 * __restrict__ pdg = dgamma ? reinterpret_cast<float4 *>(dgamma) : nullptr;
    float4 * __restrict__ pdb = dbeta ? reinterpret_cast<float4 *>(dbeta) : nullptr;

    for (uint64_t q_base = uint64_t(blockIdx.x) * bx_w; q_base < quads;
         q_base += uint64_t(gridDim.x) * bx_w) {
        const uint64_t q = q_base + tx;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        if (q < quads) {
            for (uint64_t r = ty; r < rows; r += by_h) {
                const float4 d = ldg4(&pdy[r * quads + q]);
                const float4 n = ldg4(&pn[r * quads + q]);
                b0 += d.x; b1 += d.y; b2 += d.z; b3 += d.w;
                g0 = fmaf(d.x, n.x, g0); g1 = fmaf(d.y, n.y, g1);
                g2 = fmaf(d.z, n.z, g2); g3 = fmaf(d.w, n.w, g3);
            }
        }
        smem[tid * 8 + 0] = b0; smem[tid * 8 + 1] = b1;
        smem[tid * 8 + 2] = b2; smem[tid * 8 + 3] = b3;
        smem[tid * 8 + 4] = g0; smem[tid * 8 + 5] = g1;
        smem[tid * 8 + 6] = g2; smem[tid * 8 + 7] = g3;
        __syncthreads();
        for (unsigned stride = by_h >> 1; stride > 0; stride >>= 1) {
            if (ty < stride) {
                const unsigned other = (ty + stride) * bx_w + tx;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (unsigned c = 0; c < 8; ++c) smem[tid * 8 + c] += smem[other * 8 + c];
            }
            __syncthreads();
        }
        if (ty == 0 && q < quads) {
            if (pdb) {
                pdb[q] = {smem[tx * 8 + 0], smem[tx * 8 + 1],
                          smem[tx * 8 + 2], smem[tx * 8 + 3]};
            }
            if (pdg) {
                pdg[q] = {smem[tx * 8 + 4], smem[tx * 8 + 5],
                          smem[tx * 8 + 6], smem[tx * 8 + 7]};
            }
        }
        __syncthreads();
    }
}

// Register-tiled FlashAttention forward kernel (4 warps x 4 query rows/warp = Br=16, Bc=32).
// Interleaved=true consumes/produces [B, T, H, Dh] directly, eliminating all 4 head permutes;
// Interleaved=false consumes/produces [B, H, T, Dh]. Strict FP32 online softmax.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_fwd_kernel(
    uint32_t B, uint32_t H, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ O) {
    static constexpr uint32_t R = 4;
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t KStride = Bc + 1;
    static constexpr uint32_t VStride = Dh + 1;

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sK[Dh][KStride];
    __shared__ float sV[Bc][VStride];
    __shared__ float sP[Br][KStride];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
    __shared__ int host_iscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
    int *host_iscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const float scale = *scale_ptr;
    const uint64_t hd = uint64_t(H) * Dh;
    const uint64_t row_stride = Interleaved ? hd : Dh;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < H; h += gridDim.y) {
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * hd + uint64_t(h) * Dh
                : (uint64_t(b) * H + h) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * hd + uint64_t(h) * Dh
                : (uint64_t(b) * H + h) * Tq * Dh;
            const uint32_t bh_tq = (b * H + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t lr = ty * R + r;
                    const uint32_t qr = q_base + lr;
                    if (qr < Tq) {
                        const float *pq = Q + q_head_base + uint64_t(qr) * row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32) sQ[lr][d] = pq[d] * scale;
                    }
                }

                float acc[R][Dh / 32];
                float m_i[R], l_i[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    m_i[r] = -CUDART_INF_F;
                    l_i[r] = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) acc[r][c] = 0.0f;
                }

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (mask) {
                        const uint32_t k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = (bh_tq + qr) % mask_rows;
                                    if (mask[uint64_t(mr) * Tk + k_col] > -CUDART_INF_F) any_w = true;
                                }
                            }
                        }
                        const bool w_active = warp_any(any_w, host_iscratch);
                        if (tx == 0) sP[ty][0] = w_active ? 1.0f : 0.0f;
                        __syncthreads();
                        const bool tile_active =
                            (sP[0][0] + sP[1][0] + sP[2][0] + sP[3][0]) > 0.0f;
                        __syncthreads();
                        if (!tile_active) continue;
                    }

#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                        const uint32_t k_idx = k0 + kr;
                        if (k_idx < Tk) {
                            const float *pk = K + kv_base + uint64_t(k_idx) * row_stride;
                            const float *pv = V + kv_base + uint64_t(k_idx) * row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t d = tx; d < Dh; d += 32) {
                                sK[d][kr] = pk[d];
                                sV[kr][d] = pv[d];
                            }
                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t d = tx; d < Dh; d += 32) {
                                sK[d][kr] = 0.0f;
                                sV[kr][d] = 0.0f;
                            }
                        }
                    }
                    __syncthreads();

                    float s[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;
                    const uint32_t k_col = k0 + tx;
                    if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = 0; d < Dh; ++d) {
                            const float kv = sK[d][tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                s[r] = fmaf(sQ[ty * R + r][d], kv, s[r]);
                            }
                        }
                    }

                    float alpha[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        float sv = -CUDART_INF_F;
                        if (qr < Tq && k_col < Tk) {
                            const float mv =
                                mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                            sv = (mv > -CUDART_INF_F) ? (s[r] + mv) : -CUDART_INF_F;
                        }
                        const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                        const float m_new = fmaxf(m_i[r], tmax);
                        const float al = (m_i[r] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(m_i[r] - m_new);
                        const float pv = (sv == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(sv - m_new);
                        const float lsum =
                            combine_subwarp<float, false, warp_size>(pv, host_fscratch);
                        l_i[r] = l_i[r] * al + lsum;
                        m_i[r] = m_new;
                        alpha[r] = al;
                        sP[lr][tx] = pv;
                    }
                    sync_warp();

                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) {
                        const uint32_t d = tx + c * 32;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) acc[r][c] *= alpha[r];
#ifdef __CUDACC__
#pragma unroll 8
#endif
                        for (uint32_t k = 0; k < k_end; ++k) {
                            const float vv = sV[k][d];
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                acc[r][c] = fmaf(sP[ty * R + r][k], vv, acc[r][c]);
                            }
                        }
                    }
                    __syncthreads();
                }

#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t qr = q_base + ty * R + r;
                    if (qr < Tq) {
                        const float inv_l = 1.0f / l_i[r];
                        float *po = O + q_head_base + uint64_t(qr) * row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) po[tx + c * 32] = acc[r][c] * inv_l;
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ void scale_add_row_vec4_kernel(uint64_t rows, uint64_t quads,
                                          const float * __restrict__ x,
                                          const float * __restrict__ scale_ptr,
                                          const float * __restrict__ row_b,
                                          float * __restrict__ scaled_out,
                                          float * __restrict__ out) {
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
            const float4 v = ldg4(&px[base + q]);
            const float4 s4 = {v.x * sc, v.y * sc, v.z * sc, v.w * sc};
            if (os) os[base + q] = s4;
            const float4 b4 = ldg4(&pb[q]);
            dst[base + q] = {s4.x + b4.x, s4.y + b4.y, s4.z + b4.z, s4.w + b4.w};
        }
    }
}

__global__ void bias_permute_0213_vec4_kernel(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t q3,
                                              const float * __restrict__ x,
                                              const float * __restrict__ bias,
                                              float * __restrict__ bias_out,
                                              float * __restrict__ perm_out) {
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pb = reinterpret_cast<const float4 *>(bias);
    float4 *ob = bias_out ? reinterpret_cast<float4 *>(bias_out) : nullptr;
    float4 *op = reinterpret_cast<float4 *>(perm_out);
    for (uint64_t i0 = blockIdx.z; i0 < d0; i0 += gridDim.z) {
        for (uint64_t i1 = blockIdx.y; i1 < d1; i1 += gridDim.y) {
            const uint64_t bias_base = i1 * q3;
            for (uint64_t i2 = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; i2 < d2;
                 i2 += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t src_base = ((i0 * d2 + i2) * d1 + i1) * q3;
                const uint64_t dst_base = ((i0 * d1 + i1) * d2 + i2) * q3;
                for (uint64_t q = threadIdx.x; q < q3; q += blockDim.x) {
                    const float4 v = ldg4(&px[src_base + q]);
                    const float4 b = ldg4(&pb[bias_base + q]);
                    const float4 r = {v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w};
                    if (ob) ob[src_base + q] = r;
                    op[dst_base + q] = r;
                }
            }
        }
    }
}

__global__ void relu_bwd_kernel(uint64_t n, const float * __restrict__ dy,
                                const float * __restrict__ act,
                                float * __restrict__ mask_out, float * __restrict__ dx_out) {
    const uint64_t quads = n >> 2;
    const bool vec = quads > 0 && aligned16(dy) && aligned16(act) && aligned16(dx_out) &&
                     (!mask_out || aligned16(mask_out));
    if (vec) {
        const float4 *pdy = reinterpret_cast<const float4 *>(dy);
        const float4 *pa = reinterpret_cast<const float4 *>(act);
        float4 *om = mask_out ? reinterpret_cast<float4 *>(mask_out) : nullptr;
        float4 *odx = reinterpret_cast<float4 *>(dx_out);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float4 g = ldg4(&pdy[i]), a = ldg4(&pa[i]);
            const float4 m = {a.x > 0.0f ? 1.0f : 0.0f, a.y > 0.0f ? 1.0f : 0.0f,
                              a.z > 0.0f ? 1.0f : 0.0f, a.w > 0.0f ? 1.0f : 0.0f};
            if (om) om[i] = m;
            odx[i] = {g.x * m.x, g.y * m.y, g.z * m.z, g.w * m.w};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float m = act[i] > 0.0f ? 1.0f : 0.0f;
            if (mask_out) mask_out[i] = m;
            dx_out[i] = dy[i] * m;
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float m = act[i] > 0.0f ? 1.0f : 0.0f;
        if (mask_out) mask_out[i] = m;
        dx_out[i] = dy[i] * m;
    }
}

__global__ void mse_fwd_bwd_kernel(uint64_t n, const float * __restrict__ y,
                                   const float * __restrict__ target,
                                   const float * __restrict__ seed_ptr,
                                   const float * __restrict__ inv_n_ptr,
                                   float * __restrict__ loss_out, float * __restrict__ dy_out,
                                   int *invalid_to_reset) {
    __shared__ DS scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
    if (invalid_to_reset && threadIdx.x == 0) *invalid_to_reset = 0;
    const float scale = 2.0f * (*seed_ptr) * (*inv_n_ptr);
    const uint64_t quads = n >> 2;
    const bool vec = quads > 0 && aligned16(y) && aligned16(target) && aligned16(dy_out);
    DS local = {0.0f, 0.0f};
    if (vec) {
        const float4 *py = reinterpret_cast<const float4 *>(y);
        const float4 *pt = reinterpret_cast<const float4 *>(target);
        float4 *pdy = reinterpret_cast<float4 *>(dy_out);
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
        for (uint64_t i = threadIdx.x; i < quads; i += blockDim.x) {
            const float4 a = ldg4(&py[i]), b = ldg4(&pt[i]);
            const float4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
            pdy[i] = {r.x * scale, r.y * scale, r.z * scale, r.w * scale};
            s0 = ds_add_f(s0, r.x * r.x);
            s1 = ds_add_f(s1, r.y * r.y);
            s2 = ds_add_f(s2, r.z * r.z);
            s3 = ds_add_f(s3, r.w * r.w);
        }
        local = ds_add(ds_add(s0, s1), ds_add(s2, s3));
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + threadIdx.x; i < n; i += blockDim.x) {
            const float r = y[i] - target[i];
            dy_out[i] = r * scale;
            local = ds_add_f(local, r * r);
        }
    } else {
        for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float r = y[i] - target[i];
            dy_out[i] = r * scale;
            local = ds_add_f(local, r * r);
        }
    }
    const DS sum = combine_block<DS, false>(local, scratch);
    if (!isfinite(sum.hi)) {
        double dlocal = 0.0;
        for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float r = y[i] - target[i];
            dlocal += double(r * r);
        }
        const double dsum = combine_block<double, false>(dlocal, dscratch);
        if (threadIdx.x == 0) *loss_out = static_cast<float>(dsum / double(n));
    } else if (threadIdx.x == 0) {
        *loss_out = static_cast<float>(ds_to_double(sum) / double(n));
    }
}

__global__ void mse_fwd_bwd_part_kernel(uint64_t n, uint64_t parts,
                                        const float * __restrict__ y,
                                        const float * __restrict__ target,
                                        const float * __restrict__ seed_ptr,
                                        const float * __restrict__ inv_n_ptr,
                                        double * __restrict__ partial,
                                        float * __restrict__ dy_out) {
    __shared__ DS scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
    const float scale = 2.0f * (*seed_ptr) * (*inv_n_ptr);
    const uint64_t part = blockIdx.x;
    const uint64_t quads = n >> 2;
    const bool vec = (n & 3) == 0 && quads > 0 && aligned16(y) && aligned16(target) && aligned16(dy_out);
    DS local = {0.0f, 0.0f};
    if (vec) {
        const float4 *py = reinterpret_cast<const float4 *>(y);
        const float4 *pt = reinterpret_cast<const float4 *>(target);
        float4 *pdy = reinterpret_cast<float4 *>(dy_out);
        const uint64_t stride = parts * blockDim.x;
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
        for (uint64_t i = part * blockDim.x + threadIdx.x; i < quads; i += stride) {
            const float4 a = ldg4(&py[i]), b = ldg4(&pt[i]);
            const float4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
            pdy[i] = {r.x * scale, r.y * scale, r.z * scale, r.w * scale};
            s0 = ds_add_f(s0, r.x * r.x);
            s1 = ds_add_f(s1, r.y * r.y);
            s2 = ds_add_f(s2, r.z * r.z);
            s3 = ds_add_f(s3, r.w * r.w);
        }
        local = ds_add(ds_add(s0, s1), ds_add(s2, s3));
    } else {
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t i = part * blockDim.x + threadIdx.x; i < n; i += stride) {
            const float r = y[i] - target[i];
            dy_out[i] = r * scale;
            local = ds_add_f(local, r * r);
        }
    }
    const DS sum = combine_block<DS, false>(local, scratch);
    if (!isfinite(sum.hi)) {
        const uint64_t stride = parts * blockDim.x;
        double dlocal = 0.0;
        for (uint64_t i = part * blockDim.x + threadIdx.x; i < n; i += stride) {
            const float r = y[i] - target[i];
            dlocal += double(r * r);
        }
        const double dsum = combine_block<double, false>(dlocal, dscratch);
        if (threadIdx.x == 0) partial[part] = dsum;
    } else if (threadIdx.x == 0) {
        partial[part] = ds_to_double(sum);
    }
}

// --- Fused 2-layer ReLU MLP + MSE + Adam/AdamW full training kernels ---

constexpr uint32_t mlp2_smem_floats = 10240; // 40 KB unified bank-conflict-free SMEM

struct Mlp2TrainParams {
    uint32_t B, In, Hid, Out;
    const float *x, *target;
    const float *W1, *b1, *W2, *b2;
    const float *mW1, *vW1, *mb1, *vb1, *mW2, *vW2, *mb2, *vb2;
    float *W1_out, *b1_out, *W2_out, *b2_out;
    float *mW1_out, *vW1_out, *mb1_out, *vb1_out, *mW2_out, *vW2_out, *mb2_out, *vb2_out;
    const float *p1, *b1c, *one, *p2, *b2c;
    float *p1_out, *c1_out, *p2_out, *c2_out;
    const float *a1, *a2, *eps, *lr, *wd;
    const float *seed, *inv_n;
    float *loss_out;
    uint32_t check_flags;
};

__device__ inline int mlp2_adam_update_elem(
    float g, float m, float v, float w,
    float *m_out, float *v_out, float *w_out,
    float a1, float a2, float b1, float b2, float inv_c1, float inv_c2,
    float eps, float lr, float wd, bool has_wd, uint32_t flags) {
    const float mn = m * b1 + g * a1;
    const float vn = v * b2 + (g * g) * a2;
    const float dir = (mn * inv_c1) / (sqrtf(vn * inv_c2) + eps);
    const float delta = has_wd ? (dir + w * wd) : dir;
    const float wn = w - delta * lr;
    *m_out = mn;
    *v_out = vn;
    *w_out = wn;
    return (((flags & 1u) && !isfinite(mn)) || ((flags & 2u) && !isfinite(vn)) ||
            ((flags & 4u) && !isfinite(wn)))
               ? 1
               : 0;
}

// Single-block (up to 512 threads) fused 2-layer MLP trainer caching X, H1, W2, DY in padded SMEM.
// Requires B*(In+1) + B*(Hid+1) + Hid*(Out+1) + B*(Out+1) <= mlp2_smem_floats.
__global__ void mlp2_train_small_kernel(Mlp2TrainParams p, int *invalid, HostValidation *val_out) {
    __shared__ float smem[mlp2_smem_floats];
    __shared__ DS sDS[wide_scratch_size];
    __shared__ int sBad[wide_scratch_size];

    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t B = p.B, In = p.In, Hid = p.Hid, Out = p.Out;
    const uint32_t in_s = In + 1, hid_s = Hid + 1, out_s = Out + 1;
    const uint32_t ih = In * Hid, ho = Hid * Out;
    float *sX = smem;
    float *sH1 = sX + B * in_s;
    float *sW2 = sH1 + B * hid_s;
    float *sDY = sW2 + Hid * out_s;

    // 0. Load X and W2 into padded SMEM (coalesced)
    const uint32_t bi = B * In;
    for (uint32_t idx = tid; idx < bi; idx += nt) {
        const uint32_t r = idx / In, k = idx - r * In;
        sX[r * in_s + k] = p.x[idx];
    }
    for (uint32_t idx = tid; idx < ho; idx += nt) {
        const uint32_t h = idx / Out, o = idx - h * Out;
        sW2[h * out_s + o] = p.W2[idx];
    }
    __syncthreads();

    // 1. Forward Layer 1: reuse coalesced W1[k, h] across rows per thread
    const uint32_t bh = B * Hid;
    if ((nt % Hid) == 0 && (B + (nt / Hid) - 1) / (nt / Hid) <= 8) {
        const uint32_t h = tid % Hid;
        const uint32_t rg = tid / Hid;
        const uint32_t rstep = nt / Hid;
        const float bv = p.b1[h];
        float acc[8];
#ifdef __CUDACC__
#pragma unroll
#endif
        for (uint32_t i = 0; i < 8; ++i) acc[i] = bv;
        for (uint32_t k = 0; k < In; ++k) {
            const float w = p.W1[k * Hid + h];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t r = rg + i * rstep;
                if (r < B) acc[i] = fmaf(sX[r * in_s + k], w, acc[i]);
            }
        }
#ifdef __CUDACC__
#pragma unroll
#endif
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t r = rg + i * rstep;
            if (r < B) sH1[r * hid_s + h] = acc[i] < 0.0f ? 0.0f : acc[i];
        }
    } else {
        for (uint32_t idx = tid; idx < bh; idx += nt) {
            const uint32_t r = idx / Hid, h = idx - r * Hid;
            float acc = p.b1[h];
            for (uint32_t k = 0; k < In; ++k) acc = fmaf(sX[r * in_s + k], p.W1[k * Hid + h], acc);
            sH1[r * hid_s + h] = acc < 0.0f ? 0.0f : acc;
        }
    }
    __syncthreads();

    // 2. Forward Layer 2 + MSE loss + d_y
    const uint32_t bo = B * Out;
    const float dscale = 2.0f * (*p.seed) * (*p.inv_n);
    DS loss_local = {0.0f, 0.0f};
    for (uint32_t idx = tid; idx < bo; idx += nt) {
        const uint32_t r = idx / Out, o = idx - r * Out;
        float acc = p.b2[o];
        for (uint32_t h = 0; h < Hid; ++h) acc = fmaf(sH1[r * hid_s + h], sW2[h * out_s + o], acc);
        const float res = acc - p.target[idx];
        sDY[r * out_s + o] = res * dscale;
        loss_local = ds_add_f(loss_local, res * res);
    }
    const DS loss_sum = combine_block_wide<DS>(loss_local, sDS);
    const float loss_val = static_cast<float>(ds_to_double(loss_sum) / double(bo));
    if (tid == 0) *p.loss_out = loss_val;
    __syncthreads();

    // 3. Adam powers + dW2 / db2 + Adam updates for Layer 2
    const float b1c = *p.b1c, b2c = *p.b2c;
    const float a1 = *p.a1, a2 = *p.a2;
    const float one = *p.one;
    const float n1 = (*p.p1) * b1c, c1 = one - n1;
    const float n2 = (*p.p2) * b2c, c2 = one - n2;
    const float inv_c1 = 1.0f / c1, inv_c2 = 1.0f / c2;
    const float eps = *p.eps, lr = *p.lr;
    const float wd = p.wd ? *p.wd : 0.0f;
    const bool has_wd = p.wd != nullptr;

    int local_bad = 0;
    if (tid == 0) {
        *p.p1_out = n1;
        *p.c1_out = c1;
        *p.p2_out = n2;
        *p.c2_out = c2;
        if (((p.check_flags & 1u) && !isfinite(n1)) ||
            ((p.check_flags & 2u) && !isfinite(n2))) {
            local_bad = 1;
        }
    }

    for (uint32_t idx = tid; idx < ho; idx += nt) {
        const uint32_t h = idx / Out, o = idx - h * Out;
        float g = 0.0f;
        for (uint32_t r = 0; r < B; ++r) g = fmaf(sH1[r * hid_s + h], sDY[r * out_s + o], g);
        local_bad |= mlp2_adam_update_elem(
            g, p.mW2[idx], p.vW2[idx], sW2[h * out_s + o],
            &p.mW2_out[idx], &p.vW2_out[idx], &p.W2_out[idx],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 8) & 7u);
    }
    for (uint32_t o = tid; o < Out; o += nt) {
        DS gs = {0.0f, 0.0f};
        for (uint32_t r = 0; r < B; ++r) gs = ds_add_f(gs, sDY[r * out_s + o]);
        local_bad |= mlp2_adam_update_elem(
            static_cast<float>(ds_to_double(gs)), p.mb2[o], p.vb2[o], p.b2[o],
            &p.mb2_out[o], &p.vb2_out[o], &p.b2_out[o],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 11) & 7u);
    }
    __syncthreads();

    // 4. Backward Layer 2 + ReLU in-place into sH1
    for (uint32_t idx = tid; idx < bh; idx += nt) {
        const uint32_t r = idx / Hid, h = idx - r * Hid;
        if (sH1[r * hid_s + h] > 0.0f) {
            float g = 0.0f;
            for (uint32_t o = 0; o < Out; ++o) g = fmaf(sDY[r * out_s + o], sW2[h * out_s + o], g);
            sH1[r * hid_s + h] = g;
        } else {
            sH1[r * hid_s + h] = 0.0f;
        }
    }
    __syncthreads();

    // 5. dW1 / db1 + Adam updates for Layer 1
    for (uint32_t idx = tid; idx < ih; idx += nt) {
        const uint32_t k = idx / Hid, h = idx - k * Hid;
        float g = 0.0f;
        for (uint32_t r = 0; r < B; ++r) g = fmaf(sX[r * in_s + k], sH1[r * hid_s + h], g);
        local_bad |= mlp2_adam_update_elem(
            g, p.mW1[idx], p.vW1[idx], p.W1[idx],
            &p.mW1_out[idx], &p.vW1_out[idx], &p.W1_out[idx],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 2) & 7u);
    }
    for (uint32_t h = tid; h < Hid; h += nt) {
        DS gs = {0.0f, 0.0f};
        for (uint32_t r = 0; r < B; ++r) gs = ds_add_f(gs, sH1[r * hid_s + h]);
        local_bad |= mlp2_adam_update_elem(
            static_cast<float>(ds_to_double(gs)), p.mb1[h], p.vb1[h], p.b1[h],
            &p.mb1_out[h], &p.vb1_out[h], &p.b1_out[h],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 5) & 7u);
    }

    const int bad_sum = combine_block_wide<int>(local_bad, sBad);
    if (tid == 0) {
        const int failed = bad_sum != 0 ? 1 : 0;
        if (invalid) *invalid = failed;
        if (val_out) {
            val_out->failed = failed;
            val_out->loss = loss_val;
        }
    }
}

// Multi-SM Stage 1 for 2-layer MLP training: dynamic SMEM + zero-div tiled loops + 128B-aligned stride.
__global__ void mlp2_train_part_kernel(Mlp2TrainParams p, uint32_t chunk_rows, uint32_t parts,
                                       uint32_t gstride, double * __restrict__ loss_partial,
                                       float * __restrict__ grad_partial, int *invalid) {
#ifdef __CUDACC__
    extern __shared__ float smem[];
#else
    __shared__ float smem[mlp2_smem_floats];
#endif
    __shared__ DS sDS[scratch_size];

    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t part = blockIdx.x;
    if (part == 0 && tid == 0 && invalid) *invalid = 0;

    const uint32_t B = p.B, In = p.In, Hid = p.Hid, Out = p.Out;
    const uint32_t in_s = In + 1, hid_s = Hid + 1, out_s = Out + 1;
    const uint32_t ih = In * Hid, ho = Hid * Out;
    float * __restrict__ gW1 = grad_partial + uint64_t(part) * gstride;
    float * __restrict__ gb1 = gW1 + ih;
    float * __restrict__ gW2 = gb1 + Hid;
    float * __restrict__ gb2 = gW2 + ho;

    float *sX = smem;
    float *sH1 = sX + chunk_rows * in_s;
    float *sW2 = sH1 + chunk_rows * hid_s;
    float *sDY = sW2 + Hid * out_s;

    const bool fast_in = (nt % In) == 0;
    const bool fast_hid = (nt % Hid) == 0;
    const bool fast_out = (nt % Out) == 0;
    const uint32_t x_rstep = fast_in ? (nt / In) : 1;
    const uint32_t x_col = fast_in ? (tid % In) : 0;
    const uint32_t x_rg = fast_in ? (tid / In) : 0;
    const uint32_t h_rstep = fast_hid ? (nt / Hid) : 1;
    const uint32_t h_col = fast_hid ? (tid % Hid) : 0;
    const uint32_t h_rg = fast_hid ? (tid / Hid) : 0;
    const uint32_t o_rstep = fast_out ? (nt / Out) : 1;
    const uint32_t o_col = fast_out ? (tid % Out) : 0;
    const uint32_t o_rg = fast_out ? (tid / Out) : 0;

    if (fast_out) {
        for (uint32_t h = o_rg; h < Hid; h += o_rstep) sW2[h * out_s + o_col] = p.W2[h * Out + o_col];
    } else {
        for (uint32_t idx = tid; idx < ho; idx += nt) {
            const uint32_t h = idx / Out, o = idx - h * Out;
            sW2[h * out_s + o] = p.W2[idx];
        }
    }

    const float dscale = 2.0f * (*p.seed) * (*p.inv_n);
    DS loss_local = {0.0f, 0.0f};
    bool first_chunk = true;

    for (uint32_t r0 = part * chunk_rows; r0 < B; r0 += parts * chunk_rows) {
        const uint32_t cb = (B - r0) < chunk_rows ? (B - r0) : chunk_rows;
        if (fast_in) {
            for (uint32_t r = x_rg; r < cb; r += x_rstep)
                sX[r * in_s + x_col] = p.x[uint64_t(r0 + r) * In + x_col];
        } else {
            const uint32_t bi = cb * In;
            for (uint32_t idx = tid; idx < bi; idx += nt) {
                const uint32_t r = idx / In, k = idx - r * In;
                sX[r * in_s + k] = p.x[uint64_t(r0 + r) * In + k];
            }
        }
        __syncthreads();

        if (fast_hid) {
            const float bv1 = p.b1[h_col];
            for (uint32_t rb = h_rg; rb < cb; rb += h_rstep * 4) {
                float a0 = bv1, a1 = bv1, a2 = bv1, a3 = bv1;
                const uint32_t r1 = rb + h_rstep;
                const uint32_t r2 = rb + h_rstep * 2;
                const uint32_t r3 = rb + h_rstep * 3;
                for (uint32_t k = 0; k < In; ++k) {
                    const float w = p.W1[k * Hid + h_col];
                    a0 = fmaf(sX[rb * in_s + k], w, a0);
                    if (r1 < cb) a1 = fmaf(sX[r1 * in_s + k], w, a1);
                    if (r2 < cb) a2 = fmaf(sX[r2 * in_s + k], w, a2);
                    if (r3 < cb) a3 = fmaf(sX[r3 * in_s + k], w, a3);
                }
                sH1[rb * hid_s + h_col] = a0 < 0.0f ? 0.0f : a0;
                if (r1 < cb) sH1[r1 * hid_s + h_col] = a1 < 0.0f ? 0.0f : a1;
                if (r2 < cb) sH1[r2 * hid_s + h_col] = a2 < 0.0f ? 0.0f : a2;
                if (r3 < cb) sH1[r3 * hid_s + h_col] = a3 < 0.0f ? 0.0f : a3;
            }
        } else {
            const uint32_t bh = cb * Hid;
            for (uint32_t idx = tid; idx < bh; idx += nt) {
                const uint32_t r = idx / Hid, h = idx - r * Hid;
                float acc = p.b1[h];
                for (uint32_t k = 0; k < In; ++k)
                    acc = fmaf(sX[r * in_s + k], p.W1[k * Hid + h], acc);
                sH1[r * hid_s + h] = acc < 0.0f ? 0.0f : acc;
            }
        }
        __syncthreads();

        if (fast_out) {
            const float bv2 = p.b2[o_col];
            for (uint32_t r = o_rg; r < cb; r += o_rstep) {
                float acc = bv2;
                for (uint32_t h = 0; h < Hid; ++h)
                    acc = fmaf(sH1[r * hid_s + h], sW2[h * out_s + o_col], acc);
                const float res = acc - p.target[uint64_t(r0 + r) * Out + o_col];
                sDY[r * out_s + o_col] = res * dscale;
                loss_local = ds_add_f(loss_local, res * res);
            }
        } else {
            const uint32_t bo = cb * Out;
            for (uint32_t idx = tid; idx < bo; idx += nt) {
                const uint32_t r = idx / Out, o = idx - r * Out;
                float acc = p.b2[o];
                for (uint32_t h = 0; h < Hid; ++h)
                    acc = fmaf(sH1[r * hid_s + h], sW2[h * out_s + o], acc);
                const float res = acc - p.target[uint64_t(r0 + r) * Out + o];
                sDY[r * out_s + o] = res * dscale;
                loss_local = ds_add_f(loss_local, res * res);
            }
        }
        __syncthreads();

        if (fast_out) {
            for (uint32_t h = o_rg; h < Hid; h += o_rstep) {
                float g = 0.0f;
                for (uint32_t r = 0; r < cb; ++r)
                    g = fmaf(sH1[r * hid_s + h], sDY[r * out_s + o_col], g);
                const uint32_t idx = h * Out + o_col;
                gW2[idx] = first_chunk ? g : (gW2[idx] + g);
            }
        } else {
            for (uint32_t idx = tid; idx < ho; idx += nt) {
                const uint32_t h = idx / Out, o = idx - h * Out;
                float g = 0.0f;
                for (uint32_t r = 0; r < cb; ++r)
                    g = fmaf(sH1[r * hid_s + h], sDY[r * out_s + o], g);
                gW2[idx] = first_chunk ? g : (gW2[idx] + g);
            }
        }
        for (uint32_t o = tid; o < Out; o += nt) {
            float g = 0.0f;
            for (uint32_t r = 0; r < cb; ++r) g += sDY[r * out_s + o];
            gb2[o] = first_chunk ? g : (gb2[o] + g);
        }
        __syncthreads();

        if (fast_hid) {
            for (uint32_t r = h_rg; r < cb; r += h_rstep) {
                if (sH1[r * hid_s + h_col] > 0.0f) {
                    float g = 0.0f;
                    for (uint32_t o = 0; o < Out; ++o)
                        g = fmaf(sDY[r * out_s + o], sW2[h_col * out_s + o], g);
                    sH1[r * hid_s + h_col] = g;
                } else {
                    sH1[r * hid_s + h_col] = 0.0f;
                }
            }
        } else {
            const uint32_t bh = cb * Hid;
            for (uint32_t idx = tid; idx < bh; idx += nt) {
                const uint32_t r = idx / Hid, h = idx - r * Hid;
                if (sH1[r * hid_s + h] > 0.0f) {
                    float g = 0.0f;
                    for (uint32_t o = 0; o < Out; ++o)
                        g = fmaf(sDY[r * out_s + o], sW2[h * out_s + o], g);
                    sH1[r * hid_s + h] = g;
                } else {
                    sH1[r * hid_s + h] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (fast_hid) {
            for (uint32_t k = h_rg; k < In; k += h_rstep * 2) {
                const uint32_t k1 = k + h_rstep;
                float g0 = 0.0f, g1 = 0.0f;
                for (uint32_t r = 0; r < cb; ++r) {
                    const float dh = sH1[r * hid_s + h_col];
                    g0 = fmaf(sX[r * in_s + k], dh, g0);
                    if (k1 < In) g1 = fmaf(sX[r * in_s + k1], dh, g1);
                }
                const uint32_t i0 = k * Hid + h_col;
                gW1[i0] = first_chunk ? g0 : (gW1[i0] + g0);
                if (k1 < In) {
                    const uint32_t i1 = k1 * Hid + h_col;
                    gW1[i1] = first_chunk ? g1 : (gW1[i1] + g1);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < ih; idx += nt) {
                const uint32_t k = idx / Hid, h = idx - k * Hid;
                float g = 0.0f;
                for (uint32_t r = 0; r < cb; ++r)
                    g = fmaf(sX[r * in_s + k], sH1[r * hid_s + h], g);
                gW1[idx] = first_chunk ? g : (gW1[idx] + g);
            }
        }
        for (uint32_t h = tid; h < Hid; h += nt) {
            float g = 0.0f;
            for (uint32_t r = 0; r < cb; ++r) g += sH1[r * hid_s + h];
            gb1[h] = first_chunk ? g : (gb1[h] + g);
        }
        first_chunk = false;
        __syncthreads();
    }

    const DS loss_sum = combine_block<DS, false>(loss_local, sDS);
    if (tid == 0) loss_partial[part] = ds_to_double(loss_sum);
}

// Multi-SM Stage 2: 4-way unrolled partial reduction + conditional device_fence() publish.
__global__ void mlp2_train_finish_kernel(Mlp2TrainParams p, uint32_t parts, uint32_t gstride,
                                         const double * __restrict__ loss_partial,
                                         const float * __restrict__ grad_partial,
                                         int *invalid, int *done_cnt, HostValidation *val_out) {
    __shared__ int block_bad;
    if (threadIdx.x == 0) block_bad = 0;
    __syncthreads();

    const uint32_t In = p.In, Hid = p.Hid, Out = p.Out;
    const uint32_t ih = In * Hid, ho = Hid * Out;
    const uint32_t off_b1 = ih;
    const uint32_t off_W2 = off_b1 + Hid;
    const uint32_t off_b2 = off_W2 + ho;
    const uint32_t total = off_b2 + Out;

    const float b1c = *p.b1c, b2c = *p.b2c;
    const float a1 = *p.a1, a2 = *p.a2;
    const float one = *p.one;
    const float n1 = (*p.p1) * b1c, c1 = one - n1;
    const float n2 = (*p.p2) * b2c, c2 = one - n2;
    const float inv_c1 = 1.0f / c1, inv_c2 = 1.0f / c2;
    const float eps = *p.eps, lr = *p.lr;
    const float wd = p.wd ? *p.wd : 0.0f;
    const bool has_wd = p.wd != nullptr;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double ltot = 0.0;
        for (uint32_t q = 0; q < parts; ++q) ltot += loss_partial[q];
        *p.loss_out = static_cast<float>(ltot / double(uint64_t(p.B) * Out));
        *p.p1_out = n1;
        *p.c1_out = c1;
        *p.p2_out = n2;
        *p.c2_out = c2;
        if (((p.check_flags & 1u) && !isfinite(n1)) ||
            ((p.check_flags & 2u) && !isfinite(n2))) {
            atomicExch(invalid, 1);
            atomicExch(&block_bad, 1);
        }
    }

    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < total) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        uint32_t q = 0;
        for (; q + 3 < parts; q += 4) {
            g0 += grad_partial[uint64_t(q) * gstride + gid];
            g1 += grad_partial[uint64_t(q + 1) * gstride + gid];
            g2 += grad_partial[uint64_t(q + 2) * gstride + gid];
            g3 += grad_partial[uint64_t(q + 3) * gstride + gid];
        }
        float g = (g0 + g1) + (g2 + g3);
        for (; q < parts; ++q) g += grad_partial[uint64_t(q) * gstride + gid];
        int bad = 0;
        if (gid < off_b1) {
            const uint32_t idx = gid;
            bad = mlp2_adam_update_elem(
                g, p.mW1[idx], p.vW1[idx], p.W1[idx],
                &p.mW1_out[idx], &p.vW1_out[idx], &p.W1_out[idx],
                a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 2) & 7u);
        } else if (gid < off_W2) {
            const uint32_t idx = gid - off_b1;
            bad = mlp2_adam_update_elem(
                g, p.mb1[idx], p.vb1[idx], p.b1[idx],
                &p.mb1_out[idx], &p.vb1_out[idx], &p.b1_out[idx],
                a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 5) & 7u);
        } else if (gid < off_b2) {
            const uint32_t idx = gid - off_W2;
            bad = mlp2_adam_update_elem(
                g, p.mW2[idx], p.vW2[idx], p.W2[idx],
                &p.mW2_out[idx], &p.vW2_out[idx], &p.W2_out[idx],
                a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 8) & 7u);
        } else {
            const uint32_t idx = gid - off_b2;
            bad = mlp2_adam_update_elem(
                g, p.mb2[idx], p.vb2[idx], p.b2[idx],
                &p.mb2_out[idx], &p.vb2_out[idx], &p.b2_out[idx],
                a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 11) & 7u);
        }
        if (bad) {
            atomicExch(invalid, 1);
            atomicExch(&block_bad, 1);
        }
    }

    __syncthreads();
    if (blockIdx.x == 0 || block_bad) device_fence();
    if (threadIdx.x == 0 && done_cnt && val_out) {
        if (atomicAdd(done_cnt, 1) == int(gridDim.x - 1)) {
            *done_cnt = 0;
            val_out->failed = *invalid;
            val_out->loss = *p.loss_out;
        }
    }
}

// --- Fused optimizer kernels ---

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

constexpr unsigned max_adam_batch = 16;

struct AdamTensorDesc {
    uint64_t n;
    const float *grad;
    const float *m_in;
    const float *v_in;
    const float *w_in;
    float *m_out;
    float *v_out;
    float *w_out;
    uint32_t block_start;
    uint32_t flags;
};

struct AdamMultiBatch {
    uint32_t count;
    uint32_t has_powers;
    uint32_t pow_flags;
    uint32_t pad;
    const float *p1;
    const float *b1;
    const float *one;
    float *p1_out;
    float *c1_out;
    const float *p2;
    const float *b2;
    float *p2_out;
    float *c2_out;
    const float *a1;
    const float *a2;
    const float *c1_in;
    const float *c2_in;
    const float *eps;
    const float *lr;
    const float *wd;
    AdamTensorDesc t[max_adam_batch];
};

__global__ void adam_multi_step_kernel(AdamMultiBatch batch, int *invalid) {
    const float b1 = *batch.b1, b2 = *batch.b2;
    const float a1 = *batch.a1, a2 = *batch.a2;
    float c1, c2;
    if (batch.has_powers) {
        const float o = *batch.one;
        const float n1 = (*batch.p1) * b1;
        c1 = o - n1;
        const float n2 = (*batch.p2) * b2;
        c2 = o - n2;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *batch.p1_out = n1;
            *batch.c1_out = c1;
            *batch.p2_out = n2;
            *batch.c2_out = c2;
            if (((batch.pow_flags & 1u) && !isfinite(n1)) ||
                ((batch.pow_flags & 2u) && !isfinite(n2))) {
                atomicExch(invalid, 1);
            }
        }
    } else {
        c1 = *batch.c1_in;
        c2 = *batch.c2_in;
    }

    const uint32_t bid = blockIdx.x;
    AdamTensorDesc d = batch.t[0];
#ifdef __CUDACC__
#pragma unroll
#endif
    for (uint32_t k = 1; k < max_adam_batch; ++k) {
        if (k < batch.count && bid >= batch.t[k].block_start) d = batch.t[k];
    }
    const uint32_t local_block = bid - d.block_start;
    const uint64_t n = d.n;
    const float eps = *batch.eps, lr = *batch.lr;
    const float wd = batch.wd ? *batch.wd : 0.0f;
    const bool has_wd = batch.wd != nullptr;
    const bool check_m = (d.flags & 1u) != 0;
    const bool check_v = (d.flags & 2u) != 0;
    const bool check_w = (d.flags & 4u) != 0;
    const float inv_c1 = 1.0f / c1;
    const float inv_c2 = 1.0f / c2;

    auto update_one = [&](float g, float m, float v, float w, float &mn, float &vn, float &wn) {
        const float sq = g * g;
        mn = m * b1 + g * a1;
        vn = v * b2 + sq * a2;
        const float dir = (mn * inv_c1) / (sqrtf(vn * inv_c2) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_m && !isfinite(mn)) || (check_v && !isfinite(vn)) || (check_w && !isfinite(wn)))
            atomicExch(invalid, 1);
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(d.grad) && aligned16(d.m_in) && aligned16(d.v_in) &&
                      aligned16(d.w_in) && aligned16(d.m_out) && aligned16(d.v_out) &&
                      aligned16(d.w_out);
    const uint64_t tid = uint64_t(local_block) * blockDim.x + threadIdx.x;
    if (vec4) {
        if (tid < quads) {
            const float4 g4 = reinterpret_cast<const float4 *>(d.grad)[tid];
            const float4 m4 = reinterpret_cast<const float4 *>(d.m_in)[tid];
            const float4 v4 = reinterpret_cast<const float4 *>(d.v_in)[tid];
            const float4 w4 = reinterpret_cast<const float4 *>(d.w_in)[tid];
            float4 mn4{}, vn4{}, wn4{};
            update_one(g4.x, m4.x, v4.x, w4.x, mn4.x, vn4.x, wn4.x);
            update_one(g4.y, m4.y, v4.y, w4.y, mn4.y, vn4.y, wn4.y);
            update_one(g4.z, m4.z, v4.z, w4.z, mn4.z, vn4.z, wn4.z);
            update_one(g4.w, m4.w, v4.w, w4.w, mn4.w, vn4.w, wn4.w);
            reinterpret_cast<float4 *>(d.m_out)[tid] = mn4;
            reinterpret_cast<float4 *>(d.v_out)[tid] = vn4;
            reinterpret_cast<float4 *>(d.w_out)[tid] = wn4;
        }
        const uint64_t tail = quads << 2;
        if (tail + tid < n) {
            const uint64_t i = tail + tid;
            float mn, vn, wn;
            update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
            d.m_out[i] = mn;
            d.v_out[i] = vn;
            d.w_out[i] = wn;
        }
        return;
    }
    if (tid < n) {
        float mn, vn, wn;
        update_one(d.grad[tid], d.m_in[tid], d.v_in[tid], d.w_in[tid], mn, vn, wn);
        d.m_out[tid] = mn;
        d.v_out[tid] = vn;
        d.w_out[tid] = wn;
    }
}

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

__global__ void pack_validation_kernel(const int *invalid, const float *objective,
                                       HostValidation *dst) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst->failed = *invalid;
        dst->loss = *objective;
    }
}

} // namespace heme
