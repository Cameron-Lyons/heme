// Fused LayerNorm & RMSNorm (with optional residual add and native FP16/BF16) forward & backward kernels.
#pragma once

#include "common.cuh"

namespace heme {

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

// Single-pass LayerNorm (+ optional fused residual add) shared by warp (<= 256) and block (<= 2048) kernels.
template <unsigned Quads, bool IsWarp, bool HasRes = false>
__device__ HEME_FORCEINLINE void layernorm_full_vec4_impl(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ res,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ gamma, const float * __restrict__ beta,
    float * __restrict__ res_out,
    float * __restrict__ mean_out, float * __restrict__ centered_out, float * __restrict__ sq_out,
    float * __restrict__ var_out, float * __restrict__ stab_out, float * __restrict__ dev_out,
    float * __restrict__ norm_out, float * __restrict__ scaled_out, float * __restrict__ out,
    DS *scratch, float *fscratch) {
    if constexpr (!HasRes) {
        (void)res;
        (void)res_out;
    }
    const uint64_t cols = quads << 2;
    const double inv_cols_d = 1.0 / double(cols);
    const float inv_cols_f = 1.0f / float(cols);
    const float eps = *eps_ptr;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ pr = HasRes ? reinterpret_cast<const float4 *>(res) : nullptr;
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(beta);
    float4 * __restrict__ or_out = (HasRes && res_out) ? reinterpret_cast<float4 *>(res_out) : nullptr;
    float4 * __restrict__ oc = centered_out ? reinterpret_cast<float4 *>(centered_out) : nullptr;
    float4 * __restrict__ osq = sq_out ? reinterpret_cast<float4 *>(sq_out) : nullptr;
    float4 * __restrict__ on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 * __restrict__ osc = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);

    const uint64_t row_init = IsWarp ? uint64_t(blockIdx.x) * blockDim.y : uint64_t(blockIdx.x);
    const uint64_t row_step = IsWarp ? uint64_t(gridDim.x) * blockDim.y : uint64_t(gridDim.x);
    const uint64_t lane_stride = IsWarp ? uint64_t(warp_size) : uint64_t(blockDim.x);

    for (uint64_t base_row = row_init; base_row < rows; base_row += row_step) {
        const uint64_t row = IsWarp ? (base_row + threadIdx.y) : base_row;
        const bool active = IsWarp ? (row < rows) : true;
        const uint64_t rbase = row * quads;
        float4 vals[Quads]{};
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f};
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
            if (active && q < quads) {
                float4 v = ldg4(&px[rbase + q]);
                if constexpr (HasRes) {
                    const float4 rv = ldg4(&pr[rbase + q]);
                    v = {v.x + rv.x, v.y + rv.y, v.z + rv.z, v.w + rv.w};
                    if (or_out) or_out[rbase + q] = v;
                }
                vals[k] = v;
                s0 = ds_add_f(ds_add_f(s0, v.x), v.y);
                s1 = ds_add_f(ds_add_f(s1, v.z), v.w);
            }
        }
        DS total_sum;
        if constexpr (IsWarp) {
            total_sum = combine_subwarp<DS, false, warp_size>(ds_add(s0, s1), scratch);
        } else {
            total_sum = combine_block<DS, false>(ds_add(s0, s1), scratch);
        }
        const float mean = static_cast<float>(ds_to_double(total_sum) * inv_cols_d);

        // Squares c^2 are non-negative (no cancellation), so FP32 accumulation is accurate and lean.
        float vsum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
        float total_vsum;
        if constexpr (IsWarp) {
            total_vsum = combine_subwarp<float, false, warp_size>(vsum, fscratch);
        } else {
            total_vsum = combine_block<float, false>(vsum, fscratch);
        }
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
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
    layernorm_full_vec4_impl<Quads, true, false>(
        rows, quads, x, nullptr, eps_ptr, gamma, beta, nullptr, mean_out, centered_out, sq_out,
        var_out, stab_out, dev_out, norm_out, scaled_out, out, host_scratch, host_fscratch);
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
    layernorm_full_vec4_impl<Quads, false, false>(
        rows, quads, x, nullptr, eps_ptr, gamma, beta, nullptr, mean_out, centered_out, sq_out,
        var_out, stab_out, dev_out, norm_out, scaled_out, out, scratch, fscratch);
}

// Fused Residual Add + LayerNorm (warp & block kernels).
template <unsigned Quads>
__global__ void res_layernorm_full_vec4_warp_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ res,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ gamma, const float * __restrict__ beta,
    float * __restrict__ res_out,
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
    layernorm_full_vec4_impl<Quads, true, true>(
        rows, quads, x, res, eps_ptr, gamma, beta, res_out, mean_out, centered_out, sq_out,
        var_out, stab_out, dev_out, norm_out, scaled_out, out, host_scratch, host_fscratch);
}

template <unsigned Quads>
__global__ void res_layernorm_full_vec4_block_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ res,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ gamma, const float * __restrict__ beta,
    float * __restrict__ res_out,
    float * __restrict__ mean_out, float * __restrict__ centered_out, float * __restrict__ sq_out,
    float * __restrict__ var_out, float * __restrict__ stab_out, float * __restrict__ dev_out,
    float * __restrict__ norm_out, float * __restrict__ scaled_out, float * __restrict__ out) {
    __shared__ DS scratch[scratch_size];
    __shared__ float fscratch[scratch_size];
    layernorm_full_vec4_impl<Quads, false, true>(
        rows, quads, x, res, eps_ptr, gamma, beta, res_out, mean_out, centered_out, sq_out,
        var_out, stab_out, dev_out, norm_out, scaled_out, out, scratch, fscratch);
}

// Native FP16 / BF16 LayerNorm (+ optional residual add) with FP32 accumulation (64-bit vectorized).
template <bool IsBf16>
__global__ void layernorm_half_kernel(
    uint64_t rows, uint64_t quads,
    const uint16_t * __restrict__ x, const uint16_t * __restrict__ res,
    const void * __restrict__ eps_raw, uint32_t eps_dtype,
    const uint16_t * __restrict__ gamma, const uint16_t * __restrict__ beta,
    uint16_t * __restrict__ res_out, uint16_t * __restrict__ out) {
    __shared__ float scratch[scratch_size];
    const uint64_t cols = quads << 2;
    const float inv_cols = 1.0f / float(cols);
    const float eps = load_scalar_as_f32(eps_raw, eps_dtype, 0);
    const uint64_t *px = reinterpret_cast<const uint64_t *>(x);
    const uint64_t *pr = res ? reinterpret_cast<const uint64_t *>(res) : nullptr;
    const uint64_t *pg = reinterpret_cast<const uint64_t *>(gamma);
    const uint64_t *pb = reinterpret_cast<const uint64_t *>(beta);
    uint64_t *or_out = res_out ? reinterpret_cast<uint64_t *>(res_out) : nullptr;
    uint64_t *dst = reinterpret_cast<uint64_t *>(out);

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float sum = 0.0f;
        float sq_sum = 0.0f;
        for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
            float4 v = unpack4_f16_bf16<IsBf16>(ldg_u64(&px[rbase + q]));
            if (pr) {
                const float4 rv = unpack4_f16_bf16<IsBf16>(ldg_u64(&pr[rbase + q]));
                v = {v.x + rv.x, v.y + rv.y, v.z + rv.z, v.w + rv.w};
                if (or_out) or_out[rbase + q] = pack4_f16_bf16<IsBf16>(v);
            }
            sum += (v.x + v.y) + (v.z + v.w);
            sq_sum += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
        const float mean = combine_block<float, false>(sum, scratch) * inv_cols;
        const float mean_sq = combine_block<float, false>(sq_sum, scratch) * inv_cols;
        const float var = mean_sq - mean * mean;
        const float inv_dev = 1.0f / sqrtf((var < 0.0f ? 0.0f : var) + eps); // fmaxf would drop a NaN
        const uint64_t *src2 = or_out ? or_out : px;
        const bool need_add2 = (pr != nullptr) && (or_out == nullptr);
        for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
            float4 v = unpack4_f16_bf16<IsBf16>(ldg_u64(&src2[rbase + q]));
            if (need_add2) {
                const float4 rv = unpack4_f16_bf16<IsBf16>(ldg_u64(&pr[rbase + q]));
                v = {v.x + rv.x, v.y + rv.y, v.z + rv.z, v.w + rv.w};
            }
            const float4 g4 = unpack4_f16_bf16<IsBf16>(ldg_u64(&pg[q]));
            const float4 b4 = unpack4_f16_bf16<IsBf16>(ldg_u64(&pb[q]));
            dst[rbase + q] = pack4_f16_bf16<IsBf16>({
                (v.x - mean) * inv_dev * g4.x + b4.x,
                (v.y - mean) * inv_dev * g4.y + b4.y,
                (v.z - mean) * inv_dev * g4.z + b4.z,
                (v.w - mean) * inv_dev * g4.w + b4.w});
        }
    }
}

// Fused LayerNorm backward d_x implementation shared by warp and block kernels.
template <unsigned Quads, bool IsWarp>
__device__ HEME_FORCEINLINE void layernorm_bwd_dx_impl(uint64_t rows, uint64_t quads,
                                                       const float * __restrict__ dy,
                                                       const float * __restrict__ norm,
                                                       const float * __restrict__ dev,
                                                       const float * __restrict__ gamma,
                                                       float * __restrict__ dx,
                                                       const float * __restrict__ scale1_ptr,
                                                       const float * __restrict__ scale2_ptr,
                                                       float *scratch) {
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    float4 * __restrict__ pdx = reinterpret_cast<float4 *>(dx);
    const float inv_cols = 1.0f / float(quads << 2);
    const float s1_scale = scale2_ptr ? *scale2_ptr : inv_cols;
    const float s2_scale = scale1_ptr ? *scale1_ptr : inv_cols;

    const uint64_t row_init = IsWarp ? uint64_t(blockIdx.x) * blockDim.y : uint64_t(blockIdx.x);
    const uint64_t row_step = IsWarp ? uint64_t(gridDim.x) * blockDim.y : uint64_t(gridDim.x);
    const uint64_t lane_stride = IsWarp ? uint64_t(warp_size) : uint64_t(blockDim.x);

    for (uint64_t base_r = row_init; base_r < rows; base_r += row_step) {
        const uint64_t row = IsWarp ? (base_r + threadIdx.y) : base_r;
        const bool active = IsWarp ? (row < rows) : true;
        const uint64_t rbase = row * quads;
        float4 dn[Quads]{};
        float4 nv[Quads]{};
        float s1 = 0.0f, s2 = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
        float sum1, sum2;
        if constexpr (IsWarp) {
            sum1 = combine_subwarp<float, false, warp_size>(s1, scratch);
            sum2 = combine_subwarp<float, false, warp_size>(s2, scratch);
        } else {
            sum1 = combine_block<float, false>(s1, scratch);
            sum2 = combine_block<float, false>(s2, scratch);
        }
        const float m1 = sum1 * s1_scale;
        const float m2 = sum2 * s2_scale;
        const float inv_d = active ? (1.0f / dev[row]) : 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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

// Fused LayerNorm backward d_x (zero-barrier warp kernel for cols <= 256, blockDim = (32, 4)).
template <unsigned Quads>
__global__ void layernorm_bwd_dx_warp_kernel(uint64_t rows, uint64_t quads,
                                             const float * __restrict__ dy,
                                             const float * __restrict__ norm,
                                             const float * __restrict__ dev,
                                             const float * __restrict__ gamma,
                                             float * __restrict__ dx,
                                             const float * __restrict__ scale1_ptr = nullptr,
                                             const float * __restrict__ scale2_ptr = nullptr) {
#ifndef __CUDACC__
    __shared__ float host_scratch[block_size];
#else
    float *host_scratch = nullptr;
#endif
    layernorm_bwd_dx_impl<Quads, true>(
        rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr, host_scratch);
}

// Fused LayerNorm backward d_x (block kernel for 256 < cols <= 2048).
template <unsigned Quads>
__global__ void layernorm_bwd_dx_block_kernel(uint64_t rows, uint64_t quads,
                                              const float * __restrict__ dy,
                                              const float * __restrict__ norm,
                                              const float * __restrict__ dev,
                                              const float * __restrict__ gamma,
                                              float * __restrict__ dx,
                                              const float * __restrict__ scale1_ptr = nullptr,
                                              const float * __restrict__ scale2_ptr = nullptr) {
    __shared__ float scratch[scratch_size];
    layernorm_bwd_dx_impl<Quads, false>(
        rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr, scratch);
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

// --- Fused RMSNorm forward (+ optional residual add) and backward kernels ---

// Single-pass RMSNorm implementation shared by warp (cols <= 256) and block (<= 2048) kernels.
template <unsigned Quads, bool IsWarp, bool HasRes = false>
__device__ HEME_FORCEINLINE void rmsnorm_full_vec4_impl(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ res,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ scale,
    float * __restrict__ res_out,
    float * __restrict__ sq_out, float * __restrict__ mean_sq_out,
    float * __restrict__ stab_out, float * __restrict__ inv_rms_out,
    float * __restrict__ norm_out, float * __restrict__ out,
    float *fscratch) {
    if constexpr (!HasRes) {
        (void)res;
        (void)res_out;
    }
    const uint64_t cols = quads << 2;
    const float inv_cols = 1.0f / float(cols);
    const float eps = *eps_ptr;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ pr = HasRes ? reinterpret_cast<const float4 *>(res) : nullptr;
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(scale);
    float4 * __restrict__ or_out = (HasRes && res_out) ? reinterpret_cast<float4 *>(res_out) : nullptr;
    float4 * __restrict__ osq = sq_out ? reinterpret_cast<float4 *>(sq_out) : nullptr;
    float4 * __restrict__ on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);

    const uint64_t row_init = IsWarp ? uint64_t(blockIdx.x) * blockDim.y : uint64_t(blockIdx.x);
    const uint64_t row_step = IsWarp ? uint64_t(gridDim.x) * blockDim.y : uint64_t(gridDim.x);
    const uint64_t lane_stride = IsWarp ? uint64_t(warp_size) : uint64_t(blockDim.x);

    for (uint64_t base_row = row_init; base_row < rows; base_row += row_step) {
        const uint64_t row = IsWarp ? (base_row + threadIdx.y) : base_row;
        const bool active = IsWarp ? (row < rows) : true;
        const uint64_t rbase = row * quads;
        float4 vals[Quads]{};
        float vsum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
            if (active && q < quads) {
                float4 v = ldg4(&px[rbase + q]);
                if constexpr (HasRes) {
                    const float4 rv = ldg4(&pr[rbase + q]);
                    v = {v.x + rv.x, v.y + rv.y, v.z + rv.z, v.w + rv.w};
                    if (or_out) or_out[rbase + q] = v;
                }
                vals[k] = v;
                const float4 s2v = {v.x * v.x, v.y * v.y, v.z * v.z, v.w * v.w};
                if (osq) osq[rbase + q] = s2v;
                vsum += (s2v.x + s2v.y) + (s2v.z + s2v.w);
            }
        }
        float total_vsum;
        if constexpr (IsWarp) {
            total_vsum = combine_subwarp<float, false, warp_size>(vsum, fscratch);
        } else {
            total_vsum = combine_block<float, false>(vsum, fscratch);
        }
        const float mean_sq = total_vsum * inv_cols;
        const float stab = mean_sq + eps;
        const float inv_rms = 1.0f / sqrtf(stab);

        if (active && threadIdx.x == 0) {
            if (mean_sq_out) mean_sq_out[row] = mean_sq;
            if (stab_out) stab_out[row] = stab;
            if (inv_rms_out) inv_rms_out[row] = inv_rms;
        }
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
            if (active && q < quads) {
                const float4 n4 = {vals[k].x * inv_rms, vals[k].y * inv_rms,
                                   vals[k].z * inv_rms, vals[k].w * inv_rms};
                if (on) on[rbase + q] = n4;
                const float4 g4 = ldg4(&pg[q]);
                dst[rbase + q] = {n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
            }
        }
    }
}

// Single-pass zero-barrier warp RMSNorm for cols <= 256 (Quads = 1 or 2, blockDim = (32, 4)).
template <unsigned Quads>
__global__ void rmsnorm_full_vec4_warp_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ eps_ptr,
    const float * __restrict__ scale,
    float * __restrict__ sq_out, float * __restrict__ mean_sq_out,
    float * __restrict__ stab_out, float * __restrict__ inv_rms_out,
    float * __restrict__ norm_out, float * __restrict__ out) {
#ifndef __CUDACC__
    __shared__ float host_fscratch[block_size];
#else
    float *host_fscratch = nullptr;
#endif
    rmsnorm_full_vec4_impl<Quads, true, false>(
        rows, quads, x, nullptr, eps_ptr, scale, nullptr, sq_out, mean_sq_out,
        stab_out, inv_rms_out, norm_out, out, host_fscratch);
}

// Single-pass block RMSNorm for 256 < cols <= 2048 (Quads = 1 or 2, blockDim = 128 or 256).
template <unsigned Quads>
__global__ void rmsnorm_full_vec4_block_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ eps_ptr,
    const float * __restrict__ scale,
    float * __restrict__ sq_out, float * __restrict__ mean_sq_out,
    float * __restrict__ stab_out, float * __restrict__ inv_rms_out,
    float * __restrict__ norm_out, float * __restrict__ out) {
    __shared__ float fscratch[scratch_size];
    rmsnorm_full_vec4_impl<Quads, false, false>(
        rows, quads, x, nullptr, eps_ptr, scale, nullptr, sq_out, mean_sq_out,
        stab_out, inv_rms_out, norm_out, out, fscratch);
}

// Fused Residual Add + RMSNorm (warp & block kernels).
template <unsigned Quads>
__global__ void res_rmsnorm_full_vec4_warp_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ res,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ scale,
    float * __restrict__ res_out,
    float * __restrict__ sq_out, float * __restrict__ mean_sq_out,
    float * __restrict__ stab_out, float * __restrict__ inv_rms_out,
    float * __restrict__ norm_out, float * __restrict__ out) {
#ifndef __CUDACC__
    __shared__ float host_fscratch[block_size];
#else
    float *host_fscratch = nullptr;
#endif
    rmsnorm_full_vec4_impl<Quads, true, true>(
        rows, quads, x, res, eps_ptr, scale, res_out, sq_out, mean_sq_out,
        stab_out, inv_rms_out, norm_out, out, host_fscratch);
}

template <unsigned Quads>
__global__ void res_rmsnorm_full_vec4_block_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ res,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ scale,
    float * __restrict__ res_out,
    float * __restrict__ sq_out, float * __restrict__ mean_sq_out,
    float * __restrict__ stab_out, float * __restrict__ inv_rms_out,
    float * __restrict__ norm_out, float * __restrict__ out) {
    __shared__ float fscratch[scratch_size];
    rmsnorm_full_vec4_impl<Quads, false, true>(
        rows, quads, x, res, eps_ptr, scale, res_out, sq_out, mean_sq_out,
        stab_out, inv_rms_out, norm_out, out, fscratch);
}

// Native FP16 / BF16 RMSNorm (+ optional residual add) with FP32 accumulation (64-bit vectorized).
template <bool IsBf16>
__global__ void rmsnorm_half_kernel(
    uint64_t rows, uint64_t quads,
    const uint16_t * __restrict__ x, const uint16_t * __restrict__ res,
    const void * __restrict__ eps_raw, uint32_t eps_dtype,
    const uint16_t * __restrict__ scale,
    uint16_t * __restrict__ res_out, uint16_t * __restrict__ out) {
    __shared__ float scratch[scratch_size];
    const uint64_t cols = quads << 2;
    const float inv_cols = 1.0f / float(cols);
    const float eps = load_scalar_as_f32(eps_raw, eps_dtype, 0);
    const uint64_t *px = reinterpret_cast<const uint64_t *>(x);
    const uint64_t *pr = res ? reinterpret_cast<const uint64_t *>(res) : nullptr;
    const uint64_t *pg = reinterpret_cast<const uint64_t *>(scale);
    uint64_t *or_out = res_out ? reinterpret_cast<uint64_t *>(res_out) : nullptr;
    uint64_t *dst = reinterpret_cast<uint64_t *>(out);

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float vsum = 0.0f;
        for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
            float4 v = unpack4_f16_bf16<IsBf16>(ldg_u64(&px[rbase + q]));
            if (pr) {
                const float4 rv = unpack4_f16_bf16<IsBf16>(ldg_u64(&pr[rbase + q]));
                v = {v.x + rv.x, v.y + rv.y, v.z + rv.z, v.w + rv.w};
                if (or_out) or_out[rbase + q] = pack4_f16_bf16<IsBf16>(v);
            }
            vsum += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
        const float mean_sq = combine_block<float, false>(vsum, scratch) * inv_cols;
        const float inv_rms = 1.0f / sqrtf(mean_sq + eps);
        const uint64_t *src2 = or_out ? or_out : px;
        const bool need_add2 = (pr != nullptr) && (or_out == nullptr);
        for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
            float4 v = unpack4_f16_bf16<IsBf16>(ldg_u64(&src2[rbase + q]));
            if (need_add2) {
                const float4 rv = unpack4_f16_bf16<IsBf16>(ldg_u64(&pr[rbase + q]));
                v = {v.x + rv.x, v.y + rv.y, v.z + rv.z, v.w + rv.w};
            }
            const float4 g4 = unpack4_f16_bf16<IsBf16>(ldg_u64(&pg[q]));
            dst[rbase + q] = pack4_f16_bf16<IsBf16>({
                v.x * inv_rms * g4.x, v.y * inv_rms * g4.y,
                v.z * inv_rms * g4.z, v.w * inv_rms * g4.w});
        }
    }
}

// Fused RMSNorm backward d_x implementation shared by warp and block kernels.
template <unsigned Quads, bool IsWarp>
__device__ HEME_FORCEINLINE void rmsnorm_bwd_dx_impl(uint64_t rows, uint64_t quads,
                                                     const float * __restrict__ dy,
                                                     const float * __restrict__ norm,
                                                     const float * __restrict__ inv_rms,
                                                     const float * __restrict__ scale,
                                                     float * __restrict__ dx,
                                                     const float * __restrict__ coeff1_ptr,
                                                     const float * __restrict__ coeff2_ptr,
                                                     float *scratch) {
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(scale);
    float4 * __restrict__ pdx = reinterpret_cast<float4 *>(dx);
    const float scale_m2 = (coeff1_ptr && coeff2_ptr)
        ? (2.0f * (*coeff1_ptr) * (*coeff2_ptr))
        : (-1.0f / float(quads << 2));

    const uint64_t row_init = IsWarp ? uint64_t(blockIdx.x) * blockDim.y : uint64_t(blockIdx.x);
    const uint64_t row_step = IsWarp ? uint64_t(gridDim.x) * blockDim.y : uint64_t(gridDim.x);
    const uint64_t lane_stride = IsWarp ? uint64_t(warp_size) : uint64_t(blockDim.x);

    for (uint64_t base_r = row_init; base_r < rows; base_r += row_step) {
        const uint64_t row = IsWarp ? (base_r + threadIdx.y) : base_r;
        const bool active = IsWarp ? (row < rows) : true;
        const uint64_t rbase = row * quads;
        float4 dn[Quads]{};
        float4 nv[Quads]{};
        float s2 = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
            if (active && q < quads) {
                const float4 g = ldg4(&pg[q]);
                const float4 d = ldg4(&pdy[rbase + q]);
                const float4 n = ldg4(&pn[rbase + q]);
                const float4 dg = {d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w};
                dn[k] = dg;
                nv[k] = n;
                s2 += (dg.x * n.x + dg.y * n.y) + (dg.z * n.z + dg.w * n.w);
            }
        }
        float sum2;
        if constexpr (IsWarp) {
            sum2 = combine_subwarp<float, false, warp_size>(s2, scratch);
        } else {
            sum2 = combine_block<float, false>(s2, scratch);
        }
        const float m2 = sum2 * scale_m2;
        const float r = active ? inv_rms[row] : 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
            if (active && q < quads) {
                pdx[rbase + q] = {
                    (dn[k].x + nv[k].x * m2) * r,
                    (dn[k].y + nv[k].y * m2) * r,
                    (dn[k].z + nv[k].z * m2) * r,
                    (dn[k].w + nv[k].w * m2) * r
                };
            }
        }
    }
}

// Fused RMSNorm backward d_x (warp kernel for cols <= 256, blockDim = (32, 4)).
template <unsigned Quads>
__global__ void rmsnorm_bwd_dx_warp_kernel(uint64_t rows, uint64_t quads,
                                           const float * __restrict__ dy,
                                           const float * __restrict__ norm,
                                           const float * __restrict__ inv_rms,
                                           const float * __restrict__ scale,
                                           float * __restrict__ dx,
                                           const float * __restrict__ coeff1_ptr = nullptr,
                                           const float * __restrict__ coeff2_ptr = nullptr) {
#ifndef __CUDACC__
    __shared__ float host_scratch[block_size];
#else
    float *host_scratch = nullptr;
#endif
    rmsnorm_bwd_dx_impl<Quads, true>(
        rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr, host_scratch);
}

// Fused RMSNorm backward d_x (block kernel for 256 < cols <= 2048).
template <unsigned Quads>
__global__ void rmsnorm_bwd_dx_block_kernel(uint64_t rows, uint64_t quads,
                                            const float * __restrict__ dy,
                                            const float * __restrict__ norm,
                                            const float * __restrict__ inv_rms,
                                            const float * __restrict__ scale,
                                            float * __restrict__ dx,
                                            const float * __restrict__ coeff1_ptr = nullptr,
                                            const float * __restrict__ coeff2_ptr = nullptr) {
    __shared__ float scratch[scratch_size];
    rmsnorm_bwd_dx_impl<Quads, false>(
        rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr, scratch);
}

} // namespace heme
