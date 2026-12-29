// Implicit GEMM NHWC Conv2d CUDA kernel (avoids materializing im2col Unfold buffers).
#pragma once

#include "common.cuh"

namespace heme {

// Shared-memory tiled implicit GEMM for NHWC 2D convolution (`groups == 1`) with optional bias.
// Computes `out[B, out_h, out_w, C_out] = unfold(x) @ weight[kh*kw*C_in, C_out] + bias[C_out]`
// without allocating or writing the unfolded patch matrix.
// Block shape: (16, 16) = 256 threads, tile = 32 output pixels x 32 output channels, K_tile = 16.
__global__ void implicit_gemm_conv2d_kernel(
    uint64_t B, uint64_t H, uint64_t W, uint64_t C_in,
    uint64_t out_h, uint64_t out_w, uint64_t C_out,
    uint64_t kh, uint64_t kw,
    uint64_t stride_h, uint64_t stride_w,
    uint64_t pad_h, uint64_t pad_w,
    uint64_t dil_h, uint64_t dil_w,
    const float * __restrict__ x,
    const float * __restrict__ weight,
    const float * __restrict__ bias,
    float * __restrict__ out) {
    static constexpr uint32_t Tm = 32;
    static constexpr uint32_t Tn = 32;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tm][Tk + 1];
    __shared__ float sB[Tk][Tn + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    const uint64_t hw_out = out_h * out_w;
    const uint64_t kw_c = kw * C_in;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < C_out;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

            for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                // Cooperative load of sA[32][16] (512 elems across 256 threads = 2 per thread).
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t p = 0; p < 2; ++p) {
                    const uint32_t idx = tid + p * 256u;
                    const uint32_t mr = idx >> 4;
                    const uint32_t kc = idx & 15u;
                    const uint64_t m_idx = m_base + mr;
                    const uint64_t k_idx = k_base + kc;
                    float val = 0.0f;
                    if (m_idx < M && k_idx < K) {
                        const uint64_t b = m_idx / hw_out;
                        const uint64_t rem_m = m_idx - b * hw_out;
                        const uint64_t oh = rem_m / out_w;
                        const uint64_t ow = rem_m - oh * out_w;

                        const uint64_t ky = k_idx / kw_c;
                        const uint64_t rem_k = k_idx - ky * kw_c;
                        const uint64_t kx = rem_k / C_in;
                        const uint64_t ic = rem_k - kx * C_in;

                        const uint64_t iy = oh * stride_h + ky * dil_h;
                        const uint64_t ix = ow * stride_w + kx * dil_w;
                        if (iy >= pad_h && ix >= pad_w) {
                            const uint64_t sy = iy - pad_h;
                            const uint64_t sx = ix - pad_w;
                            if (sy < H && sx < W) {
                                val = x[((b * H + sy) * W + sx) * C_in + ic];
                            }
                        }
                    }
                    sA[mr][kc] = val;
                }

                // Cooperative load of sB[16][32] (512 elems across 256 threads = 2 per thread).
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t p = 0; p < 2; ++p) {
                    const uint32_t idx = tid + p * 256u;
                    const uint32_t kr = idx >> 5;
                    const uint32_t nc = idx & 31u;
                    const uint64_t k_idx = k_base + kr;
                    const uint64_t n_idx = n_base + nc;
                    sB[kr][nc] = (k_idx < K && n_idx < C_out) ? weight[k_idx * C_out + n_idx] : 0.0f;
                }
                __syncthreads();

                const uint32_t mr0 = ty * 2u;
                const uint32_t nc0 = tx * 2u;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t kk = 0; kk < Tk; ++kk) {
                    const float a0 = sA[mr0][kk];
                    const float a1 = sA[mr0 + 1u][kk];
                    const float b0 = sB[kk][nc0];
                    const float b1 = sB[kk][nc0 + 1u];
                    acc00 = fmaf(a0, b0, acc00);
                    acc01 = fmaf(a0, b1, acc01);
                    acc10 = fmaf(a1, b0, acc10);
                    acc11 = fmaf(a1, b1, acc11);
                }
                __syncthreads();
            }

            const uint64_t m0 = m_base + ty * 2u;
            const uint64_t m1 = m0 + 1u;
            const uint64_t n0 = n_base + tx * 2u;
            const uint64_t n1 = n0 + 1u;
            const float b0 = (bias && n0 < C_out) ? bias[n0] : 0.0f;
            const float b1 = (bias && n1 < C_out) ? bias[n1] : 0.0f;
            if (m0 < M) {
                if (n0 < C_out) out[m0 * C_out + n0] = acc00 + b0;
                if (n1 < C_out) out[m0 * C_out + n1] = acc01 + b1;
            }
            if (m1 < M) {
                if (n0 < C_out) out[m1 * C_out + n0] = acc10 + b0;
                if (n1 < C_out) out[m1 * C_out + n1] = acc11 + b1;
            }
        }
    }
}

// Native NDHWC 3D convolution CUDA kernel (`HE_CONV3D`) via shared-memory tiled implicit GEMM.
// Supports arbitrary strides, padding, dilation, groups >= 1, optional bias, and F32/F16/BF16 storage.
// Block = (16, 16) = 256 threads; tile = Tm(16) voxels x Tn(32) out channels x Tk(16) -> 0 spills.
struct Conv3dParams {
    uint32_t N, D, H, W, C_in;
    uint32_t out_D, out_H, out_W, C_out;
    uint32_t kD, kH, kW;
    uint32_t sd, sh, sw;
    uint32_t pd, ph, pw;
    uint32_t dd, dh, dw;
    uint32_t groups;
    uint32_t x_dtype, w_dtype, b_dtype, out_dtype;
};

__global__ void conv3d_kernel(
    Conv3dParams p,
    const void * __restrict__ x,
    const void * __restrict__ weight,
    const void * __restrict__ bias,
    void * __restrict__ out) {
    static constexpr uint32_t Tm = 16;
    static constexpr uint32_t Tn = 32;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tm][Tk + 1];
    __shared__ float sB[Tk][Tn + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;

    const uint32_t c_in_g = p.C_in / p.groups;
    const uint32_t c_out_g = p.C_out / p.groups;
    const uint32_t hw_out = p.out_H * p.out_W;
    const uint32_t dhw_out = p.out_D * hw_out;
    const uint32_t M = p.N * dhw_out;
    const uint32_t kw_c = p.kW * c_in_g;
    const uint32_t khw_c = p.kH * kw_c;
    const uint32_t K = p.kD * khw_c;

    for (uint32_t g = blockIdx.z; g < p.groups; g += gridDim.z) {
        const uint32_t ic_base = g * c_in_g;
        const uint32_t oc_base = g * c_out_g;

        for (uint32_t m_base = blockIdx.y * Tm; m_base < M; m_base += gridDim.y * Tm) {
            const uint32_t m_idx = m_base + ty;
            uint32_t bn = 0, od = 0, oh = 0, ow = 0;
            if (m_idx < M) {
                bn = m_idx / dhw_out;
                const uint32_t rem_d = m_idx - bn * dhw_out;
                od = rem_d / hw_out;
                const uint32_t rem_h = rem_d - od * hw_out;
                oh = rem_h / p.out_W;
                ow = rem_h - oh * p.out_W;
            }

            for (uint32_t n_base = blockIdx.x * Tn; n_base < c_out_g; n_base += gridDim.x * Tn) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                const uint32_t oc0_local = n_base + tx;
                const uint32_t oc1_local = oc0_local + 16u;
                const uint32_t oc0 = oc_base + oc0_local;
                const uint32_t oc1 = oc_base + oc1_local;

                for (uint32_t k_base = 0; k_base < K; k_base += Tk) {
                    const uint32_t k_a = k_base + tx;
                    float aval = 0.0f;
                    if (m_idx < M && k_a < K) {
                        const uint32_t kd = k_a / khw_c;
                        const uint32_t rem_k = k_a - kd * khw_c;
                        const uint32_t kh = rem_k / kw_c;
                        const uint32_t rem_w = rem_k - kh * kw_c;
                        const uint32_t kw = rem_w / c_in_g;
                        const uint32_t ic = rem_w - kw * c_in_g;

                        const uint32_t id = od * p.sd + kd * p.dd;
                        const uint32_t ih = oh * p.sh + kh * p.dh;
                        const uint32_t iw = ow * p.sw + kw * p.dw;
                        if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                            const uint32_t sd_i = id - p.pd;
                            const uint32_t sh_i = ih - p.ph;
                            const uint32_t sw_i = iw - p.pw;
                            if (sd_i < p.D && sh_i < p.H && sw_i < p.W) {
                                const uint64_t x_off =
                                    (((uint64_t(bn) * p.D + sd_i) * p.H + sh_i) * p.W + sw_i) * p.C_in +
                                    ic_base + ic;
                                aval = load_scalar_as_f32(x, p.x_dtype, x_off);
                            }
                        }
                    }
                    sA[ty][tx] = aval;

                    const uint32_t k_b = k_base + ty;
                    float b0 = 0.0f, b1 = 0.0f;
                    if (k_b < K) {
                        if (oc0_local < c_out_g) {
                            b0 = load_scalar_as_f32(weight, p.w_dtype, uint64_t(k_b) * p.C_out + oc0);
                        }
                        if (oc1_local < c_out_g) {
                            b1 = load_scalar_as_f32(weight, p.w_dtype, uint64_t(k_b) * p.C_out + oc1);
                        }
                    }
                    sB[ty][tx] = b0;
                    sB[ty][tx + 16u] = b1;
                    __syncthreads();

#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kk = 0; kk < Tk; ++kk) {
                        const float av = sA[ty][kk];
                        acc0 = fmaf(av, sB[kk][tx], acc0);
                        acc1 = fmaf(av, sB[kk][tx + 16u], acc1);
                    }
                    __syncthreads();
                }

                if (m_idx < M) {
                    const uint64_t out_row = uint64_t(m_idx) * p.C_out;
                    if (oc0_local < c_out_g) {
                        const float bv = bias ? load_scalar_as_f32(bias, p.b_dtype, oc0) : 0.0f;
                        store_f32_as_scalar(out, p.out_dtype, out_row + oc0, acc0 + bv);
                    }
                    if (oc1_local < c_out_g) {
                        const float bv = bias ? load_scalar_as_f32(bias, p.b_dtype, oc1) : 0.0f;
                        store_f32_as_scalar(out, p.out_dtype, out_row + oc1, acc1 + bv);
                    }
                }
            }
        }
    }
}

} // namespace heme
