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

} // namespace heme
