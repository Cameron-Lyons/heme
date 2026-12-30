// Implicit GEMM NHWC Conv2d and NDHWC Conv3d CUDA kernels (avoids materializing im2col buffers).
#pragma once

#include "common.cuh"

namespace heme {

// Shared-memory tiled implicit GEMM for NHWC 2D convolution (`groups == 1`) with optional bias.
// Computes `out[B, out_h, out_w, C_out] = unfold(x) @ weight[kh*kw*C_in, C_out] + bias[C_out]`
// without allocating or writing the unfolded patch matrix.
// Block shape: (16, 16) = 256 threads, tile = 32 output pixels x 32 output channels, K_tile = 16.
// Precomputes (b, oh, ow) once per M-tile and decodes (ky, kx, ic) once per thread per K-tile.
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
    __shared__ uint32_t sMb[Tm];
    __shared__ uint32_t sMoh[Tm];
    __shared__ uint32_t sMow[Tm];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    const uint64_t hw_out = out_h * out_w;
    const uint64_t kw_c = kw * C_in;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        if (tid < Tm) {
            const uint64_t m_idx = m_base + tid;
            if (m_idx < M) {
                const uint64_t b = m_idx / hw_out;
                const uint64_t rem_m = m_idx - b * hw_out;
                const uint64_t oh = rem_m / out_w;
                const uint64_t ow = rem_m - oh * out_w;
                sMb[tid] = static_cast<uint32_t>(b);
                sMoh[tid] = static_cast<uint32_t>(oh);
                sMow[tid] = static_cast<uint32_t>(ow);
            }
        }
        __syncthreads();

        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < C_out;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            const uint32_t kc = tid & 15u;
            const uint32_t mr0_ld = tid >> 4;

            for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                const uint64_t k_idx = k_base + kc;
                uint64_t ky_d = 0, kx_d = 0, ic = 0;
                const bool k_ok = k_idx < K;
                if (k_ok) {
                    const uint64_t ky = k_idx / kw_c;
                    const uint64_t rem_k = k_idx - ky * kw_c;
                    const uint64_t kx = rem_k / C_in;
                    ic = rem_k - kx * C_in;
                    ky_d = ky * dil_h;
                    kx_d = kx * dil_w;
                }
                // Cooperative load of sA[32][16]: same kc reused across 2 mr rows!
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t p = 0; p < 2; ++p) {
                    const uint32_t mr = mr0_ld + p * 16u;
                    const uint64_t m_idx = m_base + mr;
                    float val = 0.0f;
                    if (k_ok && m_idx < M) {
                        const uint64_t iy = uint64_t(sMoh[mr]) * stride_h + ky_d;
                        const uint64_t ix = uint64_t(sMow[mr]) * stride_w + kx_d;
                        if (iy >= pad_h && ix >= pad_w) {
                            const uint64_t sy = iy - pad_h;
                            const uint64_t sx = ix - pad_w;
                            if (sy < H && sx < W) {
                                val = x[((uint64_t(sMb[mr]) * H + sy) * W + sx) * C_in + ic];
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
                    const uint64_t k_w = k_base + kr;
                    const uint64_t n_idx = n_base + nc;
                    sB[kr][nc] = (k_w < K && n_idx < C_out) ? weight[k_w * C_out + n_idx] : 0.0f;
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
        __syncthreads();
    }
}

// High-throughput 64x64x16 4x4 register-tiled implicit GEMM NHWC Conv2d (`groups == 1`):
// Block = (16, 16) = 256 threads, 4x4 micro-tile/thread, float4 weight & output loads/stores,
// precomputed M-tile coordinates and 1x K-coord decode per thread reused across 4 rows.
__global__ void implicit_gemm_conv2d_64x64_kernel(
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
    static constexpr uint32_t Tm = 64;
    static constexpr uint32_t Tn = 64;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ uint32_t sMb[Tm];
    __shared__ uint32_t sMoh[Tm];
    __shared__ uint32_t sMow[Tm];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    const uint64_t hw_out = out_h * out_w;
    const uint64_t kw_c = kw * C_in;
    const bool w_vec4 = ((C_out & 3ULL) == 0ULL) && aligned16(weight);
    const bool o_vec4 = ((C_out & 3ULL) == 0ULL) && aligned16(out);

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        if (tid < Tm) {
            const uint64_t m_idx = m_base + tid;
            if (m_idx < M) {
                const uint64_t b = m_idx / hw_out;
                const uint64_t rem_m = m_idx - b * hw_out;
                const uint64_t oh = rem_m / out_w;
                const uint64_t ow = rem_m - oh * out_w;
                sMb[tid] = static_cast<uint32_t>(b);
                sMoh[tid] = static_cast<uint32_t>(oh);
                sMow[tid] = static_cast<uint32_t>(ow);
            }
        }
        __syncthreads();

        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < C_out;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0.0f;
            }

            const uint32_t kc = tid & 15u;
            const uint32_t mr0_ld = tid >> 4;
            const uint32_t kr_b = tid >> 4;
            const uint32_t nc4_b = (tid & 15u) << 2;

            for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                const uint64_t k_idx = k_base + kc;
                uint64_t ky_d = 0, kx_d = 0, ic = 0;
                const bool k_ok = k_idx < K;
                if (k_ok) {
                    const uint64_t ky = k_idx / kw_c;
                    const uint64_t rem_k = k_idx - ky * kw_c;
                    const uint64_t kx = rem_k / C_in;
                    ic = rem_k - kx * C_in;
                    ky_d = ky * dil_h;
                    kx_d = kx * dil_w;
                }
                // Load sA[16][64] transposed: 4 rows per thread sharing same (ky, kx, ic).
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t p = 0; p < 4; ++p) {
                    const uint32_t mr = mr0_ld + p * 16u;
                    const uint64_t m_idx = m_base + mr;
                    float val = 0.0f;
                    if (k_ok && m_idx < M) {
                        const uint64_t iy = uint64_t(sMoh[mr]) * stride_h + ky_d;
                        const uint64_t ix = uint64_t(sMow[mr]) * stride_w + kx_d;
                        if (iy >= pad_h && ix >= pad_w) {
                            const uint64_t sy = iy - pad_h;
                            const uint64_t sx = ix - pad_w;
                            if (sy < H && sx < W) {
                                val = x[((uint64_t(sMb[mr]) * H + sy) * W + sx) * C_in + ic];
                            }
                        }
                    }
                    sA[kc][mr] = val;
                }

                // Load sB[16][64]: 1 float4 per thread when aligned.
                const uint64_t k_w = k_base + kr_b;
                const uint64_t gn_b = n_base + nc4_b;
                if (w_vec4 && gn_b + 4ULL <= C_out) {
                    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (k_w < K) {
                        v = ldg4(reinterpret_cast<const float4 *>(weight + k_w * C_out + gn_b));
                    }
                    sB[kr_b][nc4_b + 0u] = v.x;
                    sB[kr_b][nc4_b + 1u] = v.y;
                    sB[kr_b][nc4_b + 2u] = v.z;
                    sB[kr_b][nc4_b + 3u] = v.w;
                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4; ++c) {
                        sB[kr_b][nc4_b + c] = (k_w < K && gn_b + c < C_out)
                                                  ? weight[k_w * C_out + gn_b + c]
                                                  : 0.0f;
                    }
                }
                __syncthreads();

                const uint32_t mr0 = ty << 2;
                const uint32_t nc0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t kk = 0; kk < Tk; ++kk) {
                    const float a0 = sA[kk][mr0 + 0u];
                    const float a1 = sA[kk][mr0 + 1u];
                    const float a2 = sA[kk][mr0 + 2u];
                    const float a3 = sA[kk][mr0 + 3u];
                    const float b0 = sB[kk][nc0 + 0u];
                    const float b1 = sB[kk][nc0 + 1u];
                    const float b2 = sB[kk][nc0 + 2u];
                    const float b3 = sB[kk][nc0 + 3u];
                    acc[0][0] = fmaf(a0, b0, acc[0][0]);
                    acc[0][1] = fmaf(a0, b1, acc[0][1]);
                    acc[0][2] = fmaf(a0, b2, acc[0][2]);
                    acc[0][3] = fmaf(a0, b3, acc[0][3]);
                    acc[1][0] = fmaf(a1, b0, acc[1][0]);
                    acc[1][1] = fmaf(a1, b1, acc[1][1]);
                    acc[1][2] = fmaf(a1, b2, acc[1][2]);
                    acc[1][3] = fmaf(a1, b3, acc[1][3]);
                    acc[2][0] = fmaf(a2, b0, acc[2][0]);
                    acc[2][1] = fmaf(a2, b1, acc[2][1]);
                    acc[2][2] = fmaf(a2, b2, acc[2][2]);
                    acc[2][3] = fmaf(a2, b3, acc[2][3]);
                    acc[3][0] = fmaf(a3, b0, acc[3][0]);
                    acc[3][1] = fmaf(a3, b1, acc[3][1]);
                    acc[3][2] = fmaf(a3, b2, acc[3][2]);
                    acc[3][3] = fmaf(a3, b3, acc[3][3]);
                }
                __syncthreads();
            }

            const uint64_t gn0 = n_base + (tx << 2);
            float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (bias) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 4; ++c) {
                    if (gn0 + c < C_out) bv[c] = bias[gn0 + c];
                }
            }
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4; ++r) {
                const uint64_t gm = m_base + (ty << 2) + r;
                if (gm >= M) continue;
                if (o_vec4 && gn0 + 4ULL <= C_out) {
                    *reinterpret_cast<float4 *>(out + gm * C_out + gn0) = {
                        acc[r][0] + bv[0], acc[r][1] + bv[1],
                        acc[r][2] + bv[2], acc[r][3] + bv[3]};
                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4; ++c) {
                        if (gn0 + c < C_out) out[gm * C_out + gn0 + c] = acc[r][c] + bv[c];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// High-throughput 128x64x16 8x4 register-tiled implicit GEMM NHWC Conv2d (`groups == 1`):
// Block = (16, 16) = 256 threads, 8x4 micro-tile/thread (2.67 FMA/LDS, 12.4 KB SMEM -> 4 blocks/SM),
// 1x K-coord decode reused across 8 rows, float4 weight & output loads/stores, 0 N-waste on C_out=64!
__global__ void implicit_gemm_conv2d_128x64_kernel(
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
    static constexpr uint32_t Tm = 128;
    static constexpr uint32_t Tn = 64;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ uint32_t sMb[Tm];
    __shared__ uint32_t sMoh[Tm];
    __shared__ uint32_t sMow[Tm];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    const uint64_t hw_out = out_h * out_w;
    const uint64_t kw_c = kw * C_in;
    const bool w_vec4 = ((C_out & 3ULL) == 0ULL) && aligned16(weight);
    const bool o_vec4 = ((C_out & 3ULL) == 0ULL) && aligned16(out);

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        if (tid < Tm) {
            const uint64_t m_idx = m_base + tid;
            if (m_idx < M) {
                const uint64_t b = m_idx / hw_out;
                const uint64_t rem_m = m_idx - b * hw_out;
                const uint64_t oh = rem_m / out_w;
                const uint64_t ow = rem_m - oh * out_w;
                sMb[tid] = static_cast<uint32_t>(b);
                sMoh[tid] = static_cast<uint32_t>(oh);
                sMow[tid] = static_cast<uint32_t>(ow);
            }
        }
        __syncthreads();

        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < C_out;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc[8][4];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0u; r < 8u; ++r) {
                acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f;
            }

            const uint32_t kc = tid & 15u;
            const uint32_t mr0_ld = tid >> 4;
            const uint32_t kr_b = tid >> 4;
            const uint32_t nc4_b = (tid & 15u) << 2;

            for (uint64_t k_base = 0ULL; k_base < K; k_base += Tk) {
                const uint64_t k_idx = k_base + kc;
                uint64_t ky_d = 0, kx_d = 0, ic = 0;
                const bool k_ok = k_idx < K;
                if (k_ok) {
                    const uint64_t ky = k_idx / kw_c;
                    const uint64_t rem_k = k_idx - ky * kw_c;
                    const uint64_t kx = rem_k / C_in;
                    ic = rem_k - kx * C_in;
                    ky_d = ky * dil_h;
                    kx_d = kx * dil_w;
                }
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t mr = mr0_ld + p * 16u;
                    const uint64_t m_idx = m_base + mr;
                    float val = 0.0f;
                    if (k_ok && m_idx < M) {
                        const uint64_t iy = uint64_t(sMoh[mr]) * stride_h + ky_d;
                        const uint64_t ix = uint64_t(sMow[mr]) * stride_w + kx_d;
                        if (iy >= pad_h && ix >= pad_w) {
                            const uint64_t sy = iy - pad_h;
                            const uint64_t sx = ix - pad_w;
                            if (sy < H && sx < W) {
                                val = x[((uint64_t(sMb[mr]) * H + sy) * W + sx) * C_in + ic];
                            }
                        }
                    }
                    sA[kc][mr] = val;
                }

                const uint64_t k_w = k_base + kr_b;
                const uint64_t gn_b = n_base + nc4_b;
                if (w_vec4 && gn_b + 4ULL <= C_out) {
                    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (k_w < K) {
                        v = ldg4(reinterpret_cast<const float4 *>(weight + k_w * C_out + gn_b));
                    }
                    sB[kr_b][nc4_b + 0u] = v.x;
                    sB[kr_b][nc4_b + 1u] = v.y;
                    sB[kr_b][nc4_b + 2u] = v.z;
                    sB[kr_b][nc4_b + 3u] = v.w;
                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        sB[kr_b][nc4_b + c] = (k_w < K && gn_b + c < C_out)
                                                  ? weight[k_w * C_out + gn_b + c]
                                                  : 0.0f;
                    }
                }
                __syncthreads();

                const uint32_t mr0 = ty << 3;
                const uint32_t nc0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t kk = 0u; kk < Tk; ++kk) {
                    const float b0 = sB[kk][nc0 + 0u];
                    const float b1 = sB[kk][nc0 + 1u];
                    const float b2 = sB[kk][nc0 + 2u];
                    const float b3 = sB[kk][nc0 + 3u];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const float ar = sA[kk][mr0 + r];
                        acc[r][0] = fmaf(ar, b0, acc[r][0]);
                        acc[r][1] = fmaf(ar, b1, acc[r][1]);
                        acc[r][2] = fmaf(ar, b2, acc[r][2]);
                        acc[r][3] = fmaf(ar, b3, acc[r][3]);
                    }
                }
                __syncthreads();
            }

            const uint64_t gn0 = n_base + (tx << 2);
            float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (bias) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (gn0 + c < C_out) bv[c] = bias[gn0 + c];
                }
            }
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint64_t gm = m_base + (ty << 3) + r;
                if (gm >= M) continue;
                if (o_vec4 && gn0 + 4ULL <= C_out) {
                    *reinterpret_cast<float4 *>(out + gm * C_out + gn0) = {
                        acc[r][0] + bv[0], acc[r][1] + bv[1],
                        acc[r][2] + bv[2], acc[r][3] + bv[3]};
                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        if (gn0 + c < C_out) out[gm * C_out + gn0 + c] = acc[r][c] + bv[c];
                    }
                }
            }
        }
        __syncthreads();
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

// Specialized homogeneous F32/F16/BF16 64x64x16 4x4 register-tiled Conv3d kernel
// (zero inner dtype switches, precomputed voxel coords, 1x K-coord decode per thread, float4 weight/out).
template <uint32_t Dtype>
__global__ void conv3d_64x64_kernel(
    Conv3dParams p,
    const void * __restrict__ x_raw,
    const void * __restrict__ w_raw,
    const void * __restrict__ b_raw,
    void * __restrict__ out_raw) {
    static constexpr uint32_t Tm = 64;
    static constexpr uint32_t Tn = 64;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ uint32_t sMbn[Tm];
    __shared__ uint32_t sMod[Tm];
    __shared__ uint32_t sMoh[Tm];
    __shared__ uint32_t sMow[Tm];

    auto ld_el = [](const void *ptr, uint64_t idx) -> float {
        if constexpr (Dtype == HE_DTYPE_F32) return static_cast<const float *>(ptr)[idx];
        else if constexpr (Dtype == HE_DTYPE_F16) return f16_to_f32(static_cast<const uint16_t *>(ptr)[idx]);
        else return bf16_to_f32(static_cast<const uint16_t *>(ptr)[idx]);
    };
    auto st_el = [](void *ptr, uint64_t idx, float v) {
        if constexpr (Dtype == HE_DTYPE_F32) static_cast<float *>(ptr)[idx] = v;
        else if constexpr (Dtype == HE_DTYPE_F16) static_cast<uint16_t *>(ptr)[idx] = f32_to_f16_rne(v);
        else static_cast<uint16_t *>(ptr)[idx] = f32_to_bf16_rne(v);
    };

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint32_t c_in_g = p.C_in / p.groups;
    const uint32_t c_out_g = p.C_out / p.groups;
    const uint32_t hw_out = p.out_H * p.out_W;
    const uint32_t dhw_out = p.out_D * hw_out;
    const uint32_t M = p.N * dhw_out;
    const uint32_t kw_c = p.kW * c_in_g;
    const uint32_t khw_c = p.kH * kw_c;
    const uint32_t K = p.kD * khw_c;
    const bool f32_w4 = (Dtype == HE_DTYPE_F32) && ((p.C_out & 3u) == 0u) &&
                        ((c_out_g & 3u) == 0u) && aligned16(w_raw);
    const bool f32_o4 = (Dtype == HE_DTYPE_F32) && ((p.C_out & 3u) == 0u) &&
                        ((c_out_g & 3u) == 0u) && aligned16(out_raw);

    for (uint32_t g = blockIdx.z; g < p.groups; g += gridDim.z) {
        const uint32_t ic_base = g * c_in_g;
        const uint32_t oc_base = g * c_out_g;

        for (uint32_t m_base = blockIdx.y * Tm; m_base < M; m_base += gridDim.y * Tm) {
            if (tid < Tm) {
                const uint32_t m_idx = m_base + tid;
                if (m_idx < M) {
                    const uint32_t bn = m_idx / dhw_out;
                    const uint32_t rem_d = m_idx - bn * dhw_out;
                    const uint32_t od = rem_d / hw_out;
                    const uint32_t rem_h = rem_d - od * hw_out;
                    const uint32_t oh = rem_h / p.out_W;
                    const uint32_t ow = rem_h - oh * p.out_W;
                    sMbn[tid] = bn;
                    sMod[tid] = od;
                    sMoh[tid] = oh;
                    sMow[tid] = ow;
                }
            }
            __syncthreads();

            for (uint32_t n_base = blockIdx.x * Tn; n_base < c_out_g; n_base += gridDim.x * Tn) {
                float acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < 4; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0.0f;
                }

                const uint32_t kc = tid & 15u;
                const uint32_t mr0_ld = tid >> 4;
                const uint32_t kr_b = tid >> 4;
                const uint32_t nc4_b = (tid & 15u) << 2;

                for (uint32_t k_base = 0; k_base < K; k_base += Tk) {
                    const uint32_t k_a = k_base + kc;
                    const bool k_ok = k_a < K;
                    uint32_t kd_d = 0, kh_d = 0, kw_d = 0, ic = 0;
                    if (k_ok) {
                        const uint32_t kd = k_a / khw_c;
                        const uint32_t rem_k = k_a - kd * khw_c;
                        const uint32_t kh = rem_k / kw_c;
                        const uint32_t rem_w = rem_k - kh * kw_c;
                        const uint32_t kw = rem_w / c_in_g;
                        ic = rem_w - kw * c_in_g;
                        kd_d = kd * p.dd;
                        kh_d = kh * p.dh;
                        kw_d = kw * p.dw;
                    }
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t q = 0; q < 4; ++q) {
                        const uint32_t mr = mr0_ld + q * 16u;
                        const uint32_t m_idx = m_base + mr;
                        float val = 0.0f;
                        if (k_ok && m_idx < M) {
                            const uint32_t id = sMod[mr] * p.sd + kd_d;
                            const uint32_t ih = sMoh[mr] * p.sh + kh_d;
                            const uint32_t iw = sMow[mr] * p.sw + kw_d;
                            if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                                const uint32_t sd_i = id - p.pd;
                                const uint32_t sh_i = ih - p.ph;
                                const uint32_t sw_i = iw - p.pw;
                                if (sd_i < p.D && sh_i < p.H && sw_i < p.W) {
                                    const uint64_t x_off =
                                        (((uint64_t(sMbn[mr]) * p.D + sd_i) * p.H + sh_i) * p.W + sw_i) *
                                            p.C_in +
                                        ic_base + ic;
                                    val = ld_el(x_raw, x_off);
                                }
                            }
                        }
                        sA[kc][mr] = val;
                    }

                    const uint32_t k_b = k_base + kr_b;
                    const uint32_t oc_loc = n_base + nc4_b;
                    if constexpr (Dtype == HE_DTYPE_F32) {
                        if (f32_w4 && oc_loc + 4u <= c_out_g) {
                            float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                            if (k_b < K) {
                                v = ldg4(reinterpret_cast<const float4 *>(
                                    static_cast<const float *>(w_raw) +
                                    uint64_t(k_b) * p.C_out + oc_base + oc_loc));
                            }
                            sB[kr_b][nc4_b + 0u] = v.x;
                            sB[kr_b][nc4_b + 1u] = v.y;
                            sB[kr_b][nc4_b + 2u] = v.z;
                            sB[kr_b][nc4_b + 3u] = v.w;
                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t c = 0; c < 4; ++c) {
                                sB[kr_b][nc4_b + c] =
                                    (k_b < K && oc_loc + c < c_out_g)
                                        ? ld_el(w_raw, uint64_t(k_b) * p.C_out + oc_base + oc_loc + c)
                                        : 0.0f;
                            }
                        }
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 4; ++c) {
                            sB[kr_b][nc4_b + c] =
                                (k_b < K && oc_loc + c < c_out_g)
                                    ? ld_el(w_raw, uint64_t(k_b) * p.C_out + oc_base + oc_loc + c)
                                    : 0.0f;
                        }
                    }
                    __syncthreads();

                    const uint32_t mr0 = ty << 2;
                    const uint32_t nc0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kk = 0; kk < Tk; ++kk) {
                        const float a0 = sA[kk][mr0 + 0u];
                        const float a1 = sA[kk][mr0 + 1u];
                        const float a2 = sA[kk][mr0 + 2u];
                        const float a3 = sA[kk][mr0 + 3u];
                        const float b0 = sB[kk][nc0 + 0u];
                        const float b1 = sB[kk][nc0 + 1u];
                        const float b2 = sB[kk][nc0 + 2u];
                        const float b3 = sB[kk][nc0 + 3u];
                        acc[0][0] = fmaf(a0, b0, acc[0][0]);
                        acc[0][1] = fmaf(a0, b1, acc[0][1]);
                        acc[0][2] = fmaf(a0, b2, acc[0][2]);
                        acc[0][3] = fmaf(a0, b3, acc[0][3]);
                        acc[1][0] = fmaf(a1, b0, acc[1][0]);
                        acc[1][1] = fmaf(a1, b1, acc[1][1]);
                        acc[1][2] = fmaf(a1, b2, acc[1][2]);
                        acc[1][3] = fmaf(a1, b3, acc[1][3]);
                        acc[2][0] = fmaf(a2, b0, acc[2][0]);
                        acc[2][1] = fmaf(a2, b1, acc[2][1]);
                        acc[2][2] = fmaf(a2, b2, acc[2][2]);
                        acc[2][3] = fmaf(a2, b3, acc[2][3]);
                        acc[3][0] = fmaf(a3, b0, acc[3][0]);
                        acc[3][1] = fmaf(a3, b1, acc[3][1]);
                        acc[3][2] = fmaf(a3, b2, acc[3][2]);
                        acc[3][3] = fmaf(a3, b3, acc[3][3]);
                    }
                    __syncthreads();
                }

                const uint32_t oc_loc0 = n_base + (tx << 2);
                float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (b_raw) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4; ++c) {
                        if (oc_loc0 + c < c_out_g) bv[c] = ld_el(b_raw, oc_base + oc_loc0 + c);
                    }
                }
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < 4; ++r) {
                    const uint32_t gm = m_base + (ty << 2) + r;
                    if (gm >= M) continue;
                    const uint64_t out_off = uint64_t(gm) * p.C_out + oc_base + oc_loc0;
                    if constexpr (Dtype == HE_DTYPE_F32) {
                        if (f32_o4 && oc_loc0 + 4u <= c_out_g) {
                            *reinterpret_cast<float4 *>(static_cast<float *>(out_raw) + out_off) = {
                                acc[r][0] + bv[0], acc[r][1] + bv[1],
                                acc[r][2] + bv[2], acc[r][3] + bv[3]};
                            continue;
                        }
                    }
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4; ++c) {
                        if (oc_loc0 + c < c_out_g) st_el(out_raw, out_off + c, acc[r][c] + bv[c]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

} // namespace heme
