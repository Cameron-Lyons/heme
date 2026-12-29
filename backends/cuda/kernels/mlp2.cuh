// Whole-graph fused 2-layer ReLU MLP + MSE + Adam/AdamW training CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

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

// Single-block (up to block_size threads) fused 2-layer MLP trainer caching X, H1, W2, DY in padded SMEM.
// Requires B*(In+1) + B*(Hid+1) + Hid*(Out+1) + B*(Out+1) <= mlp2_smem_floats.
__global__ void mlp2_train_small_kernel(Mlp2TrainParams p, int *invalid, HostValidation *val_out) {
    __shared__ float smem[mlp2_smem_floats];
    __shared__ DS sDS[scratch_size];
    __shared__ int sBad[scratch_size];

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
    const DS loss_sum = combine_block<DS, false>(loss_local, sDS);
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

    const int bad_sum = combine_block<int, false>(local_bad, sBad);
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
            device_fence();
            *done_cnt = 0;
            val_out->failed = invalid ? atomicAdd(invalid, 0) : 0;
#ifdef __CUDACC__
            val_out->loss = __ldcg(p.loss_out);
#else
            val_out->loss = *static_cast<const volatile float *>(p.loss_out);
#endif
        }
    }
}

} // namespace heme
