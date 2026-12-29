// Multi-tensor Adam/AdamW, SGD, and host-validation packing CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

// --- Fused optimizer kernels ---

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
    uint16_t num_blocks;
    uint16_t flags;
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
        if (batch.count == 0) return;
    } else {
        c1 = *batch.c1_in;
        c2 = *batch.c2_in;
    }

    const float a1 = *batch.a1, a2 = *batch.a2;
    const uint32_t bid = blockIdx.x;
    AdamTensorDesc d = batch.t[0];
#ifdef __CUDACC__
#pragma unroll
#endif
    for (uint32_t k = 1; k < max_adam_batch; ++k) {
        if (k < batch.count && bid >= batch.t[k].block_start) d = batch.t[k];
    }
    const uint32_t local_block = bid - d.block_start;
    const uint64_t stride = uint64_t(d.num_blocks) * blockDim.x;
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
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = reinterpret_cast<const float4 *>(d.grad)[i];
            const float4 m4 = reinterpret_cast<const float4 *>(d.m_in)[i];
            const float4 v4 = reinterpret_cast<const float4 *>(d.v_in)[i];
            const float4 w4 = reinterpret_cast<const float4 *>(d.w_in)[i];
            float4 mn4{}, vn4{}, wn4{};
            update_one(g4.x, m4.x, v4.x, w4.x, mn4.x, vn4.x, wn4.x);
            update_one(g4.y, m4.y, v4.y, w4.y, mn4.y, vn4.y, wn4.y);
            update_one(g4.z, m4.z, v4.z, w4.z, mn4.z, vn4.z, wn4.z);
            update_one(g4.w, m4.w, v4.w, w4.w, mn4.w, vn4.w, wn4.w);
            reinterpret_cast<float4 *>(d.m_out)[i] = mn4;
            reinterpret_cast<float4 *>(d.v_out)[i] = vn4;
            reinterpret_cast<float4 *>(d.w_out)[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, vn, wn;
            update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
            d.m_out[i] = mn;
            d.v_out[i] = vn;
            d.w_out[i] = wn;
        }
        return;
    }
    for (uint64_t i = tid; i < n; i += stride) {
        float mn, vn, wn;
        update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
        d.m_out[i] = mn;
        d.v_out[i] = vn;
        d.w_out[i] = wn;
    }
}

__global__ void sgd_step_kernel(
    uint64_t n, const float *grad, const float *m_in, const float *w_in,
    float *m_out, float *w_out,
    const float *betap, const float *lrp,
    bool check_m, bool check_w, int *invalid) {
    const float beta = betap ? *betap : 0.0f;
    const float lr = *lrp;
    const bool has_mom = m_in != nullptr;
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
        const float wn = w - dir * lr;
        w_out[i] = wn;
        if (check_w && !isfinite(wn)) atomicExch(invalid, 1);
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
