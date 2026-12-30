// Vectorized multi-tensor Adam/AdamW, multi-tensor SGD, AMSGrad, Lion, Adagrad, RMSprop,
// and host-validation packing CUDA kernels (128-bit float4 ldg4 + hoisted finiteness flag).
#pragma once

#include "common.cuh"

namespace heme {

// --- Fused multi-tensor optimizer kernels ---

constexpr unsigned max_adam_batch = 32;
constexpr unsigned max_sgd_batch = 32;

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
    // O(log2(32)) = 5-step binary search in constant memory (zero struct copies, zero stack frame!).
    uint32_t lo = 0, hi = batch.count;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (bid >= batch.t[mid].block_start) lo = mid;
        else hi = mid;
    }
    const AdamTensorDesc &d = batch.t[lo];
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
    bool bad = false;

    auto update_one = [&](float g, float m, float v, float w, float &mn, float &vn, float &wn) {
        const float sq = g * g;
        mn = m * b1 + g * a1;
        vn = v * b2 + sq * a2;
        const float dir = (mn * inv_c1) / (sqrtf(vn * inv_c2) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_m && !isfinite(mn)) || (check_v && !isfinite(vn)) || (check_w && !isfinite(wn)))
            bad = true;
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(d.grad) && aligned16(d.m_in) && aligned16(d.v_in) &&
                      aligned16(d.w_in) && aligned16(d.m_out) && aligned16(d.v_out) &&
                      aligned16(d.w_out);
    const uint64_t tid = uint64_t(local_block) * blockDim.x + threadIdx.x;
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(d.grad);
        const float4 *pm = reinterpret_cast<const float4 *>(d.m_in);
        const float4 *pv = reinterpret_cast<const float4 *>(d.v_in);
        const float4 *pw = reinterpret_cast<const float4 *>(d.w_in);
        float4 *om = reinterpret_cast<float4 *>(d.m_out);
        float4 *ov = reinterpret_cast<float4 *>(d.v_out);
        float4 *ow = reinterpret_cast<float4 *>(d.w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = ldg4(&pg[i]);
            const float4 m4 = ldg4(&pm[i]);
            const float4 v4 = ldg4(&pv[i]);
            const float4 w4 = ldg4(&pw[i]);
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
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, vn, wn;
            update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
            d.m_out[i] = mn;
            d.v_out[i] = vn;
            d.w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn, vn, wn;
            update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
            d.m_out[i] = mn;
            d.v_out[i] = vn;
            d.w_out[i] = wn;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

struct SgdTensorDesc {
    uint64_t n;
    const float *grad;
    const float *m_in;
    const float *w_in;
    float *m_out;
    float *w_out;
    uint32_t block_start;
    uint16_t num_blocks;
    uint16_t flags;
};

struct SgdMultiBatch {
    uint32_t count;
    uint32_t has_mom;
    const float *beta;
    const float *lr;
    SgdTensorDesc t[max_sgd_batch];
};

__global__ void sgd_multi_step_kernel(SgdMultiBatch batch, int *invalid) {
    if (batch.count == 0) return;
    const uint32_t bid = blockIdx.x;
    uint32_t lo = 0, hi = batch.count;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (bid >= batch.t[mid].block_start) lo = mid;
        else hi = mid;
    }
    const SgdTensorDesc &d = batch.t[lo];
    const uint32_t local_block = bid - d.block_start;
    const uint64_t stride = uint64_t(d.num_blocks) * blockDim.x;
    const uint64_t tid = uint64_t(local_block) * blockDim.x + threadIdx.x;
    const uint64_t n = d.n;
    const bool has_mom = batch.has_mom != 0;
    const float beta = has_mom ? *batch.beta : 0.0f;
    const float lr = *batch.lr;
    const bool chk_m = (d.flags & 1u) != 0;
    const bool chk_w = (d.flags & 2u) != 0;
    bool bad = false;

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(d.grad) && aligned16(d.w_in) && aligned16(d.w_out) &&
                      (!has_mom || (aligned16(d.m_in) && aligned16(d.m_out)));
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(d.grad);
        const float4 *pw = reinterpret_cast<const float4 *>(d.w_in);
        float4 *ow = reinterpret_cast<float4 *>(d.w_out);
        const float4 *pm = has_mom ? reinterpret_cast<const float4 *>(d.m_in) : nullptr;
        float4 *om = has_mom ? reinterpret_cast<float4 *>(d.m_out) : nullptr;
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g = ldg4(&pg[i]);
            const float4 w = ldg4(&pw[i]);
            float4 dir = g;
            if (has_mom) {
                const float4 m = ldg4(&pm[i]);
                dir = {m.x * beta + g.x, m.y * beta + g.y, m.z * beta + g.z, m.w * beta + g.w};
                om[i] = dir;
                if (chk_m && (!isfinite(dir.x) || !isfinite(dir.y) ||
                              !isfinite(dir.z) || !isfinite(dir.w))) {
                    bad = true;
                }
            }
            const float4 wn = {w.x - dir.x * lr, w.y - dir.y * lr,
                               w.z - dir.z * lr, w.w - dir.w * lr};
            ow[i] = wn;
            if (chk_w && (!isfinite(wn.x) || !isfinite(wn.y) ||
                          !isfinite(wn.z) || !isfinite(wn.w))) {
                bad = true;
            }
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            const float g = d.grad[i];
            float dir = g;
            if (has_mom) {
                dir = d.m_in[i] * beta + g;
                d.m_out[i] = dir;
                if (chk_m && !isfinite(dir)) bad = true;
            }
            const float wn = d.w_in[i] - dir * lr;
            d.w_out[i] = wn;
            if (chk_w && !isfinite(wn)) bad = true;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            const float g = d.grad[i];
            float dir = g;
            if (has_mom) {
                dir = d.m_in[i] * beta + g;
                d.m_out[i] = dir;
                if (chk_m && !isfinite(dir)) bad = true;
            }
            const float wn = d.w_in[i] - dir * lr;
            d.w_out[i] = wn;
            if (chk_w && !isfinite(wn)) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void sgd_step_kernel(
    uint64_t n, const float * __restrict__ grad, const float * __restrict__ m_in,
    const float * __restrict__ w_in, float * __restrict__ m_out, float * __restrict__ w_out,
    const float * __restrict__ betap, const float * __restrict__ lrp,
    bool check_m, bool check_w, int *invalid) {
    const float beta = betap ? *betap : 0.0f;
    const float lr = *lrp;
    const bool has_mom = m_in != nullptr;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(grad) && aligned16(w_in) && aligned16(w_out) &&
                      (!has_mom || (aligned16(m_in) && aligned16(m_out)));
    bool bad = false;
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(grad);
        const float4 *pw = reinterpret_cast<const float4 *>(w_in);
        float4 *ow = reinterpret_cast<float4 *>(w_out);
        const float4 *pm = has_mom ? reinterpret_cast<const float4 *>(m_in) : nullptr;
        float4 *om = has_mom ? reinterpret_cast<float4 *>(m_out) : nullptr;
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g = ldg4(&pg[i]);
            const float4 w = ldg4(&pw[i]);
            float4 dir = g;
            if (has_mom) {
                const float4 m = ldg4(&pm[i]);
                dir = {m.x * beta + g.x, m.y * beta + g.y, m.z * beta + g.z, m.w * beta + g.w};
                om[i] = dir;
                if (check_m && (!isfinite(dir.x) || !isfinite(dir.y) ||
                                !isfinite(dir.z) || !isfinite(dir.w))) {
                    bad = true;
                }
            }
            const float4 wn = {w.x - dir.x * lr, w.y - dir.y * lr,
                               w.z - dir.z * lr, w.w - dir.w * lr};
            ow[i] = wn;
            if (check_w && (!isfinite(wn.x) || !isfinite(wn.y) ||
                            !isfinite(wn.z) || !isfinite(wn.w))) {
                bad = true;
            }
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            const float g = grad[i];
            float dir = g;
            if (has_mom) {
                dir = m_in[i] * beta + g;
                m_out[i] = dir;
                if (check_m && !isfinite(dir)) bad = true;
            }
            const float wn = w_in[i] - dir * lr;
            w_out[i] = wn;
            if (check_w && !isfinite(wn)) bad = true;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            const float g = grad[i];
            float dir = g;
            if (has_mom) {
                dir = m_in[i] * beta + g;
                m_out[i] = dir;
                if (check_m && !isfinite(dir)) bad = true;
            }
            const float wn = w_in[i] - dir * lr;
            w_out[i] = wn;
            if (check_w && !isfinite(wn)) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void amsgrad_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ m_in,
    const float * __restrict__ v_in,
    const float * __restrict__ vmax_in,
    const float * __restrict__ w_in,
    float * __restrict__ m_out,
    float * __restrict__ v_out,
    float * __restrict__ vmax_out,
    float * __restrict__ w_out,
    const float * __restrict__ a1p,
    const float * __restrict__ a2p,
    const float * __restrict__ b1p,
    const float * __restrict__ b2p,
    const float * __restrict__ c1p,
    const float * __restrict__ c2p,
    const float * __restrict__ epsp,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    uint32_t check_flags,
    int *invalid) {
    const float a1 = *a1p, a2 = *a2p, b1 = *b1p, b2 = *b2p;
    const float inv_c1 = 1.0f / (*c1p), inv_c2 = 1.0f / (*c2p);
    const float eps = *epsp, lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    const bool chk_m = (check_flags & 1u) != 0;
    const bool chk_v = (check_flags & 2u) != 0;
    const bool chk_vm = (check_flags & 4u) != 0;
    const bool chk_w = (check_flags & 8u) != 0;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    bool bad = false;

    auto step1 = [&](float g, float m, float v, float vp, float w,
                     float &mn, float &vn, float &vmn, float &wn) {
        mn = m * b1 + g * a1;
        vn = v * b2 + (g * g) * a2;
        vmn = (vp != vp) ? vp : ((vn != vn) ? vn : (vp > vn ? vp : vn));
        const float dir = (mn * inv_c1) / (sqrtf(vmn * inv_c2) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((chk_m && !isfinite(mn)) || (chk_v && !isfinite(vn)) ||
            (chk_vm && !isfinite(vmn)) || (chk_w && !isfinite(wn))) {
            bad = true;
        }
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(grad) && aligned16(m_in) && aligned16(v_in) &&
                      aligned16(vmax_in) && aligned16(w_in) && aligned16(m_out) &&
                      aligned16(v_out) && aligned16(vmax_out) && aligned16(w_out);
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(grad);
        const float4 *pm = reinterpret_cast<const float4 *>(m_in);
        const float4 *pv = reinterpret_cast<const float4 *>(v_in);
        const float4 *pvm = reinterpret_cast<const float4 *>(vmax_in);
        const float4 *pw = reinterpret_cast<const float4 *>(w_in);
        float4 *om = reinterpret_cast<float4 *>(m_out);
        float4 *ov = reinterpret_cast<float4 *>(v_out);
        float4 *ovm = reinterpret_cast<float4 *>(vmax_out);
        float4 *ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = ldg4(&pg[i]), m4 = ldg4(&pm[i]), v4 = ldg4(&pv[i]);
            const float4 vp4 = ldg4(&pvm[i]), w4 = ldg4(&pw[i]);
            float4 mn4{}, vn4{}, vmn4{}, wn4{};
            step1(g4.x, m4.x, v4.x, vp4.x, w4.x, mn4.x, vn4.x, vmn4.x, wn4.x);
            step1(g4.y, m4.y, v4.y, vp4.y, w4.y, mn4.y, vn4.y, vmn4.y, wn4.y);
            step1(g4.z, m4.z, v4.z, vp4.z, w4.z, mn4.z, vn4.z, vmn4.z, wn4.z);
            step1(g4.w, m4.w, v4.w, vp4.w, w4.w, mn4.w, vn4.w, vmn4.w, wn4.w);
            om[i] = mn4; ov[i] = vn4; ovm[i] = vmn4; ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, vn, vmn, wn;
            step1(grad[i], m_in[i], v_in[i], vmax_in[i], w_in[i], mn, vn, vmn, wn);
            m_out[i] = mn; v_out[i] = vn; vmax_out[i] = vmn; w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn, vn, vmn, wn;
            step1(grad[i], m_in[i], v_in[i], vmax_in[i], w_in[i], mn, vn, vmn, wn);
            m_out[i] = mn; v_out[i] = vn; vmax_out[i] = vmn; w_out[i] = wn;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void lion_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ m_in,
    const float * __restrict__ w_in,
    float * __restrict__ m_out,
    float * __restrict__ w_out,
    const float * __restrict__ b1p,
    const float * __restrict__ a1p,
    const float * __restrict__ b2p,
    const float * __restrict__ a2p,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    bool check_m,
    bool check_w,
    int *invalid) {
    const float b1 = *b1p, a1 = *a1p, b2 = *b2p, a2 = *a2p;
    const float lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    bool bad = false;

    auto step1 = [&](float g, float m, float w, float &mn, float &wn) {
        const float interp = m * b1 + g * a1;
        const float dir = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : (interp == 0.0f ? 0.0f : interp));
        mn = m * b2 + g * a2;
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_m && !isfinite(mn)) || (check_w && !isfinite(wn))) bad = true;
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(grad) && aligned16(m_in) && aligned16(w_in) &&
                      aligned16(m_out) && aligned16(w_out);
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(grad);
        const float4 *pm = reinterpret_cast<const float4 *>(m_in);
        const float4 *pw = reinterpret_cast<const float4 *>(w_in);
        float4 *om = reinterpret_cast<float4 *>(m_out);
        float4 *ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = ldg4(&pg[i]), m4 = ldg4(&pm[i]), w4 = ldg4(&pw[i]);
            float4 mn4{}, wn4{};
            step1(g4.x, m4.x, w4.x, mn4.x, wn4.x);
            step1(g4.y, m4.y, w4.y, mn4.y, wn4.y);
            step1(g4.z, m4.z, w4.z, mn4.z, wn4.z);
            step1(g4.w, m4.w, w4.w, mn4.w, wn4.w);
            om[i] = mn4; ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, wn;
            step1(grad[i], m_in[i], w_in[i], mn, wn);
            m_out[i] = mn; w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn, wn;
            step1(grad[i], m_in[i], w_in[i], mn, wn);
            m_out[i] = mn; w_out[i] = wn;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void adagrad_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ acc_in,
    const float * __restrict__ w_in,
    float * __restrict__ acc_out,
    float * __restrict__ w_out,
    const float * __restrict__ epsp,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    bool check_acc,
    bool check_w,
    int *invalid) {
    const float eps = *epsp, lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    bool bad = false;

    auto step1 = [&](float g, float a, float w, float &an, float &wn) {
        an = a + g * g;
        const float dir = g / (sqrtf(an) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_acc && !isfinite(an)) || (check_w && !isfinite(wn))) bad = true;
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(grad) && aligned16(acc_in) && aligned16(w_in) &&
                      aligned16(acc_out) && aligned16(w_out);
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(grad);
        const float4 *pa = reinterpret_cast<const float4 *>(acc_in);
        const float4 *pw = reinterpret_cast<const float4 *>(w_in);
        float4 *oa = reinterpret_cast<float4 *>(acc_out);
        float4 *ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = ldg4(&pg[i]), a4 = ldg4(&pa[i]), w4 = ldg4(&pw[i]);
            float4 an4{}, wn4{};
            step1(g4.x, a4.x, w4.x, an4.x, wn4.x);
            step1(g4.y, a4.y, w4.y, an4.y, wn4.y);
            step1(g4.z, a4.z, w4.z, an4.z, wn4.z);
            step1(g4.w, a4.w, w4.w, an4.w, wn4.w);
            oa[i] = an4; ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float an, wn;
            step1(grad[i], acc_in[i], w_in[i], an, wn);
            acc_out[i] = an; w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float an, wn;
            step1(grad[i], acc_in[i], w_in[i], an, wn);
            acc_out[i] = an; w_out[i] = wn;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void rmsprop_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ sq_in,
    const float * __restrict__ gavg_in,
    const float * __restrict__ mom_in,
    const float * __restrict__ w_in,
    float * __restrict__ sq_out,
    float * __restrict__ gavg_out,
    float * __restrict__ mom_out,
    float * __restrict__ w_out,
    const float * __restrict__ alphap,
    const float * __restrict__ one_minus_ap,
    const float * __restrict__ floorp,
    const float * __restrict__ epsp,
    const float * __restrict__ momp,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    uint32_t check_flags,
    int *invalid) {
    const float alpha = *alphap, oma = *one_minus_ap, eps = *epsp, lr = *lrp;
    const float vfloor = floorp ? *floorp : 0.0f;
    const float mom = momp ? *momp : 0.0f;
    const float wd = wdp ? *wdp : 0.0f;
    const bool centered = gavg_in != nullptr;
    const bool has_mom = mom_in != nullptr;
    const bool has_wd = wdp != nullptr;
    const bool chk_sq = (check_flags & 1u) != 0;
    const bool chk_ga = (check_flags & 2u) != 0;
    const bool chk_m = (check_flags & 4u) != 0;
    const bool chk_w = (check_flags & 8u) != 0;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    bool bad = false;

    auto step1 = [&](float g, float sq, float ga, float m, float w,
                     float &sqn, float &gan, float &mn, float &wn) {
        sqn = sq * alpha + (g * g) * oma;
        float var = sqn;
        gan = 0.0f;
        if (centered) {
            gan = ga * alpha + g * oma;
            if (chk_ga && !isfinite(gan)) bad = true;
            const float raw_var = sqn - gan * gan;
            var = (raw_var != raw_var)
                      ? raw_var
                      : ((vfloor != vfloor) ? vfloor : (raw_var > vfloor ? raw_var : vfloor));
        }
        const float step_dir = g / (sqrtf(var) + eps);
        mn = has_mom ? (m * mom + step_dir) : step_dir;
        if (has_mom && chk_m && !isfinite(mn)) bad = true;
        const float delta = has_wd ? (mn + w * wd) : mn;
        wn = w - delta * lr;
        if ((chk_sq && !isfinite(sqn)) || (chk_w && !isfinite(wn))) bad = true;
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0 && aligned16(grad) && aligned16(sq_in) && aligned16(w_in) &&
                      aligned16(sq_out) && aligned16(w_out) &&
                      (!centered || (aligned16(gavg_in) && aligned16(gavg_out))) &&
                      (!has_mom || (aligned16(mom_in) && aligned16(mom_out)));
    if (vec4) {
        const float4 *pg = reinterpret_cast<const float4 *>(grad);
        const float4 *psq = reinterpret_cast<const float4 *>(sq_in);
        const float4 *pga = centered ? reinterpret_cast<const float4 *>(gavg_in) : nullptr;
        const float4 *pm = has_mom ? reinterpret_cast<const float4 *>(mom_in) : nullptr;
        const float4 *pw = reinterpret_cast<const float4 *>(w_in);
        float4 *osq = reinterpret_cast<float4 *>(sq_out);
        float4 *oga = centered ? reinterpret_cast<float4 *>(gavg_out) : nullptr;
        float4 *om = has_mom ? reinterpret_cast<float4 *>(mom_out) : nullptr;
        float4 *ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = ldg4(&pg[i]), sq4 = ldg4(&psq[i]), w4 = ldg4(&pw[i]);
            const float4 ga4 = centered ? ldg4(&pga[i]) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            const float4 m4 = has_mom ? ldg4(&pm[i]) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            float4 sqn4{}, gan4{}, mn4{}, wn4{};
            step1(g4.x, sq4.x, ga4.x, m4.x, w4.x, sqn4.x, gan4.x, mn4.x, wn4.x);
            step1(g4.y, sq4.y, ga4.y, m4.y, w4.y, sqn4.y, gan4.y, mn4.y, wn4.y);
            step1(g4.z, sq4.z, ga4.z, m4.z, w4.z, sqn4.z, gan4.z, mn4.z, wn4.z);
            step1(g4.w, sq4.w, ga4.w, m4.w, w4.w, sqn4.w, gan4.w, mn4.w, wn4.w);
            osq[i] = sqn4;
            if (centered) oga[i] = gan4;
            if (has_mom) om[i] = mn4;
            ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float sqn, gan, mn, wn;
            step1(grad[i], sq_in[i], centered ? gavg_in[i] : 0.0f, has_mom ? mom_in[i] : 0.0f,
                  w_in[i], sqn, gan, mn, wn);
            sq_out[i] = sqn;
            if (centered) gavg_out[i] = gan;
            if (has_mom) mom_out[i] = mn;
            w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float sqn, gan, mn, wn;
            step1(grad[i], sq_in[i], centered ? gavg_in[i] : 0.0f, has_mom ? mom_in[i] : 0.0f,
                  w_in[i], sqn, gan, mn, wn);
            sq_out[i] = sqn;
            if (centered) gavg_out[i] = gan;
            if (has_mom) mom_out[i] = mn;
            w_out[i] = wn;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void pack_validation_kernel(const int *invalid, const float *objective,
                                       HostValidation *dst) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst->failed = *invalid;
        dst->loss = *objective;
    }
}

__global__ void pack_validation_typed_kernel(const int *invalid, uint32_t obj_dtype,
                                             const void *objective, HostValidation *dst) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst->failed = *invalid;
        dst->loss = load_scalar_as_f32(objective, obj_dtype, 0);
    }
}

} // namespace heme
