#pragma once

#include "common.cuh"

namespace heme {

// --- Fused layer and attention kernels ---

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

// --- Fused optimizer kernels ---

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

} // namespace heme
