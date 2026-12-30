// Fused pointwise, broadcast, layout, activation, and MSE CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

// --- Fused pointwise, broadcast, layout, activation, and MSE kernels ---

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
                const float4 m = {apply_binary_basic(bin_op, x.x, y.x), apply_binary_basic(bin_op, x.y, y.y),
                                  apply_binary_basic(bin_op, x.z, y.z), apply_binary_basic(bin_op, x.w, y.w)};
                if (mid) mid[idx] = m;
                dst[idx] = {apply_unary_basic(un_op, m.x), apply_unary_basic(un_op, m.y),
                            apply_unary_basic(un_op, m.z), apply_unary_basic(un_op, m.w)};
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
            const float4 m = {apply_binary_basic(bin_op, x.x, bv), apply_binary_basic(bin_op, x.y, bv),
                              apply_binary_basic(bin_op, x.z, bv), apply_binary_basic(bin_op, x.w, bv)};
            if (mid) mid[base + q] = m;
            dst[base + q] = {apply_unary_basic(un_op, m.x), apply_unary_basic(un_op, m.y),
                             apply_unary_basic(un_op, m.z), apply_unary_basic(un_op, m.w)};
        }
    }
}

// Fused scalar binary op + broadcast fill (e.g. mean backward: scale = seed * inv_n; fill(scale)).
__global__ void scalar_op_fill_kernel(uint64_t op, uint64_t count,
                                      const float * __restrict__ a, const float * __restrict__ b,
                                      float * __restrict__ scalar_out, float * __restrict__ out) {
    const float v = apply_binary_basic(op, a[0], b[0]);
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
        if (mode == 0) return apply_unary_basic(op2, apply_binary_basic(op1, va, vb));
        if (mode == 1) return apply_binary_basic(op2, apply_unary_basic(op1, va), vb);
        if (mode == 2) return apply_binary_basic(op2, vb, apply_unary_basic(op1, va));
        if (mode == 3) return apply_binary_basic(op2, apply_binary_basic(op1, va, vb), vc);
        if (mode == 4) return apply_binary_basic(op2, vc, apply_binary_basic(op1, va, vb));
        return apply_binary_basic(op2, apply_binary_basic(op1, va, vb), sc);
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
                                   float * __restrict__ loss_out, float * __restrict__ dy_out) {
    __shared__ DS scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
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

template <bool IsGelu>
__device__ HEME_FORCEINLINE void bias_act_vec4_impl(uint64_t rows, uint64_t quads,
                                                    const float * __restrict__ x,
                                                    const float * __restrict__ bias,
                                                    float * __restrict__ bias_out,
                                                    float * __restrict__ out) {
    auto act1 = [](float v) -> float {
        if constexpr (IsGelu) {
            constexpr float inv_sqrt2 = 0.70710678118654752440f;
            return 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        } else {
            const float z = expf(-fabsf(v));
            const float s = v >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
            return v * s;
        }
    };
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pb = reinterpret_cast<const float4 *>(bias);
    float4 *ob = bias_out ? reinterpret_cast<float4 *>(bias_out) : nullptr;
    float4 *dst = reinterpret_cast<float4 *>(out);
    const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
    for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
         q += uint64_t(gridDim.x) * blockDim.x) {
        const float4 b4 = ldg4(&pb[q]);
        for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
             r += r_stride) {
            const uint64_t idx = r * quads + q;
            const float4 v = ldg4(&px[idx]);
            const float4 m = {v.x + b4.x, v.y + b4.y, v.z + b4.z, v.w + b4.w};
            if (ob) ob[idx] = m;
            dst[idx] = {act1(m.x), act1(m.y), act1(m.z), act1(m.w)};
        }
    }
}

// Fused 2D row bias + exact erf GELU activation (vec4).
__global__ void bias_gelu_vec4_kernel(uint64_t rows, uint64_t quads,
                                      const float * __restrict__ x,
                                      const float * __restrict__ bias,
                                      float * __restrict__ bias_out,
                                      float * __restrict__ out) {
    bias_act_vec4_impl<true>(rows, quads, x, bias, bias_out, out);
}

// Fused 2D row bias + SiLU activation (vec4).
__global__ void bias_silu_vec4_kernel(uint64_t rows, uint64_t quads,
                                      const float * __restrict__ x,
                                      const float * __restrict__ bias,
                                      float * __restrict__ bias_out,
                                      float * __restrict__ out) {
    bias_act_vec4_impl<false>(rows, quads, x, bias, bias_out, out);
}

// Fused SwiGLU (`silu(gate) * up`) and GeGLU (`gelu(gate) * up`) with float4 vectorization.
template <bool IsGelu>
__device__ HEME_FORCEINLINE float gated_act_one(float g, float u) {
    if constexpr (IsGelu) {
        constexpr float inv_sqrt2 = 0.70710678118654752440f;
        return 0.5f * g * (1.0f + erff(g * inv_sqrt2)) * u;
    } else {
        const float z = fast_expf(-fabsf(g));
        const float s = g >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
        return (g * s) * u;
    }
}

template <bool IsGelu>
__global__ void gated_glu_kernel(uint64_t count, const float * __restrict__ gate,
                                 const float * __restrict__ up,
                                 const float * __restrict__ res,
                                 float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(gate) && aligned16(up) && aligned16(out) &&
        (!res || aligned16(res))) {
        const float4 *pg = reinterpret_cast<const float4 *>(gate);
        const float4 *pu = reinterpret_cast<const float4 *>(up);
        const float4 *pr = res ? reinterpret_cast<const float4 *>(res) : nullptr;
        float4 *po = reinterpret_cast<float4 *>(out);
        if (pr) {
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
                 i += uint64_t(gridDim.x) * blockDim.x) {
                const float4 g = ldg4(&pg[i]);
                const float4 u = ldg4(&pu[i]);
                const float4 r = ldg4(&pr[i]);
                po[i] = {gated_act_one<IsGelu>(g.x, u.x) + r.x,
                         gated_act_one<IsGelu>(g.y, u.y) + r.y,
                         gated_act_one<IsGelu>(g.z, u.z) + r.z,
                         gated_act_one<IsGelu>(g.w, u.w) + r.w};
            }
        } else {
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
                 i += uint64_t(gridDim.x) * blockDim.x) {
                const float4 g = ldg4(&pg[i]);
                const float4 u = ldg4(&pu[i]);
                po[i] = {gated_act_one<IsGelu>(g.x, u.x), gated_act_one<IsGelu>(g.y, u.y),
                         gated_act_one<IsGelu>(g.z, u.z), gated_act_one<IsGelu>(g.w, u.w)};
            }
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float v = gated_act_one<IsGelu>(gate[i], up[i]);
            out[i] = res ? (v + res[i]) : v;
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float v = gated_act_one<IsGelu>(gate[i], up[i]);
        out[i] = res ? (v + res[i]) : v;
    }
}

// Native FP16 / BF16 SwiGLU & GeGLU (+ optional residual add, 64-bit vectorized, FP32 compute).
template <bool IsBf16, bool IsGelu>
__global__ void gated_glu_half_kernel(uint64_t count, const uint16_t * __restrict__ gate,
                                      const uint16_t * __restrict__ up,
                                      const uint16_t * __restrict__ res,
                                      uint16_t * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned8(gate) && aligned8(up) && aligned8(out) &&
        (!res || aligned8(res))) {
        const uint64_t *pg = reinterpret_cast<const uint64_t *>(gate);
        const uint64_t *pu = reinterpret_cast<const uint64_t *>(up);
        const uint64_t *pr = res ? reinterpret_cast<const uint64_t *>(res) : nullptr;
        uint64_t *po = reinterpret_cast<uint64_t *>(out);
        if (pr) {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 g = unpack4_f16_bf16<IsBf16>(ldg_u64(&pg[i]));
                const float4 u = unpack4_f16_bf16<IsBf16>(ldg_u64(&pu[i]));
                const float4 r = unpack4_f16_bf16<IsBf16>(ldg_u64(&pr[i]));
                po[i] = pack4_f16_bf16<IsBf16>({
                    gated_act_one<IsGelu>(g.x, u.x) + r.x,
                    gated_act_one<IsGelu>(g.y, u.y) + r.y,
                    gated_act_one<IsGelu>(g.z, u.z) + r.z,
                    gated_act_one<IsGelu>(g.w, u.w) + r.w});
            }
        } else {
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 g = unpack4_f16_bf16<IsBf16>(ldg_u64(&pg[i]));
                const float4 u = unpack4_f16_bf16<IsBf16>(ldg_u64(&pu[i]));
                po[i] = pack4_f16_bf16<IsBf16>({
                    gated_act_one<IsGelu>(g.x, u.x), gated_act_one<IsGelu>(g.y, u.y),
                    gated_act_one<IsGelu>(g.z, u.z), gated_act_one<IsGelu>(g.w, u.w)});
            }
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            const float gv = IsBf16 ? bf16_to_f32(gate[i]) : f16_to_f32(gate[i]);
            const float uv = IsBf16 ? bf16_to_f32(up[i]) : f16_to_f32(up[i]);
            float rv = gated_act_one<IsGelu>(gv, uv);
            if (res) rv += IsBf16 ? bf16_to_f32(res[i]) : f16_to_f32(res[i]);
            out[i] = IsBf16 ? f32_to_bf16_rne(rv) : f32_to_f16_rne(rv);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        const float gv = IsBf16 ? bf16_to_f32(gate[i]) : f16_to_f32(gate[i]);
        const float uv = IsBf16 ? bf16_to_f32(up[i]) : f16_to_f32(up[i]);
        float rv = gated_act_one<IsGelu>(gv, uv);
        if (res) rv += IsBf16 ? bf16_to_f32(res[i]) : f16_to_f32(res[i]);
        out[i] = IsBf16 ? f32_to_bf16_rne(rv) : f32_to_f16_rne(rv);
    }
}

// Lightweight register-tiled 32x32x16 FP32 SGEMM for small / batched shapes (block = (8, 8) = 64 threads,
// 4x4 micro-tile/thread, 4.2 KB SMEM, 0 spills). Supports optional bias, ReLU, and residual C add.
// epi_mode: 0 = none, 1 = bias, 2 = relu_bias, 4 = relu.
__global__ void small_sgemm_32x32_kernel(
    int M, int N, int K, int batches, uint8_t epi_mode, bool add_c,
    const float * __restrict__ A, const float * __restrict__ B,
    const float * __restrict__ bias, const float * __restrict__ C,
    float * __restrict__ Out) {
    static constexpr int Tm = 32;
    static constexpr int Tn = 32;
    static constexpr int Tk = 16;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * 8 + tx;

    const uint64_t a_stride = uint64_t(M) * uint64_t(K);
    const uint64_t b_stride = uint64_t(K) * uint64_t(N);
    const uint64_t c_stride = uint64_t(M) * uint64_t(N);
    const bool a_vec4 = ((K & 3) == 0) && aligned16(A) && (((a_stride & 3ULL) == 0) || batches == 1);
    const bool b_vec4 = ((N & 3) == 0) && aligned16(B) && (((b_stride & 3ULL) == 0) || batches == 1);
    const bool o_vec4 = ((N & 3) == 0) && aligned16(Out) && (((c_stride & 3ULL) == 0) || batches == 1);
    const bool c_vec4 = add_c && ((N & 3) == 0) && aligned16(C) && (((c_stride & 3ULL) == 0) || batches == 1);

    const bool has_bias = (epi_mode == 1u || epi_mode == 2u) && bias != nullptr;
    const bool has_relu = (epi_mode == 2u || epi_mode == 4u);

    for (int batch = static_cast<int>(blockIdx.z); batch < batches;
         batch += static_cast<int>(gridDim.z)) {
        const float *Ab = A + uint64_t(batch) * a_stride;
        const float *Bb = B + uint64_t(batch) * b_stride;
        const float *Cb = add_c ? (C + uint64_t(batch) * c_stride) : nullptr;
        float *Ob = Out + uint64_t(batch) * c_stride;

        for (int m_base = static_cast<int>(blockIdx.y) * Tm; m_base < M;
             m_base += static_cast<int>(gridDim.y) * Tm) {
            for (int n_base = static_cast<int>(blockIdx.x) * Tn; n_base < N;
                 n_base += static_cast<int>(gridDim.x) * Tn) {
                float acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (int r = 0; r < 4; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
                }

                for (int k_base = 0; k_base < K; k_base += Tk) {
                    if (a_vec4 && k_base + Tk <= K) {
                        const int mr0 = tid >> 2;
                        const int kc = (tid & 3) << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (int h = 0; h < 2; ++h) {
                            const int mr = mr0 + h * 16;
                            const int gm = m_base + mr;
                            float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                            if (gm < M) {
                                v = ldg4(reinterpret_cast<const float4 *>(
                                    Ab + uint64_t(gm) * uint64_t(K) + k_base + kc));
                            }
                            sA[kc + 0][mr] = v.x;
                            sA[kc + 1][mr] = v.y;
                            sA[kc + 2][mr] = v.z;
                            sA[kc + 3][mr] = v.w;
                        }
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (int p = 0; p < 8; ++p) {
                            const int idx = tid + p * 64;
                            const int mr = idx >> 4;
                            const int kc = idx & 15;
                            const int gm = m_base + mr;
                            const int gk = k_base + kc;
                            sA[kc][mr] = (gm < M && gk < K)
                                ? Ab[uint64_t(gm) * uint64_t(K) + gk] : 0.0f;
                        }
                    }

                    if (b_vec4 && n_base + Tn <= N) {
                        const int kr0 = tid >> 3;
                        const int nc = (tid & 7) << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (int h = 0; h < 2; ++h) {
                            const int kr = kr0 + h * 8;
                            const int gk = k_base + kr;
                            float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                            if (gk < K) {
                                v = ldg4(reinterpret_cast<const float4 *>(
                                    Bb + uint64_t(gk) * uint64_t(N) + n_base + nc));
                            }
                            sB[kr][nc + 0] = v.x;
                            sB[kr][nc + 1] = v.y;
                            sB[kr][nc + 2] = v.z;
                            sB[kr][nc + 3] = v.w;
                        }
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (int p = 0; p < 8; ++p) {
                            const int idx = tid + p * 64;
                            const int kr = idx >> 5;
                            const int nc = idx & 31;
                            const int gk = k_base + kr;
                            const int gn = n_base + nc;
                            sB[kr][nc] = (gk < K && gn < N)
                                ? Bb[uint64_t(gk) * uint64_t(N) + gn] : 0.0f;
                        }
                    }
                    __syncthreads();

                    const int mr0 = ty << 2;
                    const int nc0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (int kk = 0; kk < Tk; ++kk) {
                        const float a0 = sA[kk][mr0 + 0];
                        const float a1 = sA[kk][mr0 + 1];
                        const float a2 = sA[kk][mr0 + 2];
                        const float a3 = sA[kk][mr0 + 3];
                        const float b0 = sB[kk][nc0 + 0];
                        const float b1 = sB[kk][nc0 + 1];
                        const float b2 = sB[kk][nc0 + 2];
                        const float b3 = sB[kk][nc0 + 3];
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

                const int gn0 = n_base + (tx << 2);
                float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (has_bias) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (int c = 0; c < 4; ++c) {
                        if (gn0 + c < N) bv[c] = bias[gn0 + c];
                    }
                }
#ifdef __CUDACC__
#pragma unroll
#endif
                for (int r = 0; r < 4; ++r) {
                    const int gm = m_base + (ty << 2) + r;
                    if (gm >= M) continue;
                    const uint64_t row_off = uint64_t(gm) * uint64_t(N) + gn0;
                    if (o_vec4 && gn0 + 4 <= N) {
                        float4 rv = {acc[r][0] + bv[0], acc[r][1] + bv[1],
                                     acc[r][2] + bv[2], acc[r][3] + bv[3]};
                        if (add_c) {
                            const float4 cv = c_vec4
                                ? ldg4(reinterpret_cast<const float4 *>(Cb + row_off))
                                : float4{Cb[row_off + 0], Cb[row_off + 1],
                                         Cb[row_off + 2], Cb[row_off + 3]};
                            rv = {rv.x + cv.x, rv.y + cv.y, rv.z + cv.z, rv.w + cv.w};
                        }
                        if (has_relu) {
                            rv = {rv.x < 0.0f ? 0.0f : rv.x, rv.y < 0.0f ? 0.0f : rv.y,
                                  rv.z < 0.0f ? 0.0f : rv.z, rv.w < 0.0f ? 0.0f : rv.w};
                        }
                        *reinterpret_cast<float4 *>(Ob + row_off) = rv;
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (int c = 0; c < 4; ++c) {
                            if (gn0 + c < N) {
                                float v = acc[r][c] + bv[c];
                                if (add_c) v += Cb[row_off + c];
                                if (has_relu && v < 0.0f) v = 0.0f;
                                Ob[row_off + c] = v;
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace heme
