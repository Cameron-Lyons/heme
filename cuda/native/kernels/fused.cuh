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

// Fused 2D row bias + exact erf GELU activation (vec4).
__global__ void bias_gelu_vec4_kernel(uint64_t rows, uint64_t quads,
                                      const float * __restrict__ x,
                                      const float * __restrict__ bias,
                                      float * __restrict__ bias_out,
                                      float * __restrict__ out) {
    constexpr float inv_sqrt2 = 0.70710678118654752440f;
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
            dst[idx] = {
                0.5f * m.x * (1.0f + erff(m.x * inv_sqrt2)),
                0.5f * m.y * (1.0f + erff(m.y * inv_sqrt2)),
                0.5f * m.z * (1.0f + erff(m.z * inv_sqrt2)),
                0.5f * m.w * (1.0f + erff(m.w * inv_sqrt2))
            };
        }
    }
}

// Fused 2D row bias + SiLU activation (vec4).
__global__ void bias_silu_vec4_kernel(uint64_t rows, uint64_t quads,
                                      const float * __restrict__ x,
                                      const float * __restrict__ bias,
                                      float * __restrict__ bias_out,
                                      float * __restrict__ out) {
    auto silu1 = [](float v) -> float {
        const float z = expf(-fabsf(v));
        const float s = v >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
        return v * s;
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
            dst[idx] = {silu1(m.x), silu1(m.y), silu1(m.z), silu1(m.w)};
        }
    }
}

} // namespace heme
