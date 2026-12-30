// Vectorized native low-precision / integer / quantized dtype cast, dequant, and finiteness kernels.
#pragma once

#include "common.cuh"

namespace heme {

__global__ void f16_to_f32_kernel(uint64_t count, const uint16_t * __restrict__ src,
                                  float * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned8(src) && aligned16(dst)) {
        const uint64_t *ps = reinterpret_cast<const uint64_t *>(src);
        float4 *pd = reinterpret_cast<float4 *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            pd[i] = unpack4_f16_bf16<false>(ldg_u64(&ps[i]));
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = f16_to_f32(src[i]);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f16_to_f32(src[i]);
    }
}

__global__ void bf16_to_f32_kernel(uint64_t count, const uint16_t * __restrict__ src,
                                   float * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned8(src) && aligned16(dst)) {
        const uint64_t *ps = reinterpret_cast<const uint64_t *>(src);
        float4 *pd = reinterpret_cast<float4 *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            pd[i] = unpack4_f16_bf16<true>(ldg_u64(&ps[i]));
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = bf16_to_f32(src[i]);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

__global__ void f32_to_f8_e4m3_kernel(uint64_t count, const float * __restrict__ src,
                                      uint8_t * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(src) && aligned4(dst)) {
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        uint32_t *pd = reinterpret_cast<uint32_t *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float4 v = ldg4(&ps[i]);
            const uint32_t b0 = f32_to_f8_e4m3_rne(v.x);
            const uint32_t b1 = f32_to_f8_e4m3_rne(v.y);
            const uint32_t b2 = f32_to_f8_e4m3_rne(v.z);
            const uint32_t b3 = f32_to_f8_e4m3_rne(v.w);
            pd[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = f32_to_f8_e4m3_rne(src[i]);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f32_to_f8_e4m3_rne(src[i]);
    }
}

__global__ void f8_e4m3_to_f32_kernel(uint64_t count, const uint8_t * __restrict__ src,
                                      float * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned4(src) && aligned16(dst)) {
        const uint32_t *ps = reinterpret_cast<const uint32_t *>(src);
        float4 *pd = reinterpret_cast<float4 *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const uint32_t pk = ldg_u32(&ps[i]);
            pd[i] = {f8_e4m3_to_f32(static_cast<uint8_t>(pk)),
                     f8_e4m3_to_f32(static_cast<uint8_t>(pk >> 8)),
                     f8_e4m3_to_f32(static_cast<uint8_t>(pk >> 16)),
                     f8_e4m3_to_f32(static_cast<uint8_t>(pk >> 24))};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = f8_e4m3_to_f32(src[i]);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f8_e4m3_to_f32(src[i]);
    }
}

__global__ void f32_to_f8_e5m2_kernel(uint64_t count, const float * __restrict__ src,
                                      uint8_t * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(src) && aligned4(dst)) {
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        uint32_t *pd = reinterpret_cast<uint32_t *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const float4 v = ldg4(&ps[i]);
            const uint32_t b0 = f32_to_f8_e5m2_rne(v.x);
            const uint32_t b1 = f32_to_f8_e5m2_rne(v.y);
            const uint32_t b2 = f32_to_f8_e5m2_rne(v.z);
            const uint32_t b3 = f32_to_f8_e5m2_rne(v.w);
            pd[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = f32_to_f8_e5m2_rne(src[i]);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f32_to_f8_e5m2_rne(src[i]);
    }
}

__global__ void f8_e5m2_to_f32_kernel(uint64_t count, const uint8_t * __restrict__ src,
                                      float * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned4(src) && aligned16(dst)) {
        const uint32_t *ps = reinterpret_cast<const uint32_t *>(src);
        float4 *pd = reinterpret_cast<float4 *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
             i += uint64_t(gridDim.x) * blockDim.x) {
            const uint32_t pk = ldg_u32(&ps[i]);
            pd[i] = {f8_e5m2_to_f32(static_cast<uint8_t>(pk)),
                     f8_e5m2_to_f32(static_cast<uint8_t>(pk >> 8)),
                     f8_e5m2_to_f32(static_cast<uint8_t>(pk >> 16)),
                     f8_e5m2_to_f32(static_cast<uint8_t>(pk >> 24))};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            dst[i] = f8_e5m2_to_f32(src[i]);
        }
        return;
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f8_e5m2_to_f32(src[i]);
    }
}

__global__ void cast_int32_int64_kernel(bool i32_to_i64, uint64_t count,
                                        const void * __restrict__ src, void * __restrict__ dst) {
    if (i32_to_i64) {
        const int32_t *ps = static_cast<const int32_t *>(src);
        int64_t *pd = static_cast<int64_t *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            pd[i] = static_cast<int64_t>(ps[i]);
        }
    } else {
        const int64_t *ps = static_cast<const int64_t *>(src);
        int32_t *pd = static_cast<int32_t *>(dst);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            pd[i] = static_cast<int32_t>(ps[i]);
        }
    }
}

__global__ void cast_scalar_kernel(uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
                                   const void * __restrict__ src, void * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float v = load_scalar_as_f32(src, src_dtype, i);
        store_f32_as_scalar(dst, dst_dtype, i, v);
    }
}

// Exact 64-bit / high-precision scalar cast (preserves F64, I64, U64, I32, U32, I16, U16 without f32 truncation).
__global__ void cast_exact_64_kernel(uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
                                     const void * __restrict__ src, void * __restrict__ dst) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (src_dtype == HE_DTYPE_F64 || dst_dtype == HE_DTYPE_F64) {
        for (uint64_t i = tid; i < count; i += stride) {
            store_f64_as_scalar(dst, dst_dtype, i, load_scalar_as_f64(src, src_dtype, i));
        }
        return;
    }
    if (is_unsigned_int_dtype(src_dtype) && (is_unsigned_int_dtype(dst_dtype) || dst_dtype == HE_DTYPE_BOOL)) {
        for (uint64_t i = tid; i < count; i += stride) {
            store_u64_as_scalar(dst, dst_dtype, i, load_scalar_as_u64(src, src_dtype, i));
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        store_i64_as_scalar(dst, dst_dtype, i, load_scalar_as_i64(src, src_dtype, i));
    }
}

// --- Dynamic & Per-Channel FP8 Scaling Kernels (zero spills, CUDA Graph safe) ---

// Computes global absmax of `src` into `*amax_bits` (caller zero-initializes `*amax_bits`).
// Non-negative IEEE-754 float bit patterns preserve strict order under unsigned `atomicMax`.
__global__ void fp8_amax_kernel(uint32_t src_dtype, uint64_t count,
                                const void * __restrict__ src,
                                unsigned int * __restrict__ amax_bits) {
    __shared__ float scratch[scratch_size];
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    float local_max = 0.0f;
    if (src_dtype == HE_DTYPE_F32) {
        const float *pf = static_cast<const float *>(src);
        const uint64_t quads = count >> 2;
        if (quads > 0 && aligned16(pf)) {
            const float4 *p4 = reinterpret_cast<const float4 *>(pf);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 v = ldg4(&p4[i]);
                const float ax = fabsf(v.x), ay = fabsf(v.y), az = fabsf(v.z), aw = fabsf(v.w);
                if (isfinite(ax)) local_max = fmaxf(local_max, ax);
                if (isfinite(ay)) local_max = fmaxf(local_max, ay);
                if (isfinite(az)) local_max = fmaxf(local_max, az);
                if (isfinite(aw)) local_max = fmaxf(local_max, aw);
            }
            const uint64_t tail = quads << 2;
            for (uint64_t i = tail + tid; i < count; i += stride) {
                const float a = fabsf(pf[i]);
                if (isfinite(a)) local_max = fmaxf(local_max, a);
            }
        } else {
            for (uint64_t i = tid; i < count; i += stride) {
                const float a = fabsf(pf[i]);
                if (isfinite(a)) local_max = fmaxf(local_max, a);
            }
        }
    } else if (src_dtype == HE_DTYPE_F16 || src_dtype == HE_DTYPE_BF16) {
        const uint16_t *p16 = static_cast<const uint16_t *>(src);
        const bool is_bf16 = (src_dtype == HE_DTYPE_BF16);
        for (uint64_t i = tid; i < count; i += stride) {
            const float v = is_bf16 ? bf16_to_f32(p16[i]) : f16_to_f32(p16[i]);
            const float a = fabsf(v);
            if (isfinite(a)) local_max = fmaxf(local_max, a);
        }
    } else {
        for (uint64_t i = tid; i < count; i += stride) {
            const float a = fabsf(load_scalar_as_f32(src, src_dtype, i));
            if (isfinite(a)) local_max = fmaxf(local_max, a);
        }
    }
    const float blk_max = combine_block<float, true>(local_max, scratch);
    if (threadIdx.x == 0 && blk_max > 0.0f && isfinite(blk_max)) {
        atomicMax(amax_bits, static_cast<unsigned int>(float_to_bits(blk_max)));
    }
}

// Finalizes dynamic per-tensor FP8 quantize scale & cuBLASLt de-scale factor from `*amax_bits`.
__global__ void fp8_finalize_scale_kernel(const unsigned int * __restrict__ amax_bits,
                                          float fmt_max,
                                          float * __restrict__ scale_out,
                                          float * __restrict__ inv_scale_out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float amax = bits_to_float(static_cast<uint32_t>(*amax_bits));
        float sc = 1.0f;
        if (amax > 0.0f && isfinite(amax)) {
            sc = fmt_max / amax;
            if (sc < 1.0e-6f) sc = 1.0e-6f;
            if (sc > 1.0e6f) sc = 1.0e6f;
        }
        *scale_out = sc;
        *inv_scale_out = 1.0f / sc;
    }
}

// Quantizes float input into FP8 (E4M3 or E5M2) multiplying by dynamic device `*scale_ptr`.
__global__ void fp8_cast_scaled_kernel(uint32_t src_dtype, uint32_t dst_fp8_dtype, uint64_t count,
                                       const void * __restrict__ src,
                                       const float * __restrict__ scale_ptr,
                                       uint8_t * __restrict__ dst) {
    const float sc = *scale_ptr;
    const bool is_e5m2 = (dst_fp8_dtype == HE_DTYPE_F8_E5M2);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    auto enc = [is_e5m2](float v) -> uint8_t {
        return is_e5m2 ? f32_to_f8_e5m2_rne(v) : f32_to_f8_e4m3_rne(v);
    };
    if (src_dtype == HE_DTYPE_F32) {
        const float *pf = static_cast<const float *>(src);
        const uint64_t quads = count >> 2;
        if (quads > 0 && aligned16(pf) && aligned4(dst)) {
            const float4 *p4 = reinterpret_cast<const float4 *>(pf);
            uint32_t *pd = reinterpret_cast<uint32_t *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 v = ldg4(&p4[i]);
                const uint32_t b0 = enc(v.x * sc);
                const uint32_t b1 = enc(v.y * sc);
                const uint32_t b2 = enc(v.z * sc);
                const uint32_t b3 = enc(v.w * sc);
                pd[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            const uint64_t tail = quads << 2;
            for (uint64_t i = tail + tid; i < count; i += stride) dst[i] = enc(pf[i] * sc);
            return;
        }
        for (uint64_t i = tid; i < count; i += stride) dst[i] = enc(pf[i] * sc);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        dst[i] = enc(load_scalar_as_f32(src, src_dtype, i) * sc);
    }
}

// Per-channel (rowwise) FP8 quantization: computes per-row amax -> row_inv_scales[row]
// and quantizes each row using its dedicated scale factor (zero spills, 1 block per row).
__global__ void fp8_cast_per_channel_kernel(uint32_t src_dtype, uint32_t dst_fp8_dtype,
                                            uint64_t rows, uint64_t cols, float fmt_max,
                                            const void * __restrict__ src,
                                            uint8_t * __restrict__ dst,
                                            float * __restrict__ row_inv_scales) {
    __shared__ float scratch[scratch_size];
    const bool is_e5m2 = (dst_fp8_dtype == HE_DTYPE_F8_E5M2);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * cols;
        float local_max = 0.0f;
        for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float a = fabsf(load_scalar_as_f32(src, src_dtype, base + c));
            if (isfinite(a)) local_max = fmaxf(local_max, a);
        }
        const float amax = combine_block<float, true>(local_max, scratch);
        float sc = 1.0f;
        if (amax > 0.0f && isfinite(amax)) {
            sc = fmt_max / amax;
            if (sc < 1.0e-6f) sc = 1.0e-6f;
            if (sc > 1.0e6f) sc = 1.0e6f;
        }
        if (threadIdx.x == 0) row_inv_scales[row] = 1.0f / sc;
        for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = load_scalar_as_f32(src, src_dtype, base + c) * sc;
            dst[base + c] = is_e5m2 ? f32_to_f8_e5m2_rne(v) : f32_to_f8_e4m3_rne(v);
        }
    }
}

// Applies per-row and/or per-column inverse FP8 de-scales in place onto GEMM output `[rows, cols]`.
__global__ void fp8_apply_channel_scales_kernel(uint64_t rows, uint64_t cols,
                                                const float * __restrict__ row_inv_a,
                                                const float * __restrict__ col_inv_b,
                                                uint32_t out_dtype,
                                                void * __restrict__ out) {
    const uint64_t total = rows * cols;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < total; i += stride) {
        const uint64_t r = i / cols;
        const uint64_t c = i - r * cols;
        const float sa = row_inv_a ? row_inv_a[r] : 1.0f;
        const float sb = col_inv_b ? col_inv_b[c] : 1.0f;
        const float v = load_scalar_as_f32(out, out_dtype, i) * (sa * sb);
        store_f32_as_scalar(out, out_dtype, i, v);
    }
}

// Dequantizes 32-element block-quantized buffers (Q4_0, Q4_NF4, Q8_0) to any float scalar dtype.
// Warp-broadcasts each block's FP16 scale once per 32-element block on CUDA device.
__global__ void dequant_block_kernel(uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
                                     const uint8_t * __restrict__ src, void * __restrict__ dst) {
    __shared__ float sNf4[16];
    if (threadIdx.x < 16) sNf4[threadIdx.x] = nf4_dequant_nibble(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const uint64_t blk = i >> 5;
        const uint32_t lane = static_cast<uint32_t>(i & 31ULL);
        float val = 0.0f;
        if (src_dtype == HE_DTYPE_Q4_0) {
            const uint8_t *p = src + blk * 18ULL;
            const float d = f16_to_f32(load_u16_le(p));
            const uint8_t packed = p[2u + (lane & 15u)];
            const int nib = (lane < 16u ? (packed & 0x0Fu) : (packed >> 4)) - 8;
            val = static_cast<float>(nib) * d;
        } else if (src_dtype == HE_DTYPE_Q4_NF4) {
            const uint8_t *p = src + blk * 18ULL;
            const float d = f16_to_f32(load_u16_le(p));
            const uint8_t packed = p[2u + (lane >> 1)];
            const uint32_t nib = (lane & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
            val = sNf4[nib] * d;
        } else if (src_dtype == HE_DTYPE_Q8_0) {
            const uint8_t *p = src + blk * 34ULL;
            const float d = f16_to_f32(load_u16_le(p));
            val = static_cast<float>(static_cast<int8_t>(p[2u + lane])) * d;
        }
        store_f32_as_scalar(dst, dst_dtype, i, val);
    }
}

__global__ void finite_typed_kernel(uint32_t dtype, const void * __restrict__ x, uint64_t n,
                                    int *invalid) {
    bool bad = false;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = n >> 2;
    if ((dtype == HE_DTYPE_F16 || dtype == HE_DTYPE_BF16) && quads > 0 && aligned8(x)) {
        const uint64_t *ps = static_cast<const uint64_t *>(x);
        const uint16_t exp_mask = (dtype == HE_DTYPE_F16) ? 0x7C00u : 0x7F80u;
        for (uint64_t i = tid; i < quads; i += stride) {
            const uint64_t pk = ldg_u64(&ps[i]);
            const uint16_t h0 = static_cast<uint16_t>(pk);
            const uint16_t h1 = static_cast<uint16_t>(pk >> 16);
            const uint16_t h2 = static_cast<uint16_t>(pk >> 32);
            const uint16_t h3 = static_cast<uint16_t>(pk >> 48);
            if (((h0 & exp_mask) == exp_mask) || ((h1 & exp_mask) == exp_mask) ||
                ((h2 & exp_mask) == exp_mask) || ((h3 & exp_mask) == exp_mask)) {
                bad = true;
            }
        }
        const uint64_t tail = quads << 2;
        const uint16_t *p16 = static_cast<const uint16_t *>(x);
        for (uint64_t i = tail + tid; i < n; i += stride) {
            if ((p16[i] & exp_mask) == exp_mask) bad = true;
        }
    } else if ((dtype == HE_DTYPE_F8_E4M3 || dtype == HE_DTYPE_F8_E5M2) && quads > 0 && aligned4(x)) {
        const uint32_t *ps = static_cast<const uint32_t *>(x);
        const uint8_t bad_mask = (dtype == HE_DTYPE_F8_E4M3) ? 0x7Fu : 0x7Cu;
        for (uint64_t i = tid; i < quads; i += stride) {
            const uint32_t pk = ldg_u32(&ps[i]);
            const uint8_t b0 = static_cast<uint8_t>(pk);
            const uint8_t b1 = static_cast<uint8_t>(pk >> 8);
            const uint8_t b2 = static_cast<uint8_t>(pk >> 16);
            const uint8_t b3 = static_cast<uint8_t>(pk >> 24);
            if (((b0 & bad_mask) == bad_mask) || ((b1 & bad_mask) == bad_mask) ||
                ((b2 & bad_mask) == bad_mask) || ((b3 & bad_mask) == bad_mask)) {
                bad = true;
            }
        }
        const uint64_t tail = quads << 2;
        const uint8_t *p8 = static_cast<const uint8_t *>(x);
        for (uint64_t i = tail + tid; i < n; i += stride) {
            if ((p8[i] & bad_mask) == bad_mask) bad = true;
        }
    } else if (dtype == HE_DTYPE_F64) {
        const double *pd = static_cast<const double *>(x);
        for (uint64_t i = tid; i < n; i += stride) {
            if (!isfinite(pd[i])) bad = true;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            if (!isfinite(load_scalar_as_f32(x, dtype, i))) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

} // namespace heme
