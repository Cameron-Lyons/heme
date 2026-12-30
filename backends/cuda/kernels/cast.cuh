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
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            if (!isfinite(load_scalar_as_f32(x, dtype, i))) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

} // namespace heme
