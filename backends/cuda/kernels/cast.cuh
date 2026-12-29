// Native low-precision / integer / quantized dtype cast, dequant, and finiteness CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

__global__ void f16_to_f32_kernel(uint64_t count, const uint16_t * __restrict__ src,
                                  float * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f16_to_f32(src[i]);
    }
}

__global__ void bf16_to_f32_kernel(uint64_t count, const uint16_t * __restrict__ src,
                                   float * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

__global__ void f32_to_f8_e4m3_kernel(uint64_t count, const float * __restrict__ src,
                                      uint8_t * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f32_to_f8_e4m3_rne(src[i]);
    }
}

__global__ void f8_e4m3_to_f32_kernel(uint64_t count, const uint8_t * __restrict__ src,
                                      float * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f8_e4m3_to_f32(src[i]);
    }
}

__global__ void f32_to_f8_e5m2_kernel(uint64_t count, const float * __restrict__ src,
                                      uint8_t * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f32_to_f8_e5m2_rne(src[i]);
    }
}

__global__ void f8_e5m2_to_f32_kernel(uint64_t count, const uint8_t * __restrict__ src,
                                      float * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = f8_e5m2_to_f32(src[i]);
    }
}

__global__ void cast_to_f32_kernel(uint32_t src_dtype, uint64_t count,
                                   const void * __restrict__ src, float * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = load_scalar_as_f32(src, src_dtype, i);
    }
}

__global__ void cast_from_f32_kernel(uint32_t dst_dtype, uint64_t count,
                                     const float * __restrict__ src, void * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        store_f32_as_scalar(dst, dst_dtype, i, src[i]);
    }
}

__global__ void cast_int32_int64_kernel(bool i32_to_i64, uint64_t count,
                                        const void * __restrict__ src, void * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (i32_to_i64) {
            static_cast<int64_t *>(dst)[i] =
                static_cast<int64_t>(static_cast<const int32_t *>(src)[i]);
        } else {
            static_cast<int32_t *>(dst)[i] =
                static_cast<int32_t>(static_cast<const int64_t *>(src)[i]);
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
__global__ void dequant_block_kernel(uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
                                     const uint8_t * __restrict__ src, void * __restrict__ dst) {
    __shared__ float sNf4[16];
    if (threadIdx.x < 16) sNf4[threadIdx.x] = nf4_dequant_nibble(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t blk = i >> 5;
        const uint32_t lane = static_cast<uint32_t>(i & 31ULL);
        float val = 0.0f;
        if (src_dtype == HE_DTYPE_Q4_0) {
            const uint8_t *p = src + blk * 18ULL;
            const float d = f16_to_f32(load_u16_le(p));
            const uint8_t packed = p[2 + (lane & 15u)];
            const int nib = (lane < 16u ? (packed & 0x0Fu) : (packed >> 4)) - 8;
            val = static_cast<float>(nib) * d;
        } else if (src_dtype == HE_DTYPE_Q4_NF4) {
            const uint8_t *p = src + blk * 18ULL;
            const float d = f16_to_f32(load_u16_le(p));
            const uint8_t packed = p[2 + (lane >> 1)];
            const uint32_t nib = (lane & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
            val = sNf4[nib] * d;
        } else if (src_dtype == HE_DTYPE_Q8_0) {
            const uint8_t *p = src + blk * 34ULL;
            const float d = f16_to_f32(load_u16_le(p));
            val = static_cast<float>(static_cast<int8_t>(p[2 + lane])) * d;
        }
        store_f32_as_scalar(dst, dst_dtype, i, val);
    }
}

__global__ void finite_typed_kernel(uint32_t dtype, const void * __restrict__ x, uint64_t n,
                                    int *invalid) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (!isfinite(load_scalar_as_f32(x, dtype, i))) atomicExch(invalid, 1);
    }
}

} // namespace heme
