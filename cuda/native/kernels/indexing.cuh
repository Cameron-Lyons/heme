// Structural, indexing, scatter/gather, Top-K, ternary select, and deterministic RNG CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

// Ternary selection: out[i] = cond[i] != 0 ? a[i] : b[i].
__global__ void select_kernel(uint64_t count, const float * __restrict__ cond,
                              const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = cond[i] != 0.0f ? a[i] : b[i];
    }
}

// Strided slice along one axis: [outer, src_axis, inner] -> [outer, len, inner].
__global__ void slice_kernel(uint64_t outer, uint64_t src_axis, uint64_t start,
                             uint64_t len, uint64_t stride, uint64_t inner,
                             const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t count = outer * len * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % len;
        const uint64_t o = t / len;
        out[i] = src[(o * src_axis + start + j * stride) * inner + k];
    }
}

// Binary concatenation along one axis: [outer, a_axis, inner] + [outer, b_axis, inner].
__global__ void concat_kernel(uint64_t outer, uint64_t a_axis, uint64_t b_axis, uint64_t inner,
                              const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out) {
    const uint64_t out_axis = a_axis + b_axis;
    const uint64_t count = outer * out_axis * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % out_axis;
        const uint64_t o = t / out_axis;
        if (j < a_axis) {
            out[i] = a[(o * a_axis + j) * inner + k];
        } else {
            out[i] = b[(o * b_axis + (j - a_axis)) * inner + k];
        }
    }
}

// Single-axis padding supporting Constant, Reflect, and Replicate boundary modes.
__global__ void pad_kernel(uint64_t outer, uint64_t src_axis, uint64_t before, uint64_t after,
                           uint64_t mode, uint32_t fill_bits, uint64_t inner,
                           const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t out_axis = src_axis + before + after;
    const uint64_t count = outer * out_axis * inner;
    const float fill = bits_to_float(fill_bits);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % out_axis;
        const uint64_t o = t / out_axis;
        if (j >= before && j < before + src_axis) {
            out[i] = src[(o * src_axis + (j - before)) * inner + k];
        } else if (mode == HE_PAD_CONSTANT) {
            out[i] = fill;
        } else if (mode == HE_PAD_REFLECT) {
            const uint64_t sj = j < before ? (before - j) : (src_axis - 2 - (j - before - src_axis));
            out[i] = src[(o * src_axis + sj) * inner + k];
        } else {
            const uint64_t sj = j < before ? 0 : (src_axis - 1);
            out[i] = src[(o * src_axis + sj) * inner + k];
        }
    }
}

// Deterministic SplitMix64 counter-based uniform [0, 1) RNG (bit-identical with CPU).
__global__ void rand_uniform_kernel(uint64_t count, const float * __restrict__ seed_ptr,
                                    const float * __restrict__ counter_ptr,
                                    float * __restrict__ out) {
    const uint64_t base = rand_uniform_base(*seed_ptr, *counter_ptr);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = rand_uniform_value(base, i);
    }
}

// Bounds-checked same-rank gather along one axis:
// out[o, j, k] = src[o, index[o, j, k], k] (0.0f if index out of bounds).
__global__ void gather_axis_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_axis,
                                   uint64_t inner, const float * __restrict__ src,
                                   const float * __restrict__ index, float * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t o = t / idx_axis;
        uint64_t idx = 0;
        if (decode_index(index[i], src_axis, idx)) {
            out[i] = src[(o * src_axis + idx) * inner + k];
        } else {
            out[i] = 0.0f;
        }
    }
}

// Bounds-checked same-rank scatter-add into pre-copied destination buffer `out`:
// out[o, index[o, j, k], k] += src[o, j, k] (skips out-of-bounds indices safely).
__global__ void scatter_add_kernel(uint64_t outer, uint64_t dst_axis, uint64_t idx_axis,
                                   uint64_t inner, const float * __restrict__ index,
                                   const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t o = t / idx_axis;
        uint64_t idx = 0;
        if (decode_index(index[i], dst_axis, idx)) {
            atomicAdd(&out[(o * dst_axis + idx) * inner + k], src[i]);
        }
    }
}

// Bounds-checked arbitrary-rank index_select along one axis:
// out[o, j, k] = src[o, indices[j], k] (0.0f if index out of bounds).
__global__ void index_select_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_n,
                                    uint64_t inner, const float * __restrict__ src,
                                    const float * __restrict__ indices,
                                    float * __restrict__ out) {
    const uint64_t count = outer * idx_n * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % idx_n;
        const uint64_t o = t / idx_n;
        uint64_t idx = 0;
        if (decode_index(indices[j], src_axis, idx)) {
            out[i] = src[(o * src_axis + idx) * inner + k];
        } else {
            out[i] = 0.0f;
        }
    }
}

// Bounds-checked arbitrary-rank index_add into pre-copied destination buffer `out`:
// out[o, indices[j], k] += src[o, j, k] (skips out-of-bounds indices safely).
__global__ void index_add_kernel(uint64_t outer, uint64_t dst_axis, uint64_t idx_n,
                                 uint64_t inner, const float * __restrict__ indices,
                                 const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t count = outer * idx_n * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % idx_n;
        const uint64_t o = t / idx_n;
        uint64_t idx = 0;
        if (decode_index(indices[j], dst_axis, idx)) {
            atomicAdd(&out[(o * dst_axis + idx) * inner + k], src[i]);
        }
    }
}

// Zero-spill iterative Top-K index selection along one axis (no local stack arrays).
// Matches CPU `topk_indices_into` bit-for-bit on tie-breaking and NaN ordering.
__global__ void topk_indices_kernel(uint64_t outer, uint64_t src_axis, uint64_t k,
                                    uint64_t inner, bool largest,
                                    const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t slices = outer * inner;
    const uint64_t src_stride = src_axis * inner;
    const uint64_t out_stride = k * inner;
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < slices;
         s += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t o = s / inner;
        const uint64_t m = s % inner;
        const uint64_t sbase = o * src_stride + m;
        const uint64_t obase = o * out_stride + m;
        bool has_prev = false;
        float prev_val = 0.0f;
        uint64_t prev_idx = 0;
        for (uint64_t r = 0; r < k; ++r) {
            bool found = false;
            float best_val = 0.0f;
            uint64_t best_idx = 0;
            for (uint64_t j = 0; j < src_axis; ++j) {
                const float v = src[sbase + j * inner];
                if (has_prev && !topk_better(prev_val, prev_idx, v, j, largest)) continue;
                if (!found || topk_better(v, j, best_val, best_idx, largest)) {
                    best_val = v;
                    best_idx = j;
                    found = true;
                }
            }
            out[obase + r * inner] = static_cast<float>(best_idx);
            prev_val = best_val;
            prev_idx = best_idx;
            has_prev = true;
        }
    }
}

} // namespace heme
