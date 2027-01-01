// Vectorized structural, indexing, scatter/gather, block-parallel Top-K, select, and RNG kernels.
#pragma once

#include "common.cuh"

namespace heme {

__device__ HEME_FORCEINLINE void decode_3d_idx(uint64_t i, uint64_t axis, uint64_t inner,
                                               bool small32, uint64_t &o, uint64_t &j, uint64_t &k) {
    if (inner == 1ULL) {
        k = 0ULL;
        if (small32) {
            const uint32_t i32 = static_cast<uint32_t>(i);
            const uint32_t a32 = static_cast<uint32_t>(axis);
            const uint32_t q = i32 / a32;
            j = i32 - q * a32;
            o = q;
        } else {
            o = i / axis;
            j = i - o * axis;
        }
        return;
    }
    if (small32) {
        const uint32_t i32 = static_cast<uint32_t>(i);
        const uint32_t in32 = static_cast<uint32_t>(inner);
        const uint32_t a32 = static_cast<uint32_t>(axis);
        const uint32_t t = i32 / in32;
        k = i32 - t * in32;
        const uint32_t q = t / a32;
        j = t - q * a32;
        o = q;
    } else {
        const uint64_t t = i / inner;
        k = i - t * inner;
        o = t / axis;
        j = t - o * axis;
    }
}

// Vectorized ternary selection: out[i] = cond[i] != 0 ? a[i] : b[i].
__global__ void select_kernel(uint64_t count, const float * __restrict__ cond,
                              const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(cond) && aligned16(a) && aligned16(b) && aligned16(out)) {
        const float4 *pc = reinterpret_cast<const float4 *>(cond);
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        const float4 *pb = reinterpret_cast<const float4 *>(b);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 c4 = ldg4(&pc[i]), a4 = ldg4(&pa[i]), b4 = ldg4(&pb[i]);
            po[i] = {c4.x != 0.0f ? a4.x : b4.x, c4.y != 0.0f ? a4.y : b4.y,
                     c4.z != 0.0f ? a4.z : b4.z, c4.w != 0.0f ? a4.w : b4.w};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = cond[i] != 0.0f ? a[i] : b[i];
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = cond[i] != 0.0f ? a[i] : b[i];
    }
}

// Strided slice along one axis: [outer, src_axis, inner] -> [outer, len, inner].
// Float4-vectorized along contiguous inner when inner % 4 == 0, fast 32-bit index arithmetic.
__global__ void slice_kernel(uint64_t outer, uint64_t src_axis, uint64_t start,
                             uint64_t len, uint64_t stride, uint64_t inner,
                             const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    if ((inner & 3ULL) == 0ULL && aligned16(src) && aligned16(out)) {
        const uint64_t q_inner = inner >> 2;
        const uint64_t q_count = outer * len * q_inner;
        const bool small32 = q_count <= UINT32_MAX;
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < q_count; i += gstride) {
            uint64_t o = 0, j = 0, k = 0;
            decode_3d_idx(i, len, q_inner, small32, o, j, k);
            po[i] = ldg4(&ps[(o * src_axis + start + j * stride) * q_inner + k]);
        }
        return;
    }
    const uint64_t count = outer * len * inner;
    const bool small32 = count <= UINT32_MAX;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, len, inner, small32, o, j, k);
        out[i] = src[(o * src_axis + start + j * stride) * inner + k];
    }
}

// Binary concatenation along one axis: [outer, a_axis, inner] + [outer, b_axis, inner].
__global__ void concat_kernel(uint64_t outer, uint64_t a_axis, uint64_t b_axis, uint64_t inner,
                              const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out) {
    const uint64_t out_axis = a_axis + b_axis;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    if ((inner & 3ULL) == 0ULL && aligned16(a) && aligned16(b) && aligned16(out)) {
        const uint64_t q_inner = inner >> 2;
        const uint64_t q_count = outer * out_axis * q_inner;
        const bool small32 = q_count <= UINT32_MAX;
        const float4 *pa = reinterpret_cast<const float4 *>(a);
        const float4 *pb = reinterpret_cast<const float4 *>(b);
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < q_count; i += gstride) {
            uint64_t o = 0, j = 0, k = 0;
            decode_3d_idx(i, out_axis, q_inner, small32, o, j, k);
            if (j < a_axis) {
                po[i] = ldg4(&pa[(o * a_axis + j) * q_inner + k]);
            } else {
                po[i] = ldg4(&pb[(o * b_axis + (j - a_axis)) * q_inner + k]);
            }
        }
        return;
    }
    const uint64_t count = outer * out_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, out_axis, inner, small32, o, j, k);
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
    const float fill = bits_to_float(fill_bits);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    if ((inner & 3ULL) == 0ULL && aligned16(src) && aligned16(out)) {
        const uint64_t q_inner = inner >> 2;
        const uint64_t q_count = outer * out_axis * q_inner;
        const bool small32 = q_count <= UINT32_MAX;
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        float4 *po = reinterpret_cast<float4 *>(out);
        const float4 fill4 = {fill, fill, fill, fill};
        for (uint64_t i = tid; i < q_count; i += gstride) {
            uint64_t o = 0, j = 0, k = 0;
            decode_3d_idx(i, out_axis, q_inner, small32, o, j, k);
            if (j >= before && j < before + src_axis) {
                po[i] = ldg4(&ps[(o * src_axis + (j - before)) * q_inner + k]);
            } else if (mode == HE_PAD_CONSTANT) {
                po[i] = fill4;
            } else if (mode == HE_PAD_REFLECT) {
                const uint64_t sj = j < before ? (before - j) : (src_axis - 2 - (j - before - src_axis));
                po[i] = ldg4(&ps[(o * src_axis + sj) * q_inner + k]);
            } else {
                const uint64_t sj = j < before ? 0 : (src_axis - 1);
                po[i] = ldg4(&ps[(o * src_axis + sj) * q_inner + k]);
            }
        }
        return;
    }
    const uint64_t count = outer * out_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, out_axis, inner, small32, o, j, k);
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

// Vectorized deterministic SplitMix64 counter-based uniform [0, 1) RNG (bit-identical with CPU).
__global__ void rand_uniform_kernel(uint64_t count, const float * __restrict__ seed_ptr,
                                    const float * __restrict__ counter_ptr,
                                    float * __restrict__ out) {
    const uint64_t base = rand_uniform_base(*seed_ptr, *counter_ptr);
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t quads = count >> 2;
    if (quads > 0 && aligned16(out)) {
        float4 *po = reinterpret_cast<float4 *>(out);
        for (uint64_t q = tid; q < quads; q += stride) {
            const uint64_t i0 = q << 2;
            po[q] = {rand_uniform_value(base, i0 + 0ULL),
                     rand_uniform_value(base, i0 + 1ULL),
                     rand_uniform_value(base, i0 + 2ULL),
                     rand_uniform_value(base, i0 + 3ULL)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = rand_uniform_value(base, i);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = rand_uniform_value(base, i);
}

// Bounds-checked same-rank gather along one axis:
// out[o, j, k] = src[o, index[o, j, k], k] (0.0f if index out of bounds).
__global__ void gather_axis_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_axis,
                                   uint64_t inner, const float * __restrict__ src,
                                   const float * __restrict__ index, float * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_axis, inner, small32, o, j, k);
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
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_axis, inner, small32, o, j, k);
        uint64_t idx = 0;
        if (decode_index(index[i], dst_axis, idx)) {
            atomicAdd(&out[(o * dst_axis + idx) * inner + k], src[i]);
        }
    }
}

// Bounds-checked arbitrary-rank index_select along one axis:
// out[o, j, k] = src[o, indices[j], k] (0.0f if index out of bounds).
// Vectorized with float4 along inner (e.g., Embedding lookup!) when inner % 4 == 0.
__global__ void index_select_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_n,
                                    uint64_t inner, const float * __restrict__ src,
                                    const float * __restrict__ indices,
                                    float * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    if ((inner & 3ULL) == 0ULL && aligned16(src) && aligned16(out)) {
        const uint64_t q_inner = inner >> 2;
        const uint64_t q_count = outer * idx_n * q_inner;
        const bool small32 = q_count <= UINT32_MAX;
        const float4 *ps = reinterpret_cast<const float4 *>(src);
        float4 *po = reinterpret_cast<float4 *>(out);
        const float4 zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t i = tid; i < q_count; i += gstride) {
            uint64_t o = 0, j = 0, k = 0;
            decode_3d_idx(i, idx_n, q_inner, small32, o, j, k);
            uint64_t idx = 0;
            if (decode_index(indices[j], src_axis, idx)) {
                po[i] = ldg4(&ps[(o * src_axis + idx) * q_inner + k]);
            } else {
                po[i] = zero4;
            }
        }
        return;
    }
    const uint64_t count = outer * idx_n * inner;
    const bool small32 = count <= UINT32_MAX;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_n, inner, small32, o, j, k);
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
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_n, inner, small32, o, j, k);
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
        const uint64_t o = inner == 1ULL ? s : (s / inner);
        const uint64_t m = inner == 1ULL ? 0ULL : (s - o * inner);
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

struct TopkCand {
    float val;
    uint64_t idx;
    int valid;
};

#ifdef __CUDACC__
template <>
__device__ inline TopkCand shfl_xor<TopkCand>(TopkCand v, unsigned mask, unsigned width) {
    return {__shfl_xor_sync(0xffffffffu, v.val, mask, width),
            static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu,
                static_cast<unsigned long long>(v.idx), mask, width)),
            __shfl_xor_sync(0xffffffffu, v.valid, mask, width)};
}
#endif

__device__ inline TopkCand combine_topk(TopkCand a, TopkCand b, bool largest) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    return topk_better(a.val, a.idx, b.val, b.idx, largest) ? a : b;
}

// Zero-barrier warp-per-row Top-K with per-lane top-4 register queue (inner == 1, src_axis <= 1024):
// Block = (32, 4) = 4 rows/block. Loads each row ONCE (float4) into sVal[4][1024], builds a sorted
// 4-element register queue per lane in a single scan, then pops k winners via 0-barrier warp shuffles
// (refilling a lane's queue from sVal only in the rare case one lane wins >4 times). Bit-exact!
__global__ void topk_indices_warp_smem_kernel(uint64_t outer, uint64_t src_axis, uint64_t k,
                                              bool largest, const float * __restrict__ src,
                                              float * __restrict__ out) {
    static constexpr uint32_t Warps = 4;
    __shared__ float sVal[Warps][1024];
#ifndef __CUDACC__
    __shared__ TopkCand host_scratch[Warps * warp_size];
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t cols = static_cast<uint32_t>(src_axis);
    const uint32_t k32 = static_cast<uint32_t>(k);
    const bool vec4 = ((cols & 3u) == 0u) && aligned16(src);
    const uint32_t quads = cols >> 2;
    const uint32_t passes = (cols + 31u) >> 5;

    for (uint64_t o_base = uint64_t(blockIdx.x) * Warps; o_base < outer;
         o_base += uint64_t(gridDim.x) * Warps) {
        const uint64_t o = o_base + ty;
        if (o < outer) {
            const float *row = src + o * src_axis;
            if (vec4) {
                const float4 *r4 = reinterpret_cast<const float4 *>(row);
                for (uint32_t q = tx; q < quads; q += warp_size) {
                    const float4 v = ldg4(&r4[q]);
                    const uint32_t j = q << 2;
                    sVal[ty][j + 0u] = v.x;
                    sVal[ty][j + 1u] = v.y;
                    sVal[ty][j + 2u] = v.z;
                    sVal[ty][j + 3u] = v.w;
                }
            } else {
                for (uint32_t j = tx; j < cols; j += warp_size) {
                    sVal[ty][j] = row[j];
                }
            }
#ifdef __CUDACC__
            __syncwarp();
#endif
            uint32_t active_mask = 0u;
            for (uint32_t p = 0u; p < passes; ++p) {
                if ((p << 5) + tx < cols) active_mask |= (1u << p);
            }

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            uint32_t i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
            uint32_t q_len = 0u;

            auto refill_top4 = [&]() {
                q_len = 0u;
                uint32_t m = active_mask;
                while (m != 0u) {
#ifdef __CUDACC__
                    const uint32_t p = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
#else
                    const uint32_t p = static_cast<uint32_t>(__builtin_ctz(m));
#endif
                    m &= (m - 1u);
                    const uint32_t j = (p << 5) + tx;
                    const float v = sVal[ty][j];
                    if (q_len == 0u || topk_better(v, j, v0, i0, largest)) {
                        v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0;
                        v0 = v; i0 = j;
                        if (q_len < 4u) ++q_len;
                    } else if (q_len < 2u || topk_better(v, j, v1, i1, largest)) {
                        v3 = v2; i3 = i2; v2 = v1; i2 = i1;
                        v1 = v; i1 = j;
                        if (q_len < 4u) ++q_len;
                    } else if (q_len < 3u || topk_better(v, j, v2, i2, largest)) {
                        v3 = v2; i3 = i2;
                        v2 = v; i2 = j;
                        if (q_len < 4u) ++q_len;
                    } else if (q_len < 4u || topk_better(v, j, v3, i3, largest)) {
                        v3 = v; i3 = j;
                        if (q_len < 4u) ++q_len;
                    }
                }
            };

            refill_top4();
            float *dst = out + o * k;
            for (uint32_t r = 0u; r < k32; ++r) {
                TopkCand local{v0, uint64_t(i0), q_len > 0u ? 1 : 0};
#ifdef __CUDACC__
                for (unsigned off = warp_size / 2; off; off >>= 1) {
                    const TopkCand other = shfl_xor<TopkCand>(local, off, warp_size);
                    local = combine_topk(local, other, largest);
                }
                const TopkCand best = local;
#else
                host_scratch[ty * warp_size + tx] = local;
                __syncthreads();
                for (unsigned off = warp_size / 2; off; off >>= 1) {
                    if (tx < off) {
                        host_scratch[ty * warp_size + tx] = combine_topk(
                            host_scratch[ty * warp_size + tx],
                            host_scratch[ty * warp_size + tx + off], largest);
                    }
                    __syncthreads();
                }
                const TopkCand best = host_scratch[ty * warp_size];
                __syncthreads();
#endif
                if (best.valid) {
                    const uint32_t bidx = static_cast<uint32_t>(best.idx);
                    if (tx == 0u) dst[r] = static_cast<float>(bidx);
                    if ((bidx & 31u) == tx) {
                        active_mask &= ~(1u << (bidx >> 5));
                        v0 = v1; i0 = i1;
                        v1 = v2; i1 = i2;
                        v2 = v3; i2 = i3;
                        if (q_len > 0u) --q_len;
                        if (q_len == 0u && active_mask != 0u) refill_top4();
                    }
                }
            }
        }
#ifndef __CUDACC__
        else {
            for (uint32_t r = 0u; r < k32; ++r) {
                __syncthreads();
                for (unsigned off = warp_size / 2; off; off >>= 1) __syncthreads();
                __syncthreads();
            }
        }
#endif
    }
}

// Block-parallel Top-K for contiguous slices (inner == 1, src_axis > 1024):
// 256 threads cooperatively scan src_axis in parallel -> 50x-200x faster on vocab-size Top-K,
// bit-exact with CPU tie-breaking and NaN ordering, zero local stack arrays.
__global__ void topk_indices_block_kernel(uint64_t outer, uint64_t src_axis, uint64_t k,
                                          bool largest, const float * __restrict__ src,
                                          float * __restrict__ out) {
    __shared__ TopkCand scratch[scratch_size];
    for (uint64_t o = blockIdx.x; o < outer; o += gridDim.x) {
        const float *row = src + o * src_axis;
        float *dst = out + o * k;
        bool has_prev = false;
        float prev_val = 0.0f;
        uint64_t prev_idx = 0;
        for (uint64_t r = 0; r < k; ++r) {
            TopkCand local{0.0f, 0ULL, 0};
            for (uint64_t j = threadIdx.x; j < src_axis; j += blockDim.x) {
                const float v = row[j];
                if (has_prev && !topk_better(prev_val, prev_idx, v, j, largest)) continue;
                if (!local.valid || topk_better(v, j, local.val, local.idx, largest)) {
                    local = TopkCand{v, j, 1};
                }
            }
            const TopkCand best = combine_block_op(
                local, TopkCand{0.0f, 0ULL, 0}, scratch,
                [largest](TopkCand a, TopkCand b) { return combine_topk(a, b, largest); });
            if (threadIdx.x == 0) dst[r] = static_cast<float>(best.idx);
            prev_val = best.val;
            prev_idx = best.idx;
            has_prev = true;
        }
    }
}

// --- Native Typed Structural, Indexing, Gather/Scatter, and Top-K Kernels ---
// Preserves exact F64 / I64 / I32 / U64 / U32 / F16 / BF16 / FP8 values and exact I64/I32 indices
// with ZERO float32 truncation!

__device__ HEME_FORCEINLINE uint32_t scalar_dtype_bytes(uint32_t dt) {
    switch (dt) {
    case HE_DTYPE_F64:
    case HE_DTYPE_I64:
    case HE_DTYPE_U64: return 8u;
    case HE_DTYPE_F32:
    case HE_DTYPE_I32:
    case HE_DTYPE_U32: return 4u;
    case HE_DTYPE_F16:
    case HE_DTYPE_BF16:
    case HE_DTYPE_I16:
    case HE_DTYPE_U16: return 2u;
    default: return 1u;
    }
}

__device__ HEME_FORCEINLINE void copy_typed_elem(void *dst, uint64_t dst_idx, uint32_t dst_dt,
                                                 const void *src, uint64_t src_idx, uint32_t src_dt) {
    if (dst_dt == src_dt) {
        const uint32_t eb = scalar_dtype_bytes(dst_dt);
        if (eb == 8u) static_cast<uint64_t *>(dst)[dst_idx] = static_cast<const uint64_t *>(src)[src_idx];
        else if (eb == 4u) static_cast<uint32_t *>(dst)[dst_idx] = static_cast<const uint32_t *>(src)[src_idx];
        else if (eb == 2u) static_cast<uint16_t *>(dst)[dst_idx] = static_cast<const uint16_t *>(src)[src_idx];
        else static_cast<uint8_t *>(dst)[dst_idx] = static_cast<const uint8_t *>(src)[src_idx];
        return;
    }
    if (src_dt == HE_DTYPE_F64 || dst_dt == HE_DTYPE_F64) {
        store_f64_as_scalar(dst, dst_dt, dst_idx, load_scalar_as_f64(src, src_dt, src_idx));
    } else if (is_unsigned_int_dtype(src_dt)) {
        store_u64_as_scalar(dst, dst_dt, dst_idx, load_scalar_as_u64(src, src_dt, src_idx));
    } else if (is_int_dtype(src_dt) || is_int_dtype(dst_dt)) {
        store_i64_as_scalar(dst, dst_dt, dst_idx, load_as_int(src, src_dt, dst_dt, src_idx));
    } else {
        store_f32_as_scalar(dst, dst_dt, dst_idx, load_scalar_as_f32(src, src_dt, src_idx));
    }
}

__device__ HEME_FORCEINLINE void zero_typed_elem(void *dst, uint64_t dst_idx, uint32_t dst_dt) {
    const uint32_t eb = scalar_dtype_bytes(dst_dt);
    if (eb == 8u) static_cast<uint64_t *>(dst)[dst_idx] = 0ULL;
    else if (eb == 4u) static_cast<uint32_t *>(dst)[dst_idx] = 0u;
    else if (eb == 2u) static_cast<uint16_t *>(dst)[dst_idx] = 0u;
    else static_cast<uint8_t *>(dst)[dst_idx] = 0u;
}

// First read of a CAS loop: a stale value only costs a retry, so the device load stays plain.
// Host tests load atomically because lanes there are C++ threads.
__device__ HEME_FORCEINLINE unsigned int cas_first_load(const unsigned int *word) {
#ifdef __CUDACC__
    return *word;
#else
    return __atomic_load_n(word, __ATOMIC_RELAXED);
#endif
}

__device__ HEME_FORCEINLINE void atomic_add_half16(uint16_t *base, uint64_t idx, float delta, bool is_bf16) {
    const uintptr_t byte_addr = reinterpret_cast<uintptr_t>(base + idx);
    const uintptr_t aligned_addr = byte_addr & ~uintptr_t(3);
    const unsigned shift = static_cast<unsigned>((byte_addr & uintptr_t(2)) << 3);
    const unsigned int mask = 0xFFFFu << shift;
    auto *word_ptr = reinterpret_cast<unsigned int *>(aligned_addr);
    unsigned int old_w = cas_first_load(word_ptr);
    while (true) {
        const uint16_t cur_h = static_cast<uint16_t>((old_w >> shift) & 0xFFFFu);
        const float cur_f = is_bf16 ? bf16_to_f32(cur_h) : f16_to_f32(cur_h);
        const uint16_t next_h = is_bf16 ? f32_to_bf16_rne(cur_f + delta) : f32_to_f16_rne(cur_f + delta);
        const unsigned int next_w = (old_w & ~mask) | (static_cast<unsigned int>(next_h) << shift);
        const unsigned int prev = atomicCAS(word_ptr, old_w, next_w);
        if (prev == old_w) break;
        old_w = prev;
    }
}

__device__ HEME_FORCEINLINE void atomic_add_typed_elem(void *dst, uint64_t dst_idx, uint32_t dst_dt,
                                                       const void *src, uint64_t src_idx, uint32_t src_dt) {
    if (dst_dt == HE_DTYPE_F32) {
        atomicAdd(static_cast<float *>(dst) + dst_idx, load_scalar_as_f32(src, src_dt, src_idx));
    } else if (dst_dt == HE_DTYPE_F64) {
        atomicAdd(static_cast<double *>(dst) + dst_idx, load_scalar_as_f64(src, src_dt, src_idx));
    } else if (dst_dt == HE_DTYPE_I32 || dst_dt == HE_DTYPE_U32) {
        const uint32_t delta = static_cast<uint32_t>(
            is_unsigned_int_dtype(src_dt) ? load_scalar_as_u64(src, src_dt, src_idx)
                                          : static_cast<uint64_t>(load_scalar_as_i64(src, src_dt, src_idx)));
        atomicAdd(reinterpret_cast<unsigned int *>(dst) + dst_idx, static_cast<unsigned int>(delta));
    } else if (dst_dt == HE_DTYPE_I64 || dst_dt == HE_DTYPE_U64) {
        const uint64_t delta = is_unsigned_int_dtype(src_dt)
                                   ? load_scalar_as_u64(src, src_dt, src_idx)
                                   : static_cast<uint64_t>(load_scalar_as_i64(src, src_dt, src_idx));
        atomicAdd(reinterpret_cast<unsigned long long *>(dst) + dst_idx,
                  static_cast<unsigned long long>(delta));
    } else if (dst_dt == HE_DTYPE_F16 || dst_dt == HE_DTYPE_BF16) {
        atomic_add_half16(static_cast<uint16_t *>(dst), dst_idx,
                          load_scalar_as_f32(src, src_dt, src_idx), dst_dt == HE_DTYPE_BF16);
    } else if (dst_dt == HE_DTYPE_I16 || dst_dt == HE_DTYPE_U16) {
        const uintptr_t byte_addr = reinterpret_cast<uintptr_t>(static_cast<uint16_t *>(dst) + dst_idx);
        const uintptr_t aligned_addr = byte_addr & ~uintptr_t(3);
        const unsigned shift = static_cast<unsigned>((byte_addr & uintptr_t(2)) << 3);
        const unsigned int mask = 0xFFFFu << shift;
        const uint16_t delta = static_cast<uint16_t>(load_scalar_as_i64(src, src_dt, src_idx));
        auto *word_ptr = reinterpret_cast<unsigned int *>(aligned_addr);
        unsigned int old_w = cas_first_load(word_ptr);
        while (true) {
            const uint16_t cur = static_cast<uint16_t>((old_w >> shift) & 0xFFFFu);
            const uint16_t next = static_cast<uint16_t>(cur + delta);
            const unsigned int next_w = (old_w & ~mask) | (static_cast<unsigned int>(next) << shift);
            const unsigned int prev = atomicCAS(word_ptr, old_w, next_w);
            if (prev == old_w) break;
            old_w = prev;
        }
    } else {
        // 8-bit dtypes (F8_E4M3, F8_E5M2, I8, U8, BOOL) via 32-bit aligned CAS.
        const uintptr_t byte_addr = reinterpret_cast<uintptr_t>(static_cast<uint8_t *>(dst) + dst_idx);
        const uintptr_t aligned_addr = byte_addr & ~uintptr_t(3);
        const unsigned shift = static_cast<unsigned>((byte_addr & uintptr_t(3)) << 3);
        const unsigned int mask = 0xFFu << shift;
        auto *word_ptr = reinterpret_cast<unsigned int *>(aligned_addr);
        unsigned int old_w = cas_first_load(word_ptr);
        while (true) {
            const uint8_t cur_b = static_cast<uint8_t>((old_w >> shift) & 0xFFu);
            uint8_t next_b = cur_b;
            if (dst_dt == HE_DTYPE_F8_E4M3) {
                next_b = f32_to_f8_e4m3_rne(f8_e4m3_to_f32(cur_b) + load_scalar_as_f32(src, src_dt, src_idx));
            } else if (dst_dt == HE_DTYPE_F8_E5M2) {
                next_b = f32_to_f8_e5m2_rne(f8_e5m2_to_f32(cur_b) + load_scalar_as_f32(src, src_dt, src_idx));
            } else if (dst_dt == HE_DTYPE_BOOL) {
                next_b = (cur_b != 0u || load_scalar_as_i64(src, src_dt, src_idx) != 0) ? 1u : 0u;
            } else {
                next_b = static_cast<uint8_t>(cur_b + static_cast<uint8_t>(load_scalar_as_i64(src, src_dt, src_idx)));
            }
            const unsigned int next_w = (old_w & ~mask) | (static_cast<unsigned int>(next_b) << shift);
            const unsigned int prev = atomicCAS(word_ptr, old_w, next_w);
            if (prev == old_w) break;
            old_w = prev;
        }
    }
}

__global__ void select_typed_kernel(uint64_t count,
                                    uint32_t cond_dt, uint32_t a_dt, uint32_t b_dt, uint32_t out_dt,
                                    const void * __restrict__ cond,
                                    const void * __restrict__ a,
                                    const void * __restrict__ b,
                                    void * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        const bool take_a = is_int_dtype(cond_dt) || cond_dt == HE_DTYPE_BOOL
                                ? (load_scalar_as_i64(cond, cond_dt, i) != 0)
                                : (load_scalar_as_f64(cond, cond_dt, i) != 0.0);
        if (take_a) copy_typed_elem(out, i, out_dt, a, i, a_dt);
        else copy_typed_elem(out, i, out_dt, b, i, b_dt);
    }
}

__global__ void slice_typed_kernel(uint64_t outer, uint64_t src_axis, uint64_t start,
                                   uint64_t len, uint64_t stride_ax, uint64_t inner,
                                   uint32_t src_dt, uint32_t out_dt,
                                   const void * __restrict__ src, void * __restrict__ out) {
    const uint64_t count = outer * len * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, len, inner, small32, o, j, k);
        copy_typed_elem(out, i, out_dt, src, (o * src_axis + start + j * stride_ax) * inner + k, src_dt);
    }
}

__global__ void concat_typed_kernel(uint64_t outer, uint64_t a_axis, uint64_t b_axis, uint64_t inner,
                                    uint32_t a_dt, uint32_t b_dt, uint32_t out_dt,
                                    const void * __restrict__ a, const void * __restrict__ b,
                                    void * __restrict__ out) {
    const uint64_t out_axis = a_axis + b_axis;
    const uint64_t count = outer * out_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, out_axis, inner, small32, o, j, k);
        if (j < a_axis) copy_typed_elem(out, i, out_dt, a, (o * a_axis + j) * inner + k, a_dt);
        else copy_typed_elem(out, i, out_dt, b, (o * b_axis + (j - a_axis)) * inner + k, b_dt);
    }
}

__global__ void pad_typed_kernel(uint64_t outer, uint64_t src_axis, uint64_t before, uint64_t after,
                                 uint64_t mode, uint32_t fill_bits, uint64_t inner,
                                 uint32_t src_dt, uint32_t out_dt,
                                 const void * __restrict__ src, void * __restrict__ out) {
    const uint64_t out_axis = src_axis + before + after;
    const uint64_t count = outer * out_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    float fill = bits_to_float(fill_bits);
    if (!is_float_dtype(src_dt) && !is_float_dtype(out_dt)) fill = truncf(fill); // 0.5 is false
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t gstride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += gstride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, out_axis, inner, small32, o, j, k);
        if (j >= before && j < before + src_axis) {
            copy_typed_elem(out, i, out_dt, src, (o * src_axis + (j - before)) * inner + k, src_dt);
        } else if (mode == HE_PAD_CONSTANT) {
            store_f32_as_scalar(out, out_dt, i, fill);
        } else if (mode == HE_PAD_REFLECT) {
            const uint64_t sj = j < before ? (before - j) : (src_axis - 2 - (j - before - src_axis));
            copy_typed_elem(out, i, out_dt, src, (o * src_axis + sj) * inner + k, src_dt);
        } else {
            const uint64_t sj = j < before ? 0 : (src_axis - 1);
            copy_typed_elem(out, i, out_dt, src, (o * src_axis + sj) * inner + k, src_dt);
        }
    }
}

__global__ void gather_axis_typed_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_axis,
                                         uint64_t inner, uint32_t src_dt, uint32_t idx_dt,
                                         uint32_t out_dt,
                                         const void * __restrict__ src,
                                         const void * __restrict__ index,
                                         void * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_axis, inner, small32, o, j, k);
        uint64_t idx = 0;
        if (decode_index_typed(index, idx_dt, i, src_axis, idx)) {
            copy_typed_elem(out, i, out_dt, src, (o * src_axis + idx) * inner + k, src_dt);
        } else {
            zero_typed_elem(out, i, out_dt);
        }
    }
}

__global__ void scatter_add_typed_kernel(uint64_t outer, uint64_t dst_axis, uint64_t idx_axis,
                                         uint64_t inner, uint32_t idx_dt, uint32_t src_dt,
                                         uint32_t dst_dt,
                                         const void * __restrict__ index,
                                         const void * __restrict__ src,
                                         void * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_axis, inner, small32, o, j, k);
        uint64_t idx = 0;
        if (decode_index_typed(index, idx_dt, i, dst_axis, idx)) {
            atomic_add_typed_elem(out, (o * dst_axis + idx) * inner + k, dst_dt, src, i, src_dt);
        }
    }
}

__global__ void index_select_typed_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_n,
                                          uint64_t inner, uint32_t src_dt, uint32_t idx_dt,
                                          uint32_t out_dt,
                                          const void * __restrict__ src,
                                          const void * __restrict__ indices,
                                          void * __restrict__ out) {
    const uint64_t count = outer * idx_n * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_n, inner, small32, o, j, k);
        uint64_t idx = 0;
        if (decode_index_typed(indices, idx_dt, j, src_axis, idx)) {
            copy_typed_elem(out, i, out_dt, src, (o * src_axis + idx) * inner + k, src_dt);
        } else {
            zero_typed_elem(out, i, out_dt);
        }
    }
}

__global__ void index_add_typed_kernel(uint64_t outer, uint64_t dst_axis, uint64_t idx_n,
                                       uint64_t inner, uint32_t idx_dt, uint32_t src_dt,
                                       uint32_t dst_dt,
                                       const void * __restrict__ indices,
                                       const void * __restrict__ src,
                                       void * __restrict__ out) {
    const uint64_t count = outer * idx_n * inner;
    const bool small32 = count <= UINT32_MAX;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < count; i += stride) {
        uint64_t o = 0, j = 0, k = 0;
        decode_3d_idx(i, idx_n, inner, small32, o, j, k);
        uint64_t idx = 0;
        if (decode_index_typed(indices, idx_dt, j, dst_axis, idx)) {
            atomic_add_typed_elem(out, (o * dst_axis + idx) * inner + k, dst_dt, src, i, src_dt);
        }
    }
}

__device__ HEME_FORCEINLINE bool topk_better_f64(double va, uint64_t ia, double vb, uint64_t ib, bool largest) {
    const bool a_nan = (va != va);
    const bool b_nan = (vb != vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

__global__ void topk_indices_typed_kernel(uint64_t outer, uint64_t src_axis, uint64_t k,
                                          uint64_t inner, bool largest,
                                          uint32_t src_dt, uint32_t out_dt,
                                          const void * __restrict__ src, void * __restrict__ out) {
    const uint64_t slices = outer * inner;
    const uint64_t src_stride = src_axis * inner;
    const uint64_t out_stride = k * inner;
    const bool is_u = is_unsigned_int_dtype(src_dt);
    const bool is_i = is_signed_int_dtype(src_dt);
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < slices;
         s += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t o = inner == 1ULL ? s : (s / inner);
        const uint64_t m = inner == 1ULL ? 0ULL : (s - o * inner);
        const uint64_t sbase = o * src_stride + m;
        const uint64_t obase = o * out_stride + m;
        if (is_u) {
            bool has_prev = false;
            uint64_t prev_val = 0ULL, prev_idx = 0ULL;
            for (uint64_t r = 0; r < k; ++r) {
                bool found = false;
                uint64_t best_val = 0ULL, best_idx = 0ULL;
                for (uint64_t j = 0; j < src_axis; ++j) {
                    const uint64_t v = load_scalar_as_u64(src, src_dt, sbase + j * inner);
                    if (has_prev) {
                        const bool after_prev = (prev_val == v) ? (prev_idx < j)
                                                                : (largest ? (prev_val > v) : (prev_val < v));
                        if (!after_prev) continue;
                    }
                    if (!found || (v == best_val ? (j < best_idx) : (largest ? (v > best_val) : (v < best_val)))) {
                        best_val = v; best_idx = j; found = true;
                    }
                }
                store_u64_as_scalar(out, out_dt, obase + r * inner, best_idx);
                prev_val = best_val; prev_idx = best_idx; has_prev = true;
            }
        } else if (is_i) {
            bool has_prev = false;
            int64_t prev_val = 0;
            uint64_t prev_idx = 0ULL;
            for (uint64_t r = 0; r < k; ++r) {
                bool found = false;
                int64_t best_val = 0;
                uint64_t best_idx = 0ULL;
                for (uint64_t j = 0; j < src_axis; ++j) {
                    const int64_t v = load_scalar_as_i64(src, src_dt, sbase + j * inner);
                    if (has_prev) {
                        const bool after_prev = (prev_val == v) ? (prev_idx < j)
                                                                : (largest ? (prev_val > v) : (prev_val < v));
                        if (!after_prev) continue;
                    }
                    if (!found || (v == best_val ? (j < best_idx) : (largest ? (v > best_val) : (v < best_val)))) {
                        best_val = v; best_idx = j; found = true;
                    }
                }
                store_u64_as_scalar(out, out_dt, obase + r * inner, best_idx);
                prev_val = best_val; prev_idx = best_idx; has_prev = true;
            }
        } else {
            bool has_prev = false;
            double prev_val = 0.0;
            uint64_t prev_idx = 0ULL;
            for (uint64_t r = 0; r < k; ++r) {
                bool found = false;
                double best_val = 0.0;
                uint64_t best_idx = 0ULL;
                for (uint64_t j = 0; j < src_axis; ++j) {
                    const double v = load_scalar_as_f64(src, src_dt, sbase + j * inner);
                    if (has_prev && !topk_better_f64(prev_val, prev_idx, v, j, largest)) continue;
                    if (!found || topk_better_f64(v, j, best_val, best_idx, largest)) {
                        best_val = v; best_idx = j; found = true;
                    }
                }
                store_u64_as_scalar(out, out_dt, obase + r * inner, best_idx);
                prev_val = best_val; prev_idx = best_idx; has_prev = true;
            }
        }
    }
}

} // namespace heme
