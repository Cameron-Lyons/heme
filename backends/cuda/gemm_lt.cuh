// Multi-stream cuBLASLt GEMM dispatcher supporting native FP16/BF16/FP8 device storage
// (zero per-GEMM scratch cast), FP8 (CUDA_R_8F_E4M3 / CUDA_R_8F_E5M2) on sm_89+ with clean
// fallback, Tensor Core math modes, O(1) descriptor+heuristic caching, large workspace
// tuning, residual beta=1 add, BIAS/RELU/GELU/RELU_BIAS/GELU_BIAS/BGRADA epilogues,
// and autotuned small/batched FP32 custom SGEMM competition.
#pragma once

#include "gemm.hpp"
#include "launch.cuh"
#include <cublasLt.h>
#include <unordered_map>

namespace heme {

enum LtEpilogue : uint8_t {
    LT_EPI_NONE = 0,
    LT_EPI_BIAS = 1,
    LT_EPI_RELU_BIAS = 2,
    LT_EPI_GELU_BIAS = 3,
    LT_EPI_RELU = 4,
    LT_EPI_GELU = 5,
    LT_EPI_BGRADA = 6
};

class CublasLtEngine {
    static constexpr unsigned max_streams = 4;
    static constexpr size_t ws_bytes_fallback = 4ULL * 1024 * 1024;
    static constexpr int max_algos = 16;

    struct Key {
        int m, n, k, batches;
        bool trans_a, trans_b;
        LtEpilogue epi;
        bool add_c;
        uint32_t eff_mode;
        uint32_t in_a_dtype;
        uint32_t in_b_dtype;
        uint32_t out_dtype;
        uint32_t bias_dtype;
        bool operator==(const Key &o) const {
            return m == o.m && n == o.n && k == o.k && batches == o.batches &&
                   trans_a == o.trans_a && trans_b == o.trans_b && epi == o.epi &&
                   add_c == o.add_c && eff_mode == o.eff_mode &&
                   in_a_dtype == o.in_a_dtype && in_b_dtype == o.in_b_dtype &&
                   out_dtype == o.out_dtype && bias_dtype == o.bias_dtype;
        }
    };

    struct KeyHash {
        size_t operator()(const Key &k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(static_cast<uint64_t>(k.m));
            mix(static_cast<uint64_t>(k.n));
            mix(static_cast<uint64_t>(k.k));
            mix(static_cast<uint64_t>(k.batches));
            mix((uint64_t(k.trans_a) << 0) | (uint64_t(k.trans_b) << 1) |
                (uint64_t(k.add_c) << 2) | (uint64_t(k.epi) << 4));
            mix((uint64_t(k.eff_mode) << 0) | (uint64_t(k.in_a_dtype) << 8) |
                (uint64_t(k.in_b_dtype) << 16) | (uint64_t(k.out_dtype) << 24) |
                (uint64_t(k.bias_dtype) << 32));
            return static_cast<size_t>(h);
        }
    };

    struct CachedAlgo {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        const void *last_bias = nullptr;
        const float *last_scale_a = nullptr;
        const float *last_scale_b = nullptr;
        const float *last_scale_d = nullptr;
        bool valid = false;
        bool use_custom_small = false;
    };

    cublasLtHandle_t handle = nullptr;
    void *workspaces[max_streams]{};
    size_t ws_sizes[max_streams]{};
    uint16_t *cast_a[max_streams]{};
    uint16_t *cast_b[max_streams]{};
    size_t cast_a_cap[max_streams]{};
    size_t cast_b_cap[max_streams]{};
    float *out_f32_scratch[max_streams]{};
    size_t out_f32_cap[max_streams]{};
    float *fp8_unit_scale = nullptr;
    // Per-stream dynamic FP8 amax + quantize/dequantize scale buffers (zero host sync, graph-safe!).
    unsigned int *fp8_amax_a[max_streams]{};
    unsigned int *fp8_amax_b[max_streams]{};
    float *fp8_scale_a[max_streams]{};
    float *fp8_inv_a[max_streams]{};
    float *fp8_scale_b[max_streams]{};
    float *fp8_inv_b[max_streams]{};
    float *fp8_ch_inv_a[max_streams]{};
    float *fp8_ch_inv_b[max_streams]{};
    size_t fp8_ch_a_cap[max_streams]{};
    size_t fp8_ch_b_cap[max_streams]{};
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    int cc_major = 7;
    int cc_minor = 5;
    std::unordered_map<Key, CachedAlgo, KeyHash> cache;

    bool supports_bf16() const { return cc_major >= 8; }
    bool supports_fp8() const { return cc_major > 8 || (cc_major == 8 && cc_minor >= 9); }

    uint32_t resolve_mode() const {
        if (math_mode == HE_MATH_TF32) return cc_major >= 8 ? HE_MATH_TF32 : HE_MATH_PEDANTIC_F32;
        if (math_mode == HE_MATH_BF16) return supports_bf16() ? HE_MATH_BF16 : HE_MATH_PEDANTIC_F32;
        if (math_mode == HE_MATH_FP8_E4M3 || math_mode == HE_MATH_FP8_E5M2) {
            if (supports_fp8()) return math_mode;
            return supports_bf16() ? HE_MATH_BF16 : HE_MATH_FP16;
        }
        return math_mode;
    }

    static cudaDataType_t cuda_dtype_for(uint32_t dt) {
        if (dt == HE_DTYPE_F16) return CUDA_R_16F;
        if (dt == HE_DTYPE_BF16) return CUDA_R_16BF;
        if (dt == HE_DTYPE_F8_E4M3) return CUDA_R_8F_E4M3;
        if (dt == HE_DTYPE_F8_E5M2) return CUDA_R_8F_E5M2;
        return CUDA_R_32F;
    }

    static bool is_fp8_dtype(uint32_t dt) {
        return dt == HE_DTYPE_F8_E4M3 || dt == HE_DTYPE_F8_E5M2;
    }

    static bool epi_uses_bias_ptr(LtEpilogue epi) {
        return epi == LT_EPI_BIAS || epi == LT_EPI_RELU_BIAS ||
               epi == LT_EPI_GELU_BIAS || epi == LT_EPI_BGRADA;
    }

    static bool custom_small_eligible(const Key &key) {
        if (key.trans_a || key.trans_b) return false;
        if (key.in_a_dtype != HE_DTYPE_F32 || key.in_b_dtype != HE_DTYPE_F32 ||
            key.out_dtype != HE_DTYPE_F32 || key.eff_mode != HE_MATH_PEDANTIC_F32) {
            return false;
        }
        if (key.epi != LT_EPI_NONE && key.epi != LT_EPI_BIAS &&
            key.epi != LT_EPI_RELU_BIAS && key.epi != LT_EPI_RELU) {
            return false;
        }
        if (key.epi != LT_EPI_NONE && key.epi != LT_EPI_RELU && key.bias_dtype != HE_DTYPE_F32) {
            return false;
        }
        const uint64_t mn = uint64_t(key.m) * uint64_t(key.n);
        return mn <= 256ULL * 256ULL && key.k <= 512;
    }

    static void launch_custom_small(cudaStream_t stream, const Key &key,
                                    const void *pa, const void *pb, const void *bias,
                                    const void *c_ptr, void *out) {
        const dim3 block(8, 8);
        const dim3 grid(grid_size((uint64_t(key.n) + 31ULL) / 32ULL),
                        grid_size((uint64_t(key.m) + 31ULL) / 32ULL),
                        grid_size(uint64_t(key.batches)));
        small_sgemm_32x32_kernel<<<grid, block, 0, stream>>>(
            key.m, key.n, key.k, key.batches, static_cast<uint8_t>(key.epi), key.add_c,
            static_cast<const float *>(pa), static_cast<const float *>(pb),
            static_cast<const float *>(bias), static_cast<const float *>(c_ptr),
            static_cast<float *>(out));
    }

    static cublasComputeType_t compute_type_for(const Key &key, int cc) {
        if (key.in_a_dtype == HE_DTYPE_F32 && key.in_b_dtype == HE_DTYPE_F32) {
            if (key.eff_mode == HE_MATH_TF32 && cc >= 8) return CUBLAS_COMPUTE_32F_FAST_TF32;
            return CUBLAS_COMPUTE_32F_PEDANTIC;
        }
        return CUBLAS_COMPUTE_32F;
    }

    cublasStatus_t create_descs(const Key &key, const void *bias,
                                cublasLtMatmulDesc_t &desc,
                                cublasLtMatrixLayout_t &lB,
                                cublasLtMatrixLayout_t &lA,
                                cublasLtMatrixLayout_t &lC) const {
        const cublasComputeType_t ctype = compute_type_for(key, cc_major);
        cublasStatus_t st = cublasLtMatmulDescCreate(&desc, ctype, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) return st;

        const cublasOperation_t op_b = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t op_a = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a));

        if (fp8_unit_scale) {
            if (is_fp8_dtype(key.in_a_dtype) || is_fp8_dtype(key.in_b_dtype)) {
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                               &fp8_unit_scale, sizeof(fp8_unit_scale));
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                               &fp8_unit_scale, sizeof(fp8_unit_scale));
            }
            if (is_fp8_dtype(key.out_dtype)) {
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                               &fp8_unit_scale, sizeof(fp8_unit_scale));
            }
        }

        if (key.epi != LT_EPI_NONE) {
            cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            if (key.epi == LT_EPI_RELU_BIAS) epi = CUBLASLT_EPILOGUE_RELU_BIAS;
            else if (key.epi == LT_EPI_GELU_BIAS) epi = CUBLASLT_EPILOGUE_GELU_BIAS;
            else if (key.epi == LT_EPI_RELU) epi = CUBLASLT_EPILOGUE_RELU;
            else if (key.epi == LT_EPI_GELU) epi = CUBLASLT_EPILOGUE_GELU;
            else if (key.epi == LT_EPI_BGRADA) epi = CUBLASLT_EPILOGUE_BGRADA;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            if (epi_uses_bias_ptr(key.epi)) {
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                               &bias, sizeof(bias));
                const cudaDataType_t bdt = cuda_dtype_for(key.bias_dtype);
                cublasLtMatmulDescSetAttribute(
                    desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
            }
        }

        const uint64_t b_rows = key.trans_b ? uint64_t(key.k) : uint64_t(key.n);
        const uint64_t b_cols = key.trans_b ? uint64_t(key.n) : uint64_t(key.k);
        const uint64_t a_rows = key.trans_a ? uint64_t(key.m) : uint64_t(key.k);
        const uint64_t a_cols = key.trans_a ? uint64_t(key.k) : uint64_t(key.m);

        st = cublasLtMatrixLayoutCreate(&lB, cuda_dtype_for(key.in_b_dtype),
                                        b_rows, b_cols, int64_t(b_rows));
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        st = cublasLtMatrixLayoutCreate(&lA, cuda_dtype_for(key.in_a_dtype),
                                        a_rows, a_cols, int64_t(a_rows));
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        st = cublasLtMatrixLayoutCreate(&lC, cuda_dtype_for(key.out_dtype),
                                        uint64_t(key.n), uint64_t(key.m), int64_t(key.n));
        if (st != CUBLAS_STATUS_SUCCESS) return st;

        if (key.batches > 1) {
            const int64_t sb = int64_t(key.k) * key.n;
            const int64_t sa = int64_t(key.m) * key.k;
            const int64_t sc = int64_t(key.m) * key.n;
            cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &key.batches, sizeof(int));
            cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
            cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &key.batches, sizeof(int));
            cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
            cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &key.batches, sizeof(int));
            cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
        }
        return CUBLAS_STATUS_SUCCESS;
    }

    static void destroy_descs(cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t lB,
                              cublasLtMatrixLayout_t lA, cublasLtMatrixLayout_t lC) {
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }

    void clear_cache() {
        for (auto &kv : cache) {
            destroy_descs(kv.second.desc, kv.second.lB, kv.second.lA, kv.second.lC);
        }
        cache.clear();
    }

    template <class T>
    static int grow_dev_buf(T *&ptr, size_t &cap, size_t need, bool *reallocated) {
        if (cap >= need) return HE_OK;
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (reallocated) *reallocated = true;
        HE_TRY(status(cudaMalloc(&ptr, need * sizeof(T))));
        cap = need;
        return HE_OK;
    }

    int ensure_stream_scratch(cudaStream_t stream, unsigned stream_idx,
                              size_t need_a, size_t need_b, size_t need_out_f32 = 0,
                              bool *reallocated = nullptr) {
        if (cast_a_cap[stream_idx] >= need_a && cast_b_cap[stream_idx] >= need_b &&
            out_f32_cap[stream_idx] >= need_out_f32) {
            return HE_OK;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return HE_BLAS;
        }
        HE_TRY(grow_dev_buf(cast_a[stream_idx], cast_a_cap[stream_idx], need_a, reallocated));
        HE_TRY(grow_dev_buf(cast_b[stream_idx], cast_b_cap[stream_idx], need_b, reallocated));
        return grow_dev_buf(out_f32_scratch[stream_idx], out_f32_cap[stream_idx],
                            need_out_f32, reallocated);
    }

    CachedAlgo &lookup_or_tune(const Key &key, const void *bias,
                               const void *a, const void *b, const void *c_ptr, void *out,
                               cudaStream_t stream, unsigned stream_idx) {
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;

        CachedAlgo entry{};
        const size_t ws_cap = ws_sizes[stream_idx];
        const bool desc_ok =
            create_descs(key, bias, entry.desc, entry.lB, entry.lA, entry.lC) == CUBLAS_STATUS_SUCCESS;
        entry.last_bias = bias;
        entry.last_scale_a = fp8_unit_scale;
        entry.last_scale_b = fp8_unit_scale;
        entry.last_scale_d = fp8_unit_scale;

        cublasLtMatmulPreference_t pref = nullptr;
        if (desc_ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            size_t max_ws = ws_cap;
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
            cublasLtMatmulHeuristicResult_t res[max_algos]{};
            int nres = 0;
            if (cublasLtMatmulAlgoGetHeuristic(handle, entry.desc, entry.lB, entry.lA,
                                               entry.lC, entry.lC, pref,
                                               max_algos, res, &nres) == CUBLAS_STATUS_SUCCESS &&
                nres > 0) {
                int best = 0;
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing =
                    (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                     cap_st != cudaStreamCaptureStatusNone);
                const uint64_t flops_half = uint64_t(key.batches) * key.m * key.n * key.k;
                const bool safe_out = (out != a && out != b && (!key.add_c || out != c_ptr));
                const bool try_custom = custom_small_eligible(key);
                if (!capturing && safe_out && (nres > 1 || try_custom) &&
                    flops_half <= 200ULL * 1024 * 1024 * 1024) {
                    const int to_try = nres < 6 ? nres : 6;
                    const int warmups = flops_half > 256ULL * 1024 * 1024 ? 2 : 3;
                    const int reps = flops_half > 2ULL * 1024 * 1024 * 1024 ? 3
                                     : (flops_half > 256ULL * 1024 * 1024 ? 4
                                        : (flops_half > 8ULL * 1024 * 1024 ? 6 : 8));
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                        const float alpha = 1.0f;
                        const float beta = key.add_c ? 1.0f : 0.0f;
                        const void *c_arg = key.add_c ? c_ptr : out;
                        auto time_lt = [&](int idx, float &ms_out) -> bool {
                            if (res[idx].state != CUBLAS_STATUS_SUCCESS) return false;
                            for (int w = 0; w < warmups; ++w) {
                                if (cublasLtMatmul(handle, entry.desc, &alpha, b, entry.lB,
                                                   a, entry.lA, &beta, c_arg, entry.lC,
                                                   out, entry.lC, &res[idx].algo,
                                                   workspaces[stream_idx], ws_cap, stream) !=
                                    CUBLAS_STATUS_SUCCESS) {
                                    return false;
                                }
                            }
                            cudaEventRecord(e0, stream);
                            for (int r = 0; r < reps; ++r) {
                                cublasLtMatmul(handle, entry.desc, &alpha, b, entry.lB,
                                               a, entry.lA, &beta, c_arg, entry.lC,
                                               out, entry.lC, &res[idx].algo,
                                               workspaces[stream_idx], ws_cap, stream);
                            }
                            cudaEventRecord(e1, stream);
                            return cudaEventSynchronize(e1) == cudaSuccess &&
                                   cudaEventElapsedTime(&ms_out, e0, e1) == cudaSuccess;
                        };

                        // Warm up GPU boost clocks on heuristic #0 before measuring any candidate.
                        float base_ms = 1e30f;
                        if (time_lt(0, base_ms)) {
                            float second_base = 1e30f;
                            if (time_lt(0, second_base) && second_base < base_ms) base_ms = second_base;
                        }
                        float best_ms = base_ms;
                        for (int idx = 1; idx < to_try; ++idx) {
                            float ms = 0.0f;
                            if (time_lt(idx, ms) && ms < best_ms * 0.96f) {
                                // Confirm challenger beats heuristic #0 in a back-to-back re-check.
                                float re_base = 0.0f, re_cand = 0.0f;
                                if (time_lt(0, re_base) && time_lt(idx, re_cand) &&
                                    re_cand < re_base * 0.96f && re_cand < best_ms) {
                                    best_ms = re_cand;
                                    best = idx;
                                }
                            }
                        }
                        if (try_custom) {
                            for (int w = 0; w < warmups; ++w) {
                                launch_custom_small(stream, key, a, b, bias, c_ptr, out);
                            }
                            cudaEventRecord(e0, stream);
                            for (int r = 0; r < reps; ++r) {
                                launch_custom_small(stream, key, a, b, bias, c_ptr, out);
                            }
                            cudaEventRecord(e1, stream);
                            if (cudaGetLastError() == cudaSuccess &&
                                cudaEventSynchronize(e1) == cudaSuccess) {
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess &&
                                    ms < best_ms * 0.96f) {
                                    entry.use_custom_small = true;
                                }
                            } else {
                                cudaGetLastError();
                            }
                        }
                        cudaEventDestroy(e0);
                        cudaEventDestroy(e1);
                    }
                }
                entry.algo = res[best].algo;
                entry.valid = true;
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (!entry.valid) {
            destroy_descs(entry.desc, entry.lB, entry.lA, entry.lC);
            entry.desc = nullptr;
            entry.lB = entry.lA = entry.lC = nullptr;
            if (custom_small_eligible(key)) {
                entry.use_custom_small = true;
                entry.valid = true;
            }
        }
        return cache.emplace(key, entry).first->second;
    }

    int execute_lt_direct(cudaStream_t stream, unsigned stream_idx, const Key &key,
                          const void *pa, const void *pb, const void *bias,
                          const void *c_ptr, void *out,
                          const float *scale_a_ptr = nullptr,
                          const float *scale_b_ptr = nullptr,
                          const float *scale_d_ptr = nullptr) {
        CachedAlgo &ca = lookup_or_tune(key, bias, pa, pb, c_ptr, out, stream, stream_idx);
        if (!ca.valid) return HE_BLAS;
        if (ca.use_custom_small) {
            launch_custom_small(stream, key, pa, pb, bias, c_ptr, out);
            return status(cudaGetLastError());
        }
        if (epi_uses_bias_ptr(key.epi) && bias != ca.last_bias) {
            if (cublasLtMatmulDescSetAttribute(ca.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                               &bias, sizeof(bias)) != CUBLAS_STATUS_SUCCESS) {
                return HE_BLAS;
            }
            ca.last_bias = bias;
        }
        if (is_fp8_dtype(key.in_a_dtype) || is_fp8_dtype(key.in_b_dtype)) {
            // Note: cuBLASLt computes C^T = B^T @ A^T, so cuBLASLt A_SCALE scales `pb` and B_SCALE scales `pa`!
            const float *lt_sa = scale_b_ptr ? scale_b_ptr : fp8_unit_scale;
            const float *lt_sb = scale_a_ptr ? scale_a_ptr : fp8_unit_scale;
            if (lt_sa != ca.last_scale_a) {
                if (cublasLtMatmulDescSetAttribute(ca.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                   &lt_sa, sizeof(lt_sa)) != CUBLAS_STATUS_SUCCESS) {
                    return HE_BLAS;
                }
                ca.last_scale_a = lt_sa;
            }
            if (lt_sb != ca.last_scale_b) {
                if (cublasLtMatmulDescSetAttribute(ca.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                   &lt_sb, sizeof(lt_sb)) != CUBLAS_STATUS_SUCCESS) {
                    return HE_BLAS;
                }
                ca.last_scale_b = lt_sb;
            }
        }
        if (is_fp8_dtype(key.out_dtype)) {
            const float *lt_sd = scale_d_ptr ? scale_d_ptr : fp8_unit_scale;
            if (lt_sd != ca.last_scale_d) {
                if (cublasLtMatmulDescSetAttribute(ca.desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                                   &lt_sd, sizeof(lt_sd)) != CUBLAS_STATUS_SUCCESS) {
                    return HE_BLAS;
                }
                ca.last_scale_d = lt_sd;
            }
        }
        const float alpha = 1.0f;
        const float beta = key.add_c ? 1.0f : 0.0f;
        const void *c_arg = key.add_c ? c_ptr : out;
        const cublasStatus_t rc = cublasLtMatmul(
            handle, ca.desc, &alpha, pb, ca.lB, pa, ca.lA, &beta,
            c_arg, ca.lC, out, ca.lC, &ca.algo,
            workspaces[stream_idx], ws_sizes[stream_idx], stream);
        return rc == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    }

    int alloc_workspaces() {
        const size_t want_s0 = (cc_major >= 8) ? (32ULL * 1024 * 1024) : (16ULL * 1024 * 1024);
        const size_t want_side = 8ULL * 1024 * 1024;
        for (unsigned i = 0; i < max_streams; ++i) {
            const size_t want = (i == 0) ? want_s0 : want_side;
            if (workspaces[i] && ws_sizes[i] >= want) continue;
            if (workspaces[i]) {
                cudaFree(workspaces[i]);
                workspaces[i] = nullptr;
                ws_sizes[i] = 0;
            }
            if (cudaMalloc(&workspaces[i], want) == cudaSuccess) {
                ws_sizes[i] = want;
            } else {
                cudaGetLastError();
                HE_TRY(status(cudaMalloc(&workspaces[i], ws_bytes_fallback)));
                ws_sizes[i] = ws_bytes_fallback;
            }
        }
        return HE_OK;
    }

public:
    int init() {
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return HE_BLAS;
        HE_TRY(alloc_workspaces());
        HE_TRY(status(cudaMalloc(&fp8_unit_scale, sizeof(float))));
        const float one = 1.0f;
        HE_TRY(status(cudaMemcpy(fp8_unit_scale, &one, sizeof(float), cudaMemcpyHostToDevice)));
        for (unsigned i = 0; i < max_streams; ++i) {
            HE_TRY(status(cudaMalloc(&fp8_amax_a[i], sizeof(unsigned int))));
            HE_TRY(status(cudaMalloc(&fp8_amax_b[i], sizeof(unsigned int))));
            HE_TRY(status(cudaMalloc(&fp8_scale_a[i], sizeof(float))));
            HE_TRY(status(cudaMalloc(&fp8_inv_a[i], sizeof(float))));
            HE_TRY(status(cudaMalloc(&fp8_scale_b[i], sizeof(float))));
            HE_TRY(status(cudaMalloc(&fp8_inv_b[i], sizeof(float))));
            HE_TRY(status(cudaMemcpy(fp8_scale_a[i], &one, sizeof(float), cudaMemcpyHostToDevice)));
            HE_TRY(status(cudaMemcpy(fp8_inv_a[i], &one, sizeof(float), cudaMemcpyHostToDevice)));
            HE_TRY(status(cudaMemcpy(fp8_scale_b[i], &one, sizeof(float), cudaMemcpyHostToDevice)));
            HE_TRY(status(cudaMemcpy(fp8_inv_b[i], &one, sizeof(float), cudaMemcpyHostToDevice)));
        }
        return HE_OK;
    }

    void configure(uint32_t mode, int major, int minor = 0) {
        if (math_mode != mode || cc_major != major || cc_minor != minor) {
            const bool cc_changed = (cc_major != major);
            math_mode = mode;
            cc_major = major;
            cc_minor = minor;
            clear_cache();
            if (cc_changed && handle) (void)alloc_workspaces();
        }
    }

    bool uses_low_precision_cast() const {
        const uint32_t em = resolve_mode();
        return em == HE_MATH_FP16 || em == HE_MATH_BF16 ||
               em == HE_MATH_FP8_E4M3 || em == HE_MATH_FP8_E5M2;
    }

    bool allows_approx_gelu() const {
        return resolve_mode() != HE_MATH_PEDANTIC_F32;
    }

    uint32_t effective_mode() const { return resolve_mode(); }

    bool needs_cast_scratch(size_t max_a, size_t max_b, size_t max_out = 0) const {
        if (max_a == 0 && max_b == 0 && max_out == 0) return false;
        for (unsigned i = 0; i < max_streams; ++i) {
            if (cast_a_cap[i] < max_a || cast_b_cap[i] < max_b || out_f32_cap[i] < max_out) {
                return true;
            }
        }
        return false;
    }

    int preallocate_cast_scratch(cudaStream_t stream, size_t max_a, size_t max_b,
                                 bool &reallocated, size_t max_out = 0) {
        reallocated = false;
        if (max_a == 0 && max_b == 0 && max_out == 0) return HE_OK;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return HE_OK;
        }
        for (unsigned i = 0; i < max_streams; ++i) {
            HE_TRY(ensure_stream_scratch(stream, i, max_a, max_b, max_out, &reallocated));
        }
        return HE_OK;
    }

    void destroy() {
        clear_cache();
        if (fp8_unit_scale) {
            cudaFree(fp8_unit_scale);
            fp8_unit_scale = nullptr;
        }
        for (unsigned i = 0; i < max_streams; ++i) {
            if (fp8_amax_a[i]) { cudaFree(fp8_amax_a[i]); fp8_amax_a[i] = nullptr; }
            if (fp8_amax_b[i]) { cudaFree(fp8_amax_b[i]); fp8_amax_b[i] = nullptr; }
            if (fp8_scale_a[i]) { cudaFree(fp8_scale_a[i]); fp8_scale_a[i] = nullptr; }
            if (fp8_inv_a[i]) { cudaFree(fp8_inv_a[i]); fp8_inv_a[i] = nullptr; }
            if (fp8_scale_b[i]) { cudaFree(fp8_scale_b[i]); fp8_scale_b[i] = nullptr; }
            if (fp8_inv_b[i]) { cudaFree(fp8_inv_b[i]); fp8_inv_b[i] = nullptr; }
            if (fp8_ch_inv_a[i]) { cudaFree(fp8_ch_inv_a[i]); fp8_ch_inv_a[i] = nullptr; fp8_ch_a_cap[i] = 0; }
            if (fp8_ch_inv_b[i]) { cudaFree(fp8_ch_inv_b[i]); fp8_ch_inv_b[i] = nullptr; fp8_ch_b_cap[i] = 0; }
            if (out_f32_scratch[i]) {
                cudaFree(out_f32_scratch[i]);
                out_f32_scratch[i] = nullptr;
                out_f32_cap[i] = 0;
            }
            if (cast_a[i]) {
                cudaFree(cast_a[i]);
                cast_a[i] = nullptr;
                cast_a_cap[i] = 0;
            }
            if (cast_b[i]) {
                cudaFree(cast_b[i]);
                cast_b[i] = nullptr;
                cast_b_cap[i] = 0;
            }
            if (workspaces[i]) {
                cudaFree(workspaces[i]);
                workspaces[i] = nullptr;
                ws_sizes[i] = 0;
            }
        }
        if (handle) {
            cublasLtDestroy(handle);
            handle = nullptr;
        }
    }

    // Native typed GEMM supporting F32, F16, BF16, F8_E4M3, and F8_E5M2 operands/outputs,
    // optional fused epilogues, and optional residual add (`add_c == true`, `beta = 1.0`).
    int run_gemm_typed(cudaStream_t stream, unsigned stream_idx,
                       int m, int n, int k, int batches,
                       bool trans_a, bool trans_b, LtEpilogue epi,
                       uint32_t a_dtype, uint32_t b_dtype, uint32_t out_dtype,
                       const void *a, const void *b, const void *bias, void *out,
                       const void *c_ptr = nullptr, bool add_c = false,
                       uint32_t bias_dtype = HE_DTYPE_F32) {
        if (!handle || stream_idx >= max_streams) return HE_BLAS;
        const uint32_t eff_mode = resolve_mode();
        const uint32_t eff_bdt = epi_uses_bias_ptr(epi) ? bias_dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const size_t a_elems = static_cast<size_t>(batches) * static_cast<size_t>(m) * static_cast<size_t>(k);
        const size_t b_elems = static_cast<size_t>(batches) * static_cast<size_t>(k) * static_cast<size_t>(n);
        const size_t out_elems = static_cast<size_t>(batches) * static_cast<size_t>(m) * static_cast<size_t>(n);

        // 1) Native zero-cast direct path when A and B are already in native F16 / BF16 / FP8!
        const bool native_f16 = (a_dtype == HE_DTYPE_F16 && b_dtype == HE_DTYPE_F16);
        const bool native_bf16 = (a_dtype == HE_DTYPE_BF16 && b_dtype == HE_DTYPE_BF16 && supports_bf16());
        const bool native_fp8 = (is_fp8_dtype(a_dtype) && is_fp8_dtype(b_dtype) && supports_fp8());
        if (native_f16 || native_bf16 || native_fp8) {
            const bool direct_out_ok =
                (out_dtype == HE_DTYPE_F32) ||
                (out_dtype == HE_DTYPE_F16) ||
                (out_dtype == HE_DTYPE_BF16 && supports_bf16()) ||
                (is_fp8_dtype(out_dtype) && supports_fp8() && native_fp8);
            if (direct_out_ok) {
                const Key key{m, n, k, batches, trans_a, trans_b, epi, add_c, eff_mode,
                              a_dtype, b_dtype, out_dtype, eff_bdt};
                if (execute_lt_direct(stream, stream_idx, key, a, b, bias, c_ptr, out) == HE_OK) {
                    return HE_OK;
                }
            }
            if (out_dtype != HE_DTYPE_F32 && !add_c) {
                HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
                const Key key{m, n, k, batches, trans_a, trans_b, epi, false, eff_mode,
                              a_dtype, b_dtype, HE_DTYPE_F32, eff_bdt};
                if (execute_lt_direct(stream, stream_idx, key, a, b, bias, nullptr,
                                      out_f32_scratch[stream_idx]) == HE_OK) {
                    return launch_cast(stream, HE_DTYPE_F32, out_dtype, out_elems,
                                       out_f32_scratch[stream_idx], out);
                }
            }
        }

        // 2) Mixed/FP32 input path (or FP8 fallback on sm_75/sm_80 or unsupported FP8 shapes).
        uint32_t target_in_dt = HE_DTYPE_F32;
        if (a_dtype == HE_DTYPE_F32 && b_dtype == HE_DTYPE_F32) {
            if (eff_mode == HE_MATH_FP16) target_in_dt = HE_DTYPE_F16;
            else if (eff_mode == HE_MATH_BF16) target_in_dt = HE_DTYPE_BF16;
            else if (eff_mode == HE_MATH_FP8_E4M3) target_in_dt = HE_DTYPE_F8_E4M3;
            else if (eff_mode == HE_MATH_FP8_E5M2) target_in_dt = HE_DTYPE_F8_E5M2;
        } else {
            target_in_dt = HE_DTYPE_F16;
        }

        const void *pa = a;
        const void *pb = b;
        const float *dyn_inv_a = nullptr;
        const float *dyn_inv_b = nullptr;
        bool use_per_channel_fp8 = false;
        if (a_dtype != target_in_dt || b_dtype != target_in_dt) {
            const size_t need_a = (a_dtype != target_in_dt)
                ? (target_in_dt == HE_DTYPE_F32 ? a_elems * 2 : a_elems) : 0;
            const size_t need_b = (b_dtype != target_in_dt)
                ? (target_in_dt == HE_DTYPE_F32 ? b_elems * 2 : b_elems) : 0;
            HE_TRY(ensure_stream_scratch(stream, stream_idx, need_a, need_b));
            if (is_fp8_dtype(target_in_dt)) {
                // Per-channel (rowwise A & colwise B) scaling for unbatched, untransposed linear GEMMs
                // without fused bias/residual epilogues; dynamic per-tensor amax scaling otherwise!
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                        cap_st != cudaStreamCaptureStatusNone);
                const bool can_pc = (batches == 1 && !trans_a && trans_b &&
                                     epi == LT_EPI_NONE && !add_c &&
                                     a_dtype != target_in_dt && b_dtype != target_in_dt &&
                                     (!capturing || (fp8_ch_a_cap[stream_idx] >= static_cast<size_t>(m) &&
                                                     fp8_ch_b_cap[stream_idx] >= static_cast<size_t>(n))));
                if (can_pc) {
                    HE_TRY(grow_dev_buf(fp8_ch_inv_a[stream_idx], fp8_ch_a_cap[stream_idx],
                                        static_cast<size_t>(m), nullptr));
                    HE_TRY(grow_dev_buf(fp8_ch_inv_b[stream_idx], fp8_ch_b_cap[stream_idx],
                                        static_cast<size_t>(n), nullptr));
                    HE_TRY(launch_fp8_per_channel_quant(
                        stream, a_dtype, target_in_dt, uint64_t(m), uint64_t(k),
                        a, reinterpret_cast<uint8_t *>(cast_a[stream_idx]), fp8_ch_inv_a[stream_idx]));
                    HE_TRY(launch_fp8_per_channel_quant(
                        stream, b_dtype, target_in_dt, uint64_t(n), uint64_t(k),
                        b, reinterpret_cast<uint8_t *>(cast_b[stream_idx]), fp8_ch_inv_b[stream_idx]));
                    pa = cast_a[stream_idx];
                    pb = cast_b[stream_idx];
                    use_per_channel_fp8 = true;
                } else {
                    if (a_dtype != target_in_dt) {
                        HE_TRY(launch_fp8_dynamic_quant(
                            stream, a_dtype, target_in_dt, a_elems, a,
                            reinterpret_cast<uint8_t *>(cast_a[stream_idx]),
                            fp8_amax_a[stream_idx], fp8_scale_a[stream_idx], fp8_inv_a[stream_idx]));
                        pa = cast_a[stream_idx];
                        dyn_inv_a = fp8_inv_a[stream_idx];
                    }
                    if (b_dtype != target_in_dt) {
                        HE_TRY(launch_fp8_dynamic_quant(
                            stream, b_dtype, target_in_dt, b_elems, b,
                            reinterpret_cast<uint8_t *>(cast_b[stream_idx]),
                            fp8_amax_b[stream_idx], fp8_scale_b[stream_idx], fp8_inv_b[stream_idx]));
                        pb = cast_b[stream_idx];
                        dyn_inv_b = fp8_inv_b[stream_idx];
                    }
                }
            } else {
                if (a_dtype != target_in_dt) {
                    HE_TRY(launch_cast(stream, a_dtype, target_in_dt, a_elems, a, cast_a[stream_idx]));
                    pa = cast_a[stream_idx];
                }
                if (b_dtype != target_in_dt) {
                    HE_TRY(launch_cast(stream, b_dtype, target_in_dt, b_elems, b, cast_b[stream_idx]));
                    pb = cast_b[stream_idx];
                }
            }
        }

        void *lt_out = out;
        uint32_t lt_out_dt = out_dtype;
        const bool direct_step2_out_ok =
            (out_dtype == HE_DTYPE_F32) ||
            (target_in_dt != HE_DTYPE_F32 &&
             (out_dtype == HE_DTYPE_F16 || (out_dtype == HE_DTYPE_BF16 && supports_bf16())));
        if (!direct_step2_out_ok) {
            if (add_c) return HE_BLAS;
            HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
            lt_out = out_f32_scratch[stream_idx];
            lt_out_dt = HE_DTYPE_F32;
        }

        const Key key{m, n, k, batches, trans_a, trans_b, epi, add_c, eff_mode,
                      target_in_dt, target_in_dt, lt_out_dt, eff_bdt};
        int rc = execute_lt_direct(stream, stream_idx, key, pa, pb, bias, c_ptr, lt_out,
                                   dyn_inv_a, dyn_inv_b, nullptr);
        if (rc != HE_OK && lt_out_dt != HE_DTYPE_F32 && !add_c) {
            HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
            lt_out = out_f32_scratch[stream_idx];
            lt_out_dt = HE_DTYPE_F32;
            const Key f32_key{m, n, k, batches, trans_a, trans_b, epi, false, eff_mode,
                              target_in_dt, target_in_dt, HE_DTYPE_F32, eff_bdt};
            rc = execute_lt_direct(stream, stream_idx, f32_key, pa, pb, bias, nullptr, lt_out,
                                   dyn_inv_a, dyn_inv_b, nullptr);
        }
        if (rc == HE_OK && use_per_channel_fp8) {
            HE_TRY(launch_fp8_apply_channel_scales(
                stream, uint64_t(m), uint64_t(n),
                fp8_ch_inv_a[stream_idx], fp8_ch_inv_b[stream_idx], lt_out_dt, lt_out));
        }
        if (rc != HE_OK && is_fp8_dtype(target_in_dt)) {
            use_per_channel_fp8 = false;
            HE_TRY(ensure_stream_scratch(stream, stream_idx, a_elems, b_elems));
            HE_TRY(launch_cast(stream, a_dtype, HE_DTYPE_F16, a_elems, a, cast_a[stream_idx]));
            HE_TRY(launch_cast(stream, b_dtype, HE_DTYPE_F16, b_elems, b, cast_b[stream_idx]));
            const Key fb_key{m, n, k, batches, trans_a, trans_b, epi, add_c, HE_MATH_FP16,
                             HE_DTYPE_F16, HE_DTYPE_F16, lt_out_dt, eff_bdt};
            rc = execute_lt_direct(stream, stream_idx, fb_key,
                                   cast_a[stream_idx], cast_b[stream_idx], bias, c_ptr, lt_out);
            if (rc != HE_OK && lt_out_dt != HE_DTYPE_F32 && !add_c) {
                HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
                lt_out = out_f32_scratch[stream_idx];
                lt_out_dt = HE_DTYPE_F32;
                const Key fb_f32{m, n, k, batches, trans_a, trans_b, epi, false, HE_MATH_FP16,
                                 HE_DTYPE_F16, HE_DTYPE_F16, HE_DTYPE_F32, eff_bdt};
                rc = execute_lt_direct(stream, stream_idx, fb_f32,
                                       cast_a[stream_idx], cast_b[stream_idx], bias, nullptr, lt_out);
            }
        }
        if (rc != HE_OK) return rc;
        if (lt_out != out) {
            return launch_cast(stream, HE_DTYPE_F32, out_dtype, out_elems, lt_out, out);
        }
        return HE_OK;
    }

    int run_gemm(cudaStream_t stream, unsigned stream_idx,
                 int m, int n, int k, int batches,
                 bool trans_a, bool trans_b, LtEpilogue epi,
                 const float *a, const float *b, const float *bias, float *out,
                 const float *c_ptr = nullptr, bool add_c = false) {
        return run_gemm_typed(stream, stream_idx, m, n, k, batches, trans_a, trans_b, epi,
                              HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                              a, b, bias, out, c_ptr, add_c, HE_DTYPE_F32);
    }

    bool supports_gemm_typed(int m, int n, int k, int batches, bool trans_a, bool trans_b,
                             LtEpilogue epi, const void *bias,
                             uint32_t a_dtype, uint32_t b_dtype, uint32_t out_dtype,
                             bool add_c = false, uint32_t bias_dtype = HE_DTYPE_F32) {
        if (!handle) return false;
        const uint32_t eff_mode = resolve_mode();
        const uint32_t eff_bdt = epi_uses_bias_ptr(epi) ? bias_dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        uint32_t in_a = a_dtype, in_b = b_dtype;
        if (a_dtype == HE_DTYPE_F32 && b_dtype == HE_DTYPE_F32) {
            if (eff_mode == HE_MATH_FP16) { in_a = in_b = HE_DTYPE_F16; }
            else if (eff_mode == HE_MATH_BF16) { in_a = in_b = HE_DTYPE_BF16; }
            else if (eff_mode == HE_MATH_FP8_E4M3) { in_a = in_b = HE_DTYPE_F8_E4M3; }
            else if (eff_mode == HE_MATH_FP8_E5M2) { in_a = in_b = HE_DTYPE_F8_E5M2; }
        } else if (a_dtype != b_dtype || (a_dtype == HE_DTYPE_BF16 && !supports_bf16()) ||
                   (is_fp8_dtype(a_dtype) && !supports_fp8())) {
            in_a = in_b = HE_DTYPE_F16;
        }
        const Key key{m, n, k, batches, trans_a, trans_b, epi, add_c, eff_mode,
                      in_a, in_b, out_dtype, eff_bdt};
        auto it = cache.find(key);
        if (it != cache.end()) return it->second.valid;
        if (custom_small_eligible(key)) return true;

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        if (create_descs(key, bias, desc, lB, lA, lC) != CUBLAS_STATUS_SUCCESS) {
            destroy_descs(desc, lB, lA, lC);
            return false;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        bool ok = false;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            size_t max_ws = ws_sizes[0] ? ws_sizes[0] : ws_bytes_fallback;
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
            cublasLtMatmulHeuristicResult_t res{};
            int nres = 0;
            ok = (cublasLtMatmulAlgoGetHeuristic(handle, desc, lB, lA, lC, lC, pref,
                                                 1, &res, &nres) == CUBLAS_STATUS_SUCCESS &&
                  nres > 0 && res.state == CUBLAS_STATUS_SUCCESS);
            cublasLtMatmulPreferenceDestroy(pref);
        }
        destroy_descs(desc, lB, lA, lC);
        return ok;
    }

    bool supports_gemm(int m, int n, int k, int batches, bool trans_a, bool trans_b,
                       LtEpilogue epi, const float *bias, bool add_c = false) {
        return supports_gemm_typed(m, n, k, batches, trans_a, trans_b, epi, bias,
                                   HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, add_c, HE_DTYPE_F32);
    }

    bool supports_epilogue(int m, int n, int k, bool trans_a, bool trans_b,
                           LtEpilogue epi, const float *bias, bool add_c = false) {
        return supports_gemm(m, n, k, 1, trans_a, trans_b, epi, bias, add_c);
    }
};

} // namespace heme
