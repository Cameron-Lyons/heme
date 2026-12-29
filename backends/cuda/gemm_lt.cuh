// Multi-stream cuBLASLt GEMM dispatcher supporting native FP16/BF16/FP8 device storage
// (zero per-GEMM scratch cast), FP8 (CUDA_R_8F_E4M3 / CUDA_R_8F_E5M2) on sm_89+ with clean
// fallback, Tensor Core math modes, heuristic caching, and BIAS/RELU_BIAS/GELU_BIAS epilogues.
#pragma once

#include "gemm.hpp"
#include "launch.cuh"
#include <cublasLt.h>
#include <vector>

namespace heme {

enum LtEpilogue : uint8_t {
    LT_EPI_NONE = 0,
    LT_EPI_BIAS = 1,
    LT_EPI_RELU_BIAS = 2,
    LT_EPI_GELU_BIAS = 3
};

class CublasLtEngine {
    static constexpr unsigned max_streams = 4;
    static constexpr size_t ws_bytes = 4ULL * 1024 * 1024;
    static constexpr int max_algos = 12;

    struct Key {
        int m, n, k, batches;
        bool trans_a, trans_b;
        LtEpilogue epi;
        uint32_t eff_mode;
        uint32_t in_a_dtype;
        uint32_t in_b_dtype;
        uint32_t out_dtype;
        bool operator==(const Key &o) const {
            return m == o.m && n == o.n && k == o.k && batches == o.batches &&
                   trans_a == o.trans_a && trans_b == o.trans_b && epi == o.epi &&
                   eff_mode == o.eff_mode && in_a_dtype == o.in_a_dtype &&
                   in_b_dtype == o.in_b_dtype && out_dtype == o.out_dtype;
        }
    };

    struct CachedAlgo {
        Key key;
        cublasLtMatmulAlgo_t algo;
        bool valid;
    };

    cublasLtHandle_t handle = nullptr;
    void *workspaces[max_streams]{};
    uint16_t *cast_a[max_streams]{};
    uint16_t *cast_b[max_streams]{};
    size_t cast_a_cap[max_streams]{};
    size_t cast_b_cap[max_streams]{};
    float *out_f32_scratch[max_streams]{};
    size_t out_f32_cap[max_streams]{};
    float *fp8_unit_scale = nullptr;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    int cc_major = 7;
    int cc_minor = 5;
    std::vector<CachedAlgo> cache;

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

    static cublasComputeType_t compute_type_for(const Key &key, int cc) {
        if (key.in_a_dtype == HE_DTYPE_F32 && key.in_b_dtype == HE_DTYPE_F32) {
            if (key.eff_mode == HE_MATH_TF32 && cc >= 8) return CUBLAS_COMPUTE_32F_FAST_TF32;
            return CUBLAS_COMPUTE_32F_PEDANTIC;
        }
        return CUBLAS_COMPUTE_32F;
    }

    cublasStatus_t create_descs(const Key &key, const float *bias,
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
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
            const cudaDataType_t bias_dtype = CUDA_R_32F;
            cublasLtMatmulDescSetAttribute(
                desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dtype, sizeof(bias_dtype));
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
        if (cast_a_cap[stream_idx] < need_a) {
            if (cast_a[stream_idx]) {
                cudaFree(cast_a[stream_idx]);
                cast_a[stream_idx] = nullptr;
                cast_a_cap[stream_idx] = 0;
            }
            if (reallocated) *reallocated = true;
            HE_TRY(status(cudaMalloc(&cast_a[stream_idx], need_a * sizeof(uint16_t))));
            cast_a_cap[stream_idx] = need_a;
        }
        if (cast_b_cap[stream_idx] < need_b) {
            if (cast_b[stream_idx]) {
                cudaFree(cast_b[stream_idx]);
                cast_b[stream_idx] = nullptr;
                cast_b_cap[stream_idx] = 0;
            }
            if (reallocated) *reallocated = true;
            HE_TRY(status(cudaMalloc(&cast_b[stream_idx], need_b * sizeof(uint16_t))));
            cast_b_cap[stream_idx] = need_b;
        }
        if (out_f32_cap[stream_idx] < need_out_f32) {
            if (out_f32_scratch[stream_idx]) {
                cudaFree(out_f32_scratch[stream_idx]);
                out_f32_scratch[stream_idx] = nullptr;
                out_f32_cap[stream_idx] = 0;
            }
            if (reallocated) *reallocated = true;
            HE_TRY(status(cudaMalloc(&out_f32_scratch[stream_idx], need_out_f32 * sizeof(float))));
            out_f32_cap[stream_idx] = need_out_f32;
        }
        return HE_OK;
    }

    const CachedAlgo &lookup_or_tune(const Key &key, cublasLtMatmulDesc_t desc,
                                     cublasLtMatrixLayout_t lB, cublasLtMatrixLayout_t lA,
                                     cublasLtMatrixLayout_t lC,
                                     const void *a, const void *b, void *out,
                                     cudaStream_t stream, unsigned stream_idx) {
        for (const auto &e : cache) {
            if (e.key == key) return e;
        }

        CachedAlgo entry{key, {}, false};
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            size_t max_ws = ws_bytes;
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
            cublasLtMatmulHeuristicResult_t res[max_algos]{};
            int nres = 0;
            if (cublasLtMatmulAlgoGetHeuristic(handle, desc, lB, lA, lC, lC, pref,
                                               max_algos, res, &nres) == CUBLAS_STATUS_SUCCESS &&
                nres > 0) {
                int best = 0;
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing =
                    (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                     cap_st != cudaStreamCaptureStatusNone);
                const uint64_t flops_half = uint64_t(key.batches) * key.m * key.n * key.k;
                if (!capturing && nres > 1 && flops_half <= 64ULL * 1024 * 1024) {
                    const int to_try = nres < 8 ? nres : 8;
                    const int reps = flops_half > 8ULL * 1024 * 1024 ? 4 : 8;
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
                        const float alpha = 1.0f, beta = 0.0f;
                        float best_ms = 1e30f;
                        for (int idx = 0; idx < to_try; ++idx) {
                            if (res[idx].state != CUBLAS_STATUS_SUCCESS) continue;
                            bool ok = true;
                            for (int w = 0; w < 2; ++w) {
                                if (cublasLtMatmul(handle, desc, &alpha, b, lB, a, lA, &beta,
                                                   out, lC, out, lC, &res[idx].algo,
                                                   workspaces[stream_idx], ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) continue;
                            cudaEventRecord(e0, stream);
                            for (int r = 0; r < reps; ++r) {
                                cublasLtMatmul(handle, desc, &alpha, b, lB, a, lA, &beta,
                                               out, lC, out, lC, &res[idx].algo,
                                               workspaces[stream_idx], ws_bytes, stream);
                            }
                            cudaEventRecord(e1, stream);
                            if (cudaEventSynchronize(e1) == cudaSuccess) {
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                                    best_ms = ms;
                                    best = idx;
                                }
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
        cache.push_back(entry);
        return cache.back();
    }

    int execute_lt_direct(cudaStream_t stream, unsigned stream_idx, const Key &key,
                          const void *pa, const void *pb, const float *bias, void *out) {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        const cublasStatus_t st = create_descs(key, bias, desc, lB, lA, lC);
        if (st != CUBLAS_STATUS_SUCCESS) {
            destroy_descs(desc, lB, lA, lC);
            return HE_BLAS;
        }
        const CachedAlgo &ca = lookup_or_tune(key, desc, lB, lA, lC, pa, pb, out, stream, stream_idx);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t rc = ca.valid
            ? cublasLtMatmul(handle, desc, &alpha, pb, lB, pa, lA, &beta,
                             out, lC, out, lC, &ca.algo,
                             workspaces[stream_idx], ws_bytes, stream)
            : CUBLAS_STATUS_NOT_SUPPORTED;
        destroy_descs(desc, lB, lA, lC);
        return rc == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    }

public:
    int init() {
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return HE_BLAS;
        for (unsigned i = 0; i < max_streams; ++i) {
            HE_TRY(status(cudaMalloc(&workspaces[i], ws_bytes)));
        }
        HE_TRY(status(cudaMalloc(&fp8_unit_scale, sizeof(float))));
        const float one = 1.0f;
        HE_TRY(status(cudaMemcpy(fp8_unit_scale, &one, sizeof(float), cudaMemcpyHostToDevice)));
        return HE_OK;
    }

    void configure(uint32_t mode, int major, int minor = 0) {
        if (math_mode != mode || cc_major != major || cc_minor != minor) {
            math_mode = mode;
            cc_major = major;
            cc_minor = minor;
            cache.clear();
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
        cache.clear();
        if (fp8_unit_scale) {
            cudaFree(fp8_unit_scale);
            fp8_unit_scale = nullptr;
        }
        for (unsigned i = 0; i < max_streams; ++i) {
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
            }
        }
        if (handle) {
            cublasLtDestroy(handle);
            handle = nullptr;
        }
    }

    // Native typed GEMM supporting F32, F16, BF16, F8_E4M3, and F8_E5M2 operands/outputs.
    // When inputs are already natively stored in F16/BF16/FP8 on device, bypasses f32->f16
    // scratch casts completely and executes cuBLASLt directly on the native device pointers!
    int run_gemm_typed(cudaStream_t stream, unsigned stream_idx,
                       int m, int n, int k, int batches,
                       bool trans_a, bool trans_b, LtEpilogue epi,
                       uint32_t a_dtype, uint32_t b_dtype, uint32_t out_dtype,
                       const void *a, const void *b, const float *bias, void *out) {
        if (!handle || stream_idx >= max_streams) return HE_BLAS;
        const uint32_t eff_mode = resolve_mode();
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
                const Key key{m, n, k, batches, trans_a, trans_b, epi, eff_mode,
                              a_dtype, b_dtype, out_dtype};
                if (execute_lt_direct(stream, stream_idx, key, a, b, bias, out) == HE_OK) {
                    return HE_OK;
                }
            }
            // If native output layout (e.g. FP8 output) has no heuristic, accumulate to F32 scratch & cast.
            if (out_dtype != HE_DTYPE_F32) {
                HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
                const Key key{m, n, k, batches, trans_a, trans_b, epi, eff_mode,
                              a_dtype, b_dtype, HE_DTYPE_F32};
                if (execute_lt_direct(stream, stream_idx, key, a, b, bias,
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
            // Fallback for mixed or unsupported native FP8/BF16: cast to F16 (or F32) for cuBLASLt.
            target_in_dt = HE_DTYPE_F16;
        }

        const void *pa = a;
        const void *pb = b;
        if (a_dtype != target_in_dt || b_dtype != target_in_dt) {
            // Scratch buffers are uint16_t (2 bytes/elem), large enough for both F16/BF16 and FP8.
            const size_t need_a = (a_dtype != target_in_dt)
                ? (target_in_dt == HE_DTYPE_F32 ? a_elems * 2 : a_elems) : 0;
            const size_t need_b = (b_dtype != target_in_dt)
                ? (target_in_dt == HE_DTYPE_F32 ? b_elems * 2 : b_elems) : 0;
            HE_TRY(ensure_stream_scratch(stream, stream_idx, need_a, need_b));
            if (a_dtype != target_in_dt) {
                HE_TRY(launch_cast(stream, a_dtype, target_in_dt, a_elems, a, cast_a[stream_idx]));
                pa = cast_a[stream_idx];
            }
            if (b_dtype != target_in_dt) {
                HE_TRY(launch_cast(stream, b_dtype, target_in_dt, b_elems, b, cast_b[stream_idx]));
                pb = cast_b[stream_idx];
            }
        }

        void *lt_out = out;
        uint32_t lt_out_dt = out_dtype;
        const bool direct_step2_out_ok =
            (out_dtype == HE_DTYPE_F32) ||
            (target_in_dt != HE_DTYPE_F32 &&
             (out_dtype == HE_DTYPE_F16 || (out_dtype == HE_DTYPE_BF16 && supports_bf16())));
        if (!direct_step2_out_ok) {
            HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
            lt_out = out_f32_scratch[stream_idx];
            lt_out_dt = HE_DTYPE_F32;
        }

        const Key key{m, n, k, batches, trans_a, trans_b, epi, eff_mode,
                      target_in_dt, target_in_dt, lt_out_dt};
        int rc = execute_lt_direct(stream, stream_idx, key, pa, pb, bias, lt_out);
        if (rc != HE_OK && lt_out_dt != HE_DTYPE_F32) {
            HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
            lt_out = out_f32_scratch[stream_idx];
            lt_out_dt = HE_DTYPE_F32;
            const Key f32_key{m, n, k, batches, trans_a, trans_b, epi, eff_mode,
                              target_in_dt, target_in_dt, HE_DTYPE_F32};
            rc = execute_lt_direct(stream, stream_idx, f32_key, pa, pb, bias, lt_out);
        }
        if (rc != HE_OK && is_fp8_dtype(target_in_dt)) {
            // Clean fallback from FP8 cuBLASLt (e.g. non-multiple-of-16 dims) to FP16 Tensor Cores.
            HE_TRY(ensure_stream_scratch(stream, stream_idx, a_elems, b_elems));
            HE_TRY(launch_cast(stream, a_dtype, HE_DTYPE_F16, a_elems, a, cast_a[stream_idx]));
            HE_TRY(launch_cast(stream, b_dtype, HE_DTYPE_F16, b_elems, b, cast_b[stream_idx]));
            const Key fb_key{m, n, k, batches, trans_a, trans_b, epi, HE_MATH_FP16,
                             HE_DTYPE_F16, HE_DTYPE_F16, lt_out_dt};
            rc = execute_lt_direct(stream, stream_idx, fb_key,
                                   cast_a[stream_idx], cast_b[stream_idx], bias, lt_out);
            if (rc != HE_OK && lt_out_dt != HE_DTYPE_F32) {
                HE_TRY(ensure_stream_scratch(stream, stream_idx, 0, 0, out_elems));
                lt_out = out_f32_scratch[stream_idx];
                lt_out_dt = HE_DTYPE_F32;
                const Key fb_f32{m, n, k, batches, trans_a, trans_b, epi, HE_MATH_FP16,
                                 HE_DTYPE_F16, HE_DTYPE_F16, HE_DTYPE_F32};
                rc = execute_lt_direct(stream, stream_idx, fb_f32,
                                       cast_a[stream_idx], cast_b[stream_idx], bias, lt_out);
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
                 const float *a, const float *b, const float *bias, float *out) {
        return run_gemm_typed(stream, stream_idx, m, n, k, batches, trans_a, trans_b, epi,
                              HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, a, b, bias, out);
    }

    bool supports_gemm(int m, int n, int k, int batches, bool trans_a, bool trans_b,
                       LtEpilogue epi, const float *bias) {
        if (!handle) return false;
        const uint32_t eff_mode = resolve_mode();
        uint32_t in_dt = HE_DTYPE_F32;
        if (eff_mode == HE_MATH_FP16) in_dt = HE_DTYPE_F16;
        else if (eff_mode == HE_MATH_BF16) in_dt = HE_DTYPE_BF16;
        else if (eff_mode == HE_MATH_FP8_E4M3) in_dt = HE_DTYPE_F8_E4M3;
        else if (eff_mode == HE_MATH_FP8_E5M2) in_dt = HE_DTYPE_F8_E5M2;
        const Key key{m, n, k, batches, trans_a, trans_b, epi, eff_mode, in_dt, in_dt, HE_DTYPE_F32};
        for (const auto &e : cache) {
            if (e.key == key) return e.valid;
        }
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        if (create_descs(key, bias, desc, lB, lA, lC) != CUBLAS_STATUS_SUCCESS) {
            destroy_descs(desc, lB, lA, lC);
            return false;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        bool ok = false;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            size_t max_ws = ws_bytes;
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

    bool supports_epilogue(int m, int n, int k, bool trans_a, bool trans_b,
                           LtEpilogue epi, const float *bias) {
        return supports_gemm(m, n, k, 1, trans_a, trans_b, epi, bias);
    }
};

} // namespace heme
