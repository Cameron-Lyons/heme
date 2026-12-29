#pragma once

#include "gemm.hpp"
#include "launch.cuh"
#include <cublasLt.h>
#include <vector>

namespace heme {

enum LtEpilogue : uint8_t {
    LT_EPI_NONE = 0,
    LT_EPI_BIAS = 1,
    LT_EPI_RELU_BIAS = 2
};

// Stateless cuBLASLt dispatcher with per-stream workspaces and cached heuristic autotuning.
// Uses strict CUBLAS_COMPUTE_32F_PEDANTIC for full FP32 accuracy across all shapes.
class CublasLtEngine {
    static constexpr unsigned max_streams = 4;
    static constexpr size_t ws_bytes = 4ULL * 1024 * 1024;
    static constexpr int max_algos = 12;

    struct Key {
        int m, n, k, batches;
        bool trans_a, trans_b;
        LtEpilogue epi;
        bool operator==(const Key &o) const {
            return m == o.m && n == o.n && k == o.k && batches == o.batches &&
                   trans_a == o.trans_a && trans_b == o.trans_b && epi == o.epi;
        }
    };

    struct CachedAlgo {
        Key key;
        cublasLtMatmulAlgo_t algo;
        bool valid;
    };

    cublasLtHandle_t handle = nullptr;
    void *workspaces[max_streams]{};
    std::vector<CachedAlgo> cache;

    static cublasStatus_t create_descs(const Key &key, const float *bias,
                                       cublasLtMatmulDesc_t &desc,
                                       cublasLtMatrixLayout_t &lB,
                                       cublasLtMatrixLayout_t &lA,
                                       cublasLtMatrixLayout_t &lC) {
        cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) return st;

        const cublasOperation_t op_b = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t op_a = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a));

        if (key.epi != LT_EPI_NONE) {
            const cublasLtEpilogue_t epi = key.epi == LT_EPI_RELU_BIAS
                                               ? CUBLASLT_EPILOGUE_RELU_BIAS
                                               : CUBLASLT_EPILOGUE_BIAS;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        }

        // Row-major C[m, n] = op(A)[m, k] * op(B)[k, n]
        // becomes col-major C^T[n, m] = op(B)^T[n, k] * op(A)^T[k, m].
        const uint64_t b_rows = key.trans_b ? uint64_t(key.k) : uint64_t(key.n);
        const uint64_t b_cols = key.trans_b ? uint64_t(key.n) : uint64_t(key.k);
        const uint64_t a_rows = key.trans_a ? uint64_t(key.m) : uint64_t(key.k);
        const uint64_t a_cols = key.trans_a ? uint64_t(key.k) : uint64_t(key.m);

        st = cublasLtMatrixLayoutCreate(&lB, CUDA_R_32F, b_rows, b_cols, int64_t(b_rows));
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        st = cublasLtMatrixLayoutCreate(&lA, CUDA_R_32F, a_rows, a_cols, int64_t(a_rows));
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        st = cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, uint64_t(key.n), uint64_t(key.m), int64_t(key.n));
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

    const CachedAlgo &lookup_or_tune(const Key &key, cublasLtMatmulDesc_t desc,
                                     cublasLtMatrixLayout_t lB, cublasLtMatrixLayout_t lA,
                                     cublasLtMatrixLayout_t lC,
                                     const float *a, const float *b, float *out,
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
                // Micro-benchmark top heuristic candidates once during warm-up (never during capture).
                // Skip tuning on very large GEMMs where res[0] is already optimal and tuning adds warm-up/thermal load.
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

public:
    int init() {
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return HE_BLAS;
        for (unsigned i = 0; i < max_streams; ++i) {
            HE_TRY(status(cudaMalloc(&workspaces[i], ws_bytes)));
        }
        return HE_OK;
    }

    void destroy() {
        cache.clear();
        for (unsigned i = 0; i < max_streams; ++i) {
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

    // Run a single or strided-batched GEMM (+ optional BIAS or RELU_BIAS epilogue) on `stream`.
    // Returns HE_OK on success, or non-zero if unsupported (caller may fall back).
    int run_gemm(cudaStream_t stream, unsigned stream_idx,
                 int m, int n, int k, int batches,
                 bool trans_a, bool trans_b, LtEpilogue epi,
                 const float *a, const float *b, const float *bias, float *out) {
        if (!handle || stream_idx >= max_streams) return HE_BLAS;
        const Key key{m, n, k, batches, trans_a, trans_b, epi};
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        const cublasStatus_t st = create_descs(key, bias, desc, lB, lA, lC);
        if (st != CUBLAS_STATUS_SUCCESS) {
            if (lC) cublasLtMatrixLayoutDestroy(lC);
            if (lA) cublasLtMatrixLayoutDestroy(lA);
            if (lB) cublasLtMatrixLayoutDestroy(lB);
            if (desc) cublasLtMatmulDescDestroy(desc);
            return HE_BLAS;
        }
        const CachedAlgo &ca = lookup_or_tune(key, desc, lB, lA, lC, a, b, out, stream, stream_idx);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t rc = ca.valid
            ? cublasLtMatmul(handle, desc, &alpha, b, lB, a, lA, &beta,
                             out, lC, out, lC, &ca.algo,
                             workspaces[stream_idx], ws_bytes, stream)
            : CUBLAS_STATUS_NOT_SUPPORTED;
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatmulDescDestroy(desc);
        return rc == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    }

    // Check if an epilogue mode has at least one valid heuristic on this GPU/shape.
    bool supports_epilogue(int m, int n, int k, bool trans_a, bool trans_b,
                           LtEpilogue epi, const float *bias) {
        if (!handle) return false;
        const Key key{m, n, k, 1, trans_a, trans_b, epi};
        for (const auto &e : cache) {
            if (e.key == key) return e.valid;
        }
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        if (create_descs(key, bias, desc, lB, lA, lC) != CUBLAS_STATUS_SUCCESS) {
            if (lC) cublasLtMatrixLayoutDestroy(lC);
            if (lA) cublasLtMatrixLayoutDestroy(lA);
            if (lB) cublasLtMatrixLayoutDestroy(lB);
            if (desc) cublasLtMatmulDescDestroy(desc);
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
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatmulDescDestroy(desc);
        return ok;
    }
};

} // namespace heme
