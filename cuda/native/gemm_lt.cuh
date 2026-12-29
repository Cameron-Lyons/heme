// Multi-stream cuBLASLt GEMM dispatcher with Tensor Core math modes, heuristic caching,
// reusable mixed-precision cast scratch buffers, and BIAS/RELU_BIAS epilogues.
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

// Multi-stream cuBLASLt dispatcher supporting PedanticF32, Tf32, Fp16, and Bf16 math modes.
// Default mode is CUBLAS_COMPUTE_32F_PEDANTIC for strict FP32 parity.
// BF16 and TF32 guard on compute capability >= 8.0 at runtime (falling back to FP32 on sm_75).
class CublasLtEngine {
    static constexpr unsigned max_streams = 4;
    static constexpr size_t ws_bytes = 4ULL * 1024 * 1024;
    static constexpr int max_algos = 12;

    struct Key {
        int m, n, k, batches;
        bool trans_a, trans_b;
        LtEpilogue epi;
        uint32_t eff_mode;
        bool operator==(const Key &o) const {
            return m == o.m && n == o.n && k == o.k && batches == o.batches &&
                   trans_a == o.trans_a && trans_b == o.trans_b && epi == o.epi &&
                   eff_mode == o.eff_mode;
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
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    int cc_major = 7;
    std::vector<CachedAlgo> cache;

    uint32_t resolve_mode() const {
        if (math_mode == HE_MATH_TF32) return cc_major >= 8 ? HE_MATH_TF32 : HE_MATH_PEDANTIC_F32;
        if (math_mode == HE_MATH_BF16) return cc_major >= 8 ? HE_MATH_BF16 : HE_MATH_PEDANTIC_F32;
        return math_mode;
    }

    static cublasComputeType_t compute_type_for(uint32_t eff_mode, int cc) {
        if (eff_mode == HE_MATH_TF32 && cc >= 8) return CUBLAS_COMPUTE_32F_FAST_TF32;
        if (eff_mode == HE_MATH_FP16 || eff_mode == HE_MATH_BF16) return CUBLAS_COMPUTE_32F;
        return CUBLAS_COMPUTE_32F_PEDANTIC;
    }

    static cudaDataType_t input_dtype_for(uint32_t eff_mode) {
        if (eff_mode == HE_MATH_FP16) return CUDA_R_16F;
        if (eff_mode == HE_MATH_BF16) return CUDA_R_16BF;
        return CUDA_R_32F;
    }

    static cublasStatus_t create_descs(const Key &key, int cc, const float *bias,
                                       cublasLtMatmulDesc_t &desc,
                                       cublasLtMatrixLayout_t &lB,
                                       cublasLtMatrixLayout_t &lA,
                                       cublasLtMatrixLayout_t &lC) {
        const cublasComputeType_t ctype = compute_type_for(key.eff_mode, cc);
        const cudaDataType_t in_dtype = input_dtype_for(key.eff_mode);
        cublasStatus_t st = cublasLtMatmulDescCreate(&desc, ctype, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) return st;

        const cublasOperation_t op_b = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t op_a = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a));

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

        // Row-major C[m, n] = op(A)[m, k] * op(B)[k, n]
        // becomes col-major C^T[n, m] = op(B)^T[n, k] * op(A)^T[k, m].
        const uint64_t b_rows = key.trans_b ? uint64_t(key.k) : uint64_t(key.n);
        const uint64_t b_cols = key.trans_b ? uint64_t(key.n) : uint64_t(key.k);
        const uint64_t a_rows = key.trans_a ? uint64_t(key.m) : uint64_t(key.k);
        const uint64_t a_cols = key.trans_a ? uint64_t(key.k) : uint64_t(key.m);

        st = cublasLtMatrixLayoutCreate(&lB, in_dtype, b_rows, b_cols, int64_t(b_rows));
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        st = cublasLtMatrixLayoutCreate(&lA, in_dtype, a_rows, a_cols, int64_t(a_rows));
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

    static void destroy_descs(cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t lB,
                              cublasLtMatrixLayout_t lA, cublasLtMatrixLayout_t lC) {
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }

    int ensure_stream_scratch(cudaStream_t stream, unsigned stream_idx,
                              size_t need_a, size_t need_b, bool *reallocated = nullptr) {
        if (cast_a_cap[stream_idx] >= need_a && cast_b_cap[stream_idx] >= need_b) return HE_OK;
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
        return HE_OK;
    }

    const CachedAlgo &lookup_or_tune(const Key &key, cublasLtMatmulDesc_t desc,
                                     cublasLtMatrixLayout_t lB, cublasLtMatrixLayout_t lA,
                                     cublasLtMatrixLayout_t lC,
                                     const void *a, const void *b, float *out,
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

    void configure(uint32_t mode, int cc) {
        if (math_mode != mode || cc_major != cc) {
            math_mode = mode;
            cc_major = cc;
            cache.clear();
        }
    }

    bool uses_low_precision_cast() const {
        const uint32_t em = resolve_mode();
        return em == HE_MATH_FP16 || em == HE_MATH_BF16;
    }

    bool allows_approx_gelu() const {
        return resolve_mode() != HE_MATH_PEDANTIC_F32;
    }

    bool needs_cast_scratch(size_t max_a, size_t max_b) const {
        if (!uses_low_precision_cast() || (max_a == 0 && max_b == 0)) return false;
        for (unsigned i = 0; i < max_streams; ++i) {
            if (cast_a_cap[i] < max_a || cast_b_cap[i] < max_b) return true;
        }
        return false;
    }

    // Pre-grow reusable FP16/BF16 cast scratch buffers outside CUDA Graph capture.
    int preallocate_cast_scratch(cudaStream_t stream, size_t max_a, size_t max_b,
                                 bool &reallocated) {
        reallocated = false;
        if (!uses_low_precision_cast() || (max_a == 0 && max_b == 0)) return HE_OK;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return HE_OK;
        }
        for (unsigned i = 0; i < max_streams; ++i) {
            HE_TRY(ensure_stream_scratch(stream, i, max_a, max_b, &reallocated));
        }
        return HE_OK;
    }

    void destroy() {
        cache.clear();
        for (unsigned i = 0; i < max_streams; ++i) {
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

    // Run a single or strided-batched GEMM (+ optional BIAS or RELU_BIAS epilogue) on `stream`.
    // Returns HE_OK on success, or non-zero if unsupported (caller may fall back).
    int run_gemm(cudaStream_t stream, unsigned stream_idx,
                 int m, int n, int k, int batches,
                 bool trans_a, bool trans_b, LtEpilogue epi,
                 const float *a, const float *b, const float *bias, float *out) {
        if (!handle || stream_idx >= max_streams) return HE_BLAS;
        const uint32_t eff_mode = resolve_mode();
        const void *pa = a;
        const void *pb = b;
        if (eff_mode == HE_MATH_FP16 || eff_mode == HE_MATH_BF16) {
            const size_t a_elems = static_cast<size_t>(batches) * static_cast<size_t>(m) * static_cast<size_t>(k);
            const size_t b_elems = static_cast<size_t>(batches) * static_cast<size_t>(k) * static_cast<size_t>(n);
            HE_TRY(ensure_stream_scratch(stream, stream_idx, a_elems, b_elems));
            const unsigned blocks_a = grid_size((a_elems + block_size - 1) / block_size);
            const unsigned blocks_b = grid_size((b_elems + block_size - 1) / block_size);
            if (eff_mode == HE_MATH_FP16) {
                f32_to_f16_kernel<<<blocks_a, block_size, 0, stream>>>(a_elems, a, cast_a[stream_idx]);
                f32_to_f16_kernel<<<blocks_b, block_size, 0, stream>>>(b_elems, b, cast_b[stream_idx]);
            } else {
                f32_to_bf16_kernel<<<blocks_a, block_size, 0, stream>>>(a_elems, a, cast_a[stream_idx]);
                f32_to_bf16_kernel<<<blocks_b, block_size, 0, stream>>>(b_elems, b, cast_b[stream_idx]);
            }
            HE_TRY(status(cudaGetLastError()));
            pa = cast_a[stream_idx];
            pb = cast_b[stream_idx];
        }

        const Key key{m, n, k, batches, trans_a, trans_b, epi, eff_mode};
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        const cublasStatus_t st = create_descs(key, cc_major, bias, desc, lB, lA, lC);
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

    // Check if a GEMM shape/epilogue has at least one valid heuristic on this GPU.
    bool supports_gemm(int m, int n, int k, int batches, bool trans_a, bool trans_b,
                       LtEpilogue epi, const float *bias) {
        if (!handle) return false;
        const uint32_t eff_mode = resolve_mode();
        const Key key{m, n, k, batches, trans_a, trans_b, epi, eff_mode};
        for (const auto &e : cache) {
            if (e.key == key) return e.valid;
        }
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lB = nullptr, lA = nullptr, lC = nullptr;
        if (create_descs(key, cc_major, bias, desc, lB, lA, lC) != CUBLAS_STATUS_SUCCESS) {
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

    // Check if an epilogue mode has at least one valid heuristic on this GPU/shape.
    bool supports_epilogue(int m, int n, int k, bool trans_a, bool trans_b,
                           LtEpilogue epi, const float *bias) {
        return supports_gemm(m, n, k, 1, trans_a, trans_b, epi, bias);
    }
};

} // namespace heme
