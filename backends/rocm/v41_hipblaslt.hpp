#pragma once
// Guarded hipBLASLt / rocBLASLt native FP8 & epilogue GEMM + TF32/F64 GEMM helpers for ROCm.
// Compiles cleanly across ROCm 5.x, 6.x (MI250X/MI300X FNUZ FP8 & RDNA3/4 OCP FP8), and 7.x+.

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#if defined(HEME_USE_HIPBLASLT) || __has_include(<hipblaslt/hipblaslt.h>)
#include <hipblaslt/hipblaslt.h>
#define HEME_ROCM_HAS_HIPBLASLT 1
#else
#define HEME_ROCM_HAS_HIPBLASLT 0
#endif

#include "../common/engine.hpp"
#include <cstdint>

namespace heme {
namespace rocm_dev {

enum RocmGemmEpilogue : uint32_t {
    kRocmEpiNone = 0u,
    kRocmEpiBias = 1u,
    kRocmEpiRelu = 2u,
    kRocmEpiReluBias = 3u,
    kRocmEpiGelu = 4u,
    kRocmEpiGeluBias = 5u
};

#if HEME_ROCM_HAS_HIPBLASLT
inline bool rocm_hip_dtype_fp8(uint32_t dt, hipDataType &out) {
// HIP_R_8F_E4M3 / HIP_R_8F_E5M2 are enum values (not preprocessor macros), introduced in ROCm 6.3+.
// Note: OCP E4M3FN (bias=7) / E5M2 (bias=15) MUST NOT be raw-aliased to MI300 FNUZ (bias=8) without
// rescaling; only direct OCP FP8 hardware types map 1:1 cleanly here.
#if defined(HIP_VERSION_MAJOR) && (HIP_VERSION_MAJOR > 6 || (HIP_VERSION_MAJOR == 6 && HIP_VERSION_MINOR >= 3))
    if (dt == HE_DTYPE_F8_E4M3) { out = HIP_R_8F_E4M3; return true; }
    if (dt == HE_DTYPE_F8_E5M2) { out = HIP_R_8F_E5M2; return true; }
#else
    (void)dt; (void)out;
#endif
    return false;
}

inline bool rocm_hip_dtype(uint32_t dt, hipDataType &out) {
    if (dt == HE_DTYPE_F32) { out = HIP_R_32F; return true; }
    if (dt == HE_DTYPE_F16) { out = HIP_R_16F; return true; }
    if (dt == HE_DTYPE_BF16) { out = HIP_R_16BF; return true; }
    return rocm_hip_dtype_fp8(dt, out);
}

struct HipblasLtHelper {
    hipblasLtHandle_t handle = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 0;

    int init() {
        if (handle) return HE_OK;
        if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
            handle = nullptr;
            return HE_BLAS;
        }
        workspace_bytes = 32ULL * 1024ULL * 1024ULL;
        if (hipMalloc(&workspace, workspace_bytes) != hipSuccess) {
            workspace = nullptr;
            workspace_bytes = 0;
        }
        return HE_OK;
    }

    void destroy() {
        if (workspace) { (void)hipFree(workspace); workspace = nullptr; workspace_bytes = 0; }
        if (handle) { (void)hipblasLtDestroy(handle); handle = nullptr; }
    }

    // Row-major C[m, n] = op(A)[m, k] * op(B)[k, n] (+ optional bias & ReLU/GELU epilogue)
    // mapped to col-major C^T[n, m] = op(B)^T[n, k] * op(A)^T[k, m].
    bool try_gemm(hipStream_t stream, uint32_t a_dt, uint32_t b_dt, uint32_t out_dt,
                  int64_t m, int64_t n, int64_t k, bool trans_a, bool trans_b,
                  const void *a, const void *b, void *out,
                  const void *bias = nullptr, RocmGemmEpilogue epi = kRocmEpiNone,
                  int64_t batch_count = 1, int64_t stride_a = 0, int64_t stride_b = 0,
                  int64_t stride_c = 0) {
        if (!handle && init() != HE_OK) return false;
        hipDataType ha{}, hb{}, ho{};
        if (!rocm_hip_dtype(a_dt, ha) || !rocm_hip_dtype(b_dt, hb) || !rocm_hip_dtype(out_dt, ho)) {
            return false;
        }
        hipblasLtMatmulDesc_t op_desc = nullptr;
        hipblasLtMatrixLayout_t lay_b = nullptr, lay_a = nullptr, lay_c = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;

        auto cleanup = [&]() {
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (lay_c) (void)hipblasLtMatrixLayoutDestroy(lay_c);
            if (lay_a) (void)hipblasLtMatrixLayoutDestroy(lay_a);
            if (lay_b) (void)hipblasLtMatrixLayoutDestroy(lay_b);
            if (op_desc) (void)hipblasLtMatmulDescDestroy(op_desc);
        };

        if (hipblasLtMatmulDescCreate(&op_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        const hipblasOperation_t op_b = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t op_a = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        if (hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)) != HIPBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        if (epi != kRocmEpiNone) {
            hipblasLtEpilogue_t ep = HIPBLASLT_EPILOGUE_DEFAULT;
            if (epi == kRocmEpiBias) ep = HIPBLASLT_EPILOGUE_BIAS;
            else if (epi == kRocmEpiRelu) ep = HIPBLASLT_EPILOGUE_RELU;
            else if (epi == kRocmEpiReluBias) ep = HIPBLASLT_EPILOGUE_RELU_BIAS;
            else if (epi == kRocmEpiGelu) ep = HIPBLASLT_EPILOGUE_GELU;
            else if (epi == kRocmEpiGeluBias) ep = HIPBLASLT_EPILOGUE_GELU_BIAS;
            if (hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) != HIPBLAS_STATUS_SUCCESS) {
                cleanup(); return false;
            }
            if (bias != nullptr) {
                if (hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) != HIPBLAS_STATUS_SUCCESS) {
                    cleanup(); return false;
                }
            }
        }

        const uint64_t b_rows = static_cast<uint64_t>(trans_b ? k : n);
        const uint64_t b_cols = static_cast<uint64_t>(trans_b ? n : k);
        const uint64_t a_rows = static_cast<uint64_t>(trans_a ? m : k);
        const uint64_t a_cols = static_cast<uint64_t>(trans_a ? k : m);
        if (hipblasLtMatrixLayoutCreate(&lay_b, hb, b_rows, b_cols, static_cast<int64_t>(b_rows)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&lay_a, ha, a_rows, a_cols, static_cast<int64_t>(a_rows)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&lay_c, ho, static_cast<uint64_t>(n), static_cast<uint64_t>(m), n) != HIPBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        if (batch_count > 1) {
            const int32_t bc = static_cast<int32_t>(batch_count);
            if (hipblasLtMatrixLayoutSetAttribute(lay_b, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(lay_a, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(lay_c, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(lay_b, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(lay_a, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(lay_c, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)) != HIPBLAS_STATUS_SUCCESS) {
                cleanup(); return false;
            }
        }
        if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &workspace_bytes, sizeof(workspace_bytes)) != HIPBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        hipblasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (hipblasLtMatmulAlgoGetHeuristic(handle, op_desc, lay_b, lay_a, lay_c, lay_c,
                                            pref, 1, &heur, &returned) != HIPBLAS_STATUS_SUCCESS ||
            returned <= 0) {
            cleanup(); return false;
        }
        const float alpha = 1.0f, beta = 0.0f;
        const hipblasStatus_t st = hipblasLtMatmul(
            handle, op_desc, &alpha, b, lay_b, a, lay_a, &beta,
            out, lay_c, out, lay_c, &heur.algo, workspace, workspace_bytes, stream);
        cleanup();
        return st == HIPBLAS_STATUS_SUCCESS;
    }
};
#else
struct HipblasLtHelper {
    int init() { return HE_OK; }
    void destroy() {}
    bool try_gemm(hipStream_t, uint32_t, uint32_t, uint32_t,
                  int64_t, int64_t, int64_t, bool, bool,
                  const void *, const void *, void *,
                  const void * = nullptr, RocmGemmEpilogue = kRocmEpiNone,
                  int64_t = 1, int64_t = 0, int64_t = 0, int64_t = 0) {
        return false;
    }
};
#endif

// Native TF32 rocBLAS math-mode guard (ROCm 6.0+ rocblas_math_mode).
inline void rocm_configure_tf32(rocblas_handle blas, uint32_t math_mode) {
#if defined(ROCBLAS_VERSION_MAJOR) && (ROCBLAS_VERSION_MAJOR >= 4)
    (void)rocblas_set_math_mode(blas, math_mode == HE_MATH_TF32
                                          ? rocblas_xf32_xdl_math_op
                                          : rocblas_default_math);
#else
    (void)blas; (void)math_mode;
#endif
}

} // namespace rocm_dev
} // namespace heme
