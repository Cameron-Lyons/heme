// Batch layout classification and row-major to column-major cuBLAS SGEMM dispatch.
#pragma once

#include "../common/math.hpp"
#include "../common/patterns.hpp"
#include <climits>
#ifdef __CUDACC__
#include <cublas_v2.h>
#endif

namespace heme {

// cuBLASLt only computes F32 and narrower types, so F64 and integer matmuls must not reach it.
inline bool is_exact_matmul(uint32_t a_dtype, uint32_t b_dtype, uint32_t out_dtype) {
    return is_int_dtype(out_dtype) || a_dtype == HE_DTYPE_F64 || b_dtype == HE_DTYPE_F64 ||
           out_dtype == HE_DTYPE_F64;
}

inline int matmul(cublasHandle_t blas, const HemeSpec &s, const float *a, const float *b,
                  float *out, bool trans_a = false, bool trans_b = false) {
    const int m = static_cast<int>(s.rows);
    const int n = static_cast<int>(s.cols);
    const int k = static_cast<int>(s.inner);
    const uint64_t lhs_size = s.rows * s.inner;
    const uint64_t rhs_size = s.inner * s.cols;
    const uint64_t dst_size = s.rows * s.cols;
    const uint64_t batches = s.count / dst_size;
    const float alpha = 1.0f, beta = 0.0f;
    const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int ldb = trans_b ? k : n;

    // Row-major C = op(A) op(B) becomes column-major C^T = op(B)^T op(A)^T.
    auto multiply = [&](const float *lhs, const float *rhs, float *dst, int rows) {
        const int lda = trans_a ? rows : k;
        return cublasSgemm(blas, op_b, op_a, n, rows, k, &alpha,
                           rhs, ldb, lhs, lda, &beta, dst, n) == CUBLAS_STATUS_SUCCESS
                   ? HE_OK
                   : HE_BLAS;
    };
    if (batches == 1) return multiply(a, b, out, m);

    const auto layout = batch_layout(s);
    if (layout == BatchLayout::SharedRight && !trans_a && batches <= INT_MAX / s.rows) {
        // Concatenating the rows needs no packing and avoids a zero BLAS stride.
        return multiply(a, b, out, static_cast<int>(batches * s.rows));
    }
    if (layout == BatchLayout::Paired && batches <= INT_MAX) {
        const int lda = trans_a ? m : k;
        const auto code = cublasSgemmStridedBatched(
            blas, op_b, op_a, n, m, k, &alpha,
            b, ldb, rhs_size, a, lda, lhs_size, &beta, out, n, dst_size, static_cast<int>(batches));
        return code == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    }

    // Mixed broadcasts can reset a pointer in the middle of the batch.
    for (uint64_t i = 0; i < batches; ++i) {
        const float *lhs = a + offset(s, i, s.left) * lhs_size;
        const float *rhs = b + offset(s, i, s.right) * rhs_size;
        if (multiply(lhs, rhs, out + i * dst_size, m) != HE_OK) return HE_BLAS;
    }
    return HE_OK;
}

} // namespace heme
