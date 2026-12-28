#pragma once

#include "math.hpp"
#include <climits>
#ifdef __CUDACC__
#include <cublas_v2.h>
#endif

namespace heme {

// A batch can advance both operands, or advance only the left operand
// when all matrices share one set of weights. Ignore singleton axes.
enum class BatchLayout { Paired, SharedRight, Irregular };

inline BatchLayout batch_layout(const HemeSpec &s) {
    uint64_t stride = 1;
    bool paired = true, shared = true;
    for (uint64_t i = s.rank; i-- > 0;) {
        if (s.dims[i] == 1) continue;
        if (s.left[i] != stride) return BatchLayout::Irregular;
        paired &= s.right[i] == stride;
        shared &= s.right[i] == 0;
        stride *= s.dims[i];
    }
    if (paired) return BatchLayout::Paired;
    return shared ? BatchLayout::SharedRight : BatchLayout::Irregular;
}

inline int matmul(cublasHandle_t blas, const HemeSpec &s, const float *a, const float *b, float *out) {
    const int m = static_cast<int>(s.rows);
    const int n = static_cast<int>(s.cols);
    const int k = static_cast<int>(s.inner);
    const uint64_t lhs_size = s.rows * s.inner;
    const uint64_t rhs_size = s.inner * s.cols;
    const uint64_t dst_size = s.rows * s.cols;
    const uint64_t batches = s.count / dst_size;
    const float alpha = 1.0f, beta = 0.0f;

    // Row-major C = A B becomes column-major C^T = B^T A^T.
    auto multiply = [&](const float *lhs, const float *rhs, float *dst, int rows) {
        return cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, &alpha,
                          rhs, n, lhs, k, &beta, dst, n) == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    };
    if (batches == 1) return multiply(a, b, out, m);

    const auto layout = batch_layout(s);
    if (layout == BatchLayout::SharedRight && batches <= INT_MAX / s.rows) {
        // Concatenating the rows needs no packing and avoids a zero BLAS stride.
        return multiply(a, b, out, static_cast<int>(batches * s.rows));
    }
    if (layout == BatchLayout::Paired && batches <= INT_MAX) {
        const auto code = cublasSgemmStridedBatched(
            blas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
            b, n, rhs_size, a, k, lhs_size, &beta, out, n, dst_size, static_cast<int>(batches));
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
