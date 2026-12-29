// Execute the actual cuBLAS dispatch code with a column-major host substitute.
// The expected values below use independent, row-major index arithmetic.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Calls {
    int single = 0, batched = 0;
    bool fail = false;
};
using cublasHandle_t = Calls *;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum { CUBLAS_STATUS_SUCCESS = 0 };

static void multiply(int ta, int tb, int m, int n, int k, const float *a, int lda,
                     const float *b, int ldb, float *c, int ldc) {
    assert(lda >= (ta == CUBLAS_OP_N ? m : k));
    assert(ldb >= (tb == CUBLAS_OP_N ? k : n));
    assert(ldc >= m);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            float sum = 0;
            for (int p = 0; p < k; ++p) {
                const float av = ta == CUBLAS_OP_N ? a[i + p * lda] : a[p + i * lda];
                const float bv = tb == CUBLAS_OP_N ? b[p + j * ldb] : b[j + p * ldb];
                sum += av * bv;
            }
            c[i + j * ldc] = sum;
        }
}

static int cublasSgemm(Calls *calls, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                       const float *alpha, const float *a, int lda, const float *b, int ldb,
                       const float *beta, float *c, int ldc) {
    assert(*alpha == 1 && *beta == 0);
    ++calls->single;
    if (calls->fail) return 1;
    multiply(ta, tb, m, n, k, a, lda, b, ldb, c, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

static int cublasSgemmStridedBatched(
    Calls *calls, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const float *alpha,
    const float *a, int lda, long long sa, const float *b, int ldb, long long sb,
    const float *beta, float *c, int ldc, long long sc, int count) {
    assert(*alpha == 1 && *beta == 0);
    assert(sa > 0 && sb > 0 && sc > 0);
    ++calls->batched;
    if (calls->fail) return 1;
    for (int i = 0; i < count; ++i)
        multiply(ta, tb, m, n, k, a + i * sa, lda, b + i * sb, ldb, c + i * sc, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

#include "../native/gemm.hpp"

static void check(uint64_t ax, uint64_t ay, uint64_t bx, uint64_t by,
                  bool trans_a, bool trans_b, int single, int batched) {
    constexpr uint64_t m = 2, n = 5, k = 3;
    const auto x = ax > bx ? ax : bx, y = ay > by ? ay : by;
    HemeSpec s{};
    s.op = HE_MATMUL;
    s.count = m * n * x * y;
    s.rows = m;
    s.cols = n;
    s.inner = k;
    s.rank = 3;
    s.dims[0] = x;
    s.dims[1] = 1;
    s.dims[2] = y;
    s.left[0] = ax == 1 ? 0 : ay;
    s.left[2] = ay == 1 ? 0 : 1;
    s.right[0] = bx == 1 ? 0 : by;
    s.right[2] = by == 1 ? 0 : 1;
    std::vector<float> a(ax * ay * m * k), b(bx * by * k * n), out(s.count);
    for (unsigned i = 0; i < a.size(); ++i) a[i] = float(i) - 5;
    for (unsigned i = 0; i < b.size(); ++i) b[i] = float(i) + 1;
    Calls calls;
    assert(heme::matmul(&calls, s, a.data(), b.data(), out.data(), trans_a, trans_b) == HE_OK);
    assert(calls.single == single && calls.batched == batched);
    for (uint64_t batch = 0; batch < x * y; ++batch) {
        const auto ai = (batch / y % ax * ay + batch % y % ay) * m * k;
        const auto bi = (batch / y % bx * by + batch % y % by) * k * n;
        for (uint64_t i = 0; i < m; ++i)
            for (uint64_t j = 0; j < n; ++j) {
                float sum = 0;
                for (uint64_t p = 0; p < k; ++p) {
                    const float av = trans_a ? a[ai + p * m + i] : a[ai + i * k + p];
                    const float bv = trans_b ? b[bi + j * k + p] : b[bi + p * n + j];
                    sum += av * bv;
                }
                assert(out[(batch * m + i) * n + j] == sum);
            }
    }
    calls.fail = true;
    assert(heme::matmul(&calls, s, a.data(), b.data(), out.data(), trans_a, trans_b) == HE_BLAS);
    assert(calls.single + calls.batched == single + batched + 1);
}

int main() {
    check(1, 1, 1, 1, false, false, 1, 0);
    check(1, 1, 1, 1, true, false, 1, 0);
    check(1, 1, 1, 1, false, true, 1, 0);
    check(1, 1, 1, 1, true, true, 1, 0);
    check(2, 3, 2, 3, false, false, 0, 1);
    check(2, 3, 2, 3, true, false, 0, 1);
    check(2, 3, 2, 3, false, true, 0, 1);
    check(2, 3, 2, 3, true, true, 0, 1);
    check(2, 3, 1, 1, false, false, 1, 0);
    check(2, 3, 1, 1, false, true, 1, 0);
    check(2, 3, 1, 1, true, false, 6, 0);
    check(2, 1, 1, 3, false, false, 6, 0);
    check(2, 3, 2, 1, false, false, 6, 0);
    check(1, 1, 2, 3, false, false, 6, 0);

    // Mixed-precision RNE rounding checks (FP16, BF16, TF32).
    assert(heme::f16_to_f32(heme::f32_to_f16_rne(0.0f)) == 0.0f);
    assert(heme::f16_to_f32(heme::f32_to_f16_rne(1.5f)) == 1.5f);
    assert(heme::f16_to_f32(heme::f32_to_f16_rne(-65504.0f)) == -65504.0f);
    assert(heme::f32_to_f16_rne(100000.0f) == 0x7c00u);
    assert(heme::f32_to_f16_rne(-100000.0f) == 0xfc00u);
    assert(heme::f16_to_f32(heme::f32_to_f16_rne(5.960464477539063e-8f)) == 5.960464477539063e-8f);
    assert(heme::bf16_to_f32(heme::f32_to_bf16_rne(1.5f)) == 1.5f);
    assert(heme::bf16_to_f32(heme::f32_to_bf16_rne(-3.25f)) == -3.25f);
    // Tie-to-even check for BF16: 1.0 + 2^-8 rounds to even (1.0), 1.0 + 3*2^-8 rounds to 1.0 + 2^-6.
    assert(heme::f32_to_bf16_rne(1.0f + 1.0f / 256.0f) == 0x3f80u);
    assert(heme::f32_to_bf16_rne(1.0f + 3.0f / 256.0f) == 0x3f82u);
    assert(heme::f32_round_tf32(1.5f) == 1.5f);
    assert(heme::f32_round_tf32(1.0f + 1.0f / 2048.0f) == 1.0f);

    std::puts("Passed host checks of cuBLAS argument layout, transpose modes, call counts and failures.");
}
