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
enum { CUBLAS_OP_N, CUBLAS_STATUS_SUCCESS = 0 };

static void multiply(int m, int n, int k, const float *a, int lda,
                     const float *b, int ldb, float *c, int ldc) {
    assert(lda >= m && ldb >= k && ldc >= m);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            float sum = 0;
            for (int p = 0; p < k; ++p) sum += a[i + p * lda] * b[p + j * ldb];
            c[i + j * ldc] = sum;
        }
}

static int cublasSgemm(Calls *calls, int ta, int tb, int m, int n, int k,
                       const float *alpha, const float *a, int lda, const float *b, int ldb,
                       const float *beta, float *c, int ldc) {
    assert(ta == CUBLAS_OP_N && tb == CUBLAS_OP_N && *alpha == 1 && *beta == 0);
    ++calls->single;
    if (calls->fail) return 1;
    multiply(m, n, k, a, lda, b, ldb, c, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

static int cublasSgemmStridedBatched(
    Calls *calls, int ta, int tb, int m, int n, int k, const float *alpha,
    const float *a, int lda, long long sa, const float *b, int ldb, long long sb,
    const float *beta, float *c, int ldc, long long sc, int count) {
    assert(ta == CUBLAS_OP_N && tb == CUBLAS_OP_N && *alpha == 1 && *beta == 0);
    assert(sa > 0 && sb > 0 && sc > 0);
    ++calls->batched;
    if (calls->fail) return 1;
    for (int i = 0; i < count; ++i)
        multiply(m, n, k, a + i * sa, lda, b + i * sb, ldb, c + i * sc, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

#include "../native/gemm.hpp"

static void check(uint64_t ax, uint64_t ay, uint64_t bx, uint64_t by, int single, int batched) {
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
    assert(heme::matmul(&calls, s, a.data(), b.data(), out.data()) == HE_OK);
    assert(calls.single == single && calls.batched == batched);
    for (uint64_t batch = 0; batch < x * y; ++batch) {
        const auto ai = (batch / y % ax * ay + batch % y % ay) * m * k;
        const auto bi = (batch / y % bx * by + batch % y % by) * k * n;
        for (uint64_t i = 0; i < m; ++i)
            for (uint64_t j = 0; j < n; ++j) {
                float sum = 0;
                for (uint64_t p = 0; p < k; ++p) sum += a[ai + i * k + p] * b[bi + p * n + j];
                assert(out[(batch * m + i) * n + j] == sum);
            }
    }
    calls.fail = true;
    assert(heme::matmul(&calls, s, a.data(), b.data(), out.data()) == HE_BLAS);
    assert(calls.single + calls.batched == single + batched + 1);
}

int main() {
    check(1, 1, 1, 1, 1, 0);
    check(2, 3, 2, 3, 0, 1);
    check(2, 3, 1, 1, 1, 0);
    check(2, 1, 1, 3, 6, 0);
    check(2, 3, 2, 1, 6, 0);
    check(1, 1, 2, 3, 6, 0);
    std::puts("Passed host checks of cuBLAS argument layout, call counts and failures.");
}
