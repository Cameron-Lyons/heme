// A test-only implementation of the native contract. It shares the validated
// schedule and elementwise functions with CUDA. No production path loads it.
#include "../native/engine.hpp"
#include <algorithm>
#include <cstring>

namespace {

struct Reference {
    bool finite = true;

    int init(int32_t device) { return device == 0 ? HE_OK : HE_DEVICE; }
    int activate() { return HE_OK; }
    int sync() { return HE_OK; }
    int allocate(float **p, size_t n) {
        *p = new (std::nothrow) float[n];
        return *p ? HE_OK : HE_ALLOC;
    }
    void release(float *p) { delete[] p; }
    int write(float *dst, const float *src, size_t n) {
        std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }
    int read(const float *src, float *dst, size_t n) { return write(dst, src, n); }

    const float *staged_objective = nullptr;

    template <class Fn>
    int replay(heme::ReplayKey, Fn &&fn) { return fn(); }

    int execute_forward(const heme::Slot *slots, uint64_t count, uint8_t) {
        return heme::run_eager(*this, slots, count);
    }

    int execute_forward_full(const heme::Slot *slots, uint64_t count) {
        return heme::run_eager(*this, slots, count);
    }

    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int execute_train(const heme::Slot *slots, uint64_t size,
                      const heme::Update *updates, size_t changes, uint64_t objective) {
        HE_TRY(heme::run_eager(*this, slots, size));
        HE_TRY(begin_validation());
        for (size_t i = 0; i < changes; ++i) {
            const auto &s = slots[updates[i].source];
            HE_TRY(check(s.data, s.spec.count));
        }
        return stage_validation(slots[objective].data);
    }

    int begin_validation() { finite = true; return HE_OK; }
    int check(const float *data, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) finite &= std::isfinite(data[i]);
        return HE_OK;
    }
    int stage_validation(const float *objective) {
        staged_objective = objective;
        return HE_OK;
    }
    int finish_validation(float *loss) {
        *loss = *staged_objective;
        return finite ? HE_OK : HE_NONFINITE;
    }

    int compute(const HemeSpec &s, const float *a, const float *b, float *out) {
        if (s.op == HE_MATMUL) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto batch = i / (s.rows * s.cols);
                const auto lhs = heme::offset(s, batch, s.left) * s.rows + (i / s.cols) % s.rows;
                const auto rhs = heme::offset(s, batch, s.right) * s.inner;
                float sum = 0;
                for (uint64_t k = 0; k < s.inner; ++k)
                    sum += a[lhs * s.inner + k] * b[(rhs + k) * s.cols + i % s.cols];
                out[i] = sum;
            }
        } else if (s.op == HE_SUM || s.op == HE_MEAN) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                double sum = 0;
                for (uint64_t j = 0; j < s.cols; ++j) sum += a[start + j * s.inner];
                out[i] = static_cast<float>(s.op == HE_SUM ? sum : sum / s.cols);
            }
        } else if (s.op == HE_LOG_SOFTMAX) {
            for (uint64_t row = 0; row < s.count / s.cols; ++row) {
                const auto start = heme::row_start(s, row);
                float peak = a[start];
                for (uint64_t j = 1; j < s.cols; ++j) peak = std::max(peak, a[start + j * s.inner]);
                double sum = 0;
                for (uint64_t j = 0; j < s.cols; ++j) sum += std::exp(a[start + j * s.inner] - peak);
                for (uint64_t j = 0; j < s.cols; ++j) {
                    const auto i = start + j * s.inner;
                    out[i] = static_cast<float>(a[i] - peak - std::log(sum));
                }
            }
        } else {
            for (uint64_t i = 0; i < s.count; ++i) out[i] = heme::pointwise(s, i, a, b);
        }
        return HE_OK;
    }
};

} // namespace

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<Reference>::api();
}
