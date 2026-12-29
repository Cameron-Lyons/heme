// A test-only implementation of the native ABI v2 contract. It shares the validated
// schedule, buffer pool, and elementwise functions with CUDA. Exposes 4 virtual devices
// (0..3) so multi-GPU DistributedSession and HAL discovery are tested end-to-end.
#include "../native/engine.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace {

struct Reference {
    static constexpr int32_t virtual_devices = 4;

    bool finite = true;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    bool pool_active = false;
    const float *staged_objective = nullptr;

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        *out = virtual_devices;
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        if (ordinal < 0 || ordinal >= virtual_devices) return HE_DEVICE;
        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_REFERENCE;
        out->memory_bytes = 4ULL * 1024 * 1024 * 1024;
        out->compute_major = 8;
        out->compute_minor = 0;
        std::snprintf(out->name, HEME_DEVICE_NAME_LEN, "Heme Reference Device %d", ordinal);
        return HE_OK;
    }

    int init(int32_t device) {
        return (device >= 0 && device < virtual_devices) ? HE_OK : HE_DEVICE;
    }

    int set_options(const HemeSessionOptions *opt) {
        math_mode = opt->math_mode;
        return HE_OK;
    }

    void set_pool_active(bool active) { pool_active = active; }
    void invalidate_caches() {}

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

    template <class Fn>
    int replay(heme::ReplayKey, Fn &&fn) { return fn(); }

    int execute_forward(const heme::Slot *slots, uint64_t count, uint8_t) {
        return heme::run_eager(*this, slots, count);
    }

    int execute_forward_full(const heme::Slot *slots, uint64_t count) {
        return heme::run_eager(*this, slots, count);
    }

    int begin_profile(const heme::Slot *, uint64_t) { return HE_OK; }

    int profile_step(const heme::Slot *, uint64_t, const HemeSpec &s,
                     const float *a, const float *b, const float *c, float *out,
                     uint64_t *elapsed_ns) {
        const auto t0 = std::chrono::steady_clock::now();
        HE_TRY(compute(s, a, b, c, out));
        const auto t1 = std::chrono::steady_clock::now();
        *elapsed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        return HE_OK;
    }

    static int allreduce_mean(Reference **, float **, size_t, uint64_t) {
        return HE_UNSUPPORTED;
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

    float quantize_gemm_operand(float v) const {
        if (math_mode == HE_MATH_TF32) return heme::f32_round_tf32(v);
        if (math_mode == HE_MATH_FP16) return heme::f16_to_f32(heme::f32_to_f16_rne(v));
        if (math_mode == HE_MATH_BF16) return heme::bf16_to_f32(heme::f32_to_bf16_rne(v));
        return v;
    }

    int compute(const HemeSpec &s, const float *a, const float *b, const float *c, float *out) {
        if (s.op == HE_MATMUL) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto batch = i / (s.rows * s.cols);
                const auto lhs = heme::offset(s, batch, s.left) * s.rows + (i / s.cols) % s.rows;
                const auto rhs = heme::offset(s, batch, s.right) * s.inner;
                float sum = 0;
                for (uint64_t k = 0; k < s.inner; ++k) {
                    const float av = quantize_gemm_operand(a[lhs * s.inner + k]);
                    const float bv = quantize_gemm_operand(b[(rhs + k) * s.cols + i % s.cols]);
                    sum += av * bv;
                }
                out[i] = sum;
            }
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                double sum = 0;
                for (uint64_t j = 0; j < s.cols; ++j) sum += a[start + j * s.inner];
                out[i] = static_cast<float>(s.op == HE_SUM ? sum : sum / s.cols);
            }
            return HE_OK;
        }
        if (s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) {
            const bool is_max = s.op == HE_REDUCE_MAX;
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                float best = a[start];
                for (uint64_t j = 1; j < s.cols; ++j) {
                    const float v = a[start + j * s.inner];
                    if (best != best) continue;
                    if (v != v) {
                        best = v;
                    } else if (is_max ? (v > best) : (v < best)) {
                        best = v;
                    }
                }
                out[i] = best;
            }
            return HE_OK;
        }
        if (s.op == HE_REDUCE_PROD) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                double acc = 1.0;
                for (uint64_t j = 0; j < s.cols; ++j) acc *= static_cast<double>(a[start + j * s.inner]);
                out[i] = static_cast<float>(acc);
            }
            return HE_OK;
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) {
            const bool is_max = s.op == HE_ARGMAX;
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                uint64_t best_idx = 0;
                float best_val = a[start];
                for (uint64_t j = 1; j < s.cols; ++j) {
                    const float v = a[start + j * s.inner];
                    if (is_max ? (v > best_val) : (v < best_val)) {
                        best_val = v;
                        best_idx = j;
                    }
                }
                out[i] = static_cast<float>(best_idx);
            }
            return HE_OK;
        }
        if (s.op == HE_LOG_SOFTMAX) {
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
            return HE_OK;
        }
        if (s.op == HE_SELECT) {
            for (uint64_t i = 0; i < s.count; ++i) out[i] = a[i] != 0.0f ? b[i] : c[i];
            return HE_OK;
        }
        if (s.op == HE_SLICE) {
            const uint64_t src_axis = s.left[0], start = s.left[1], stride = s.left[2];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    const uint64_t src_off = (o * src_axis + start + j * stride) * s.inner;
                    const uint64_t dst_off = (o * s.cols + j) * s.inner;
                    std::memcpy(out + dst_off, a + src_off, s.inner * sizeof(float));
                }
            }
            return HE_OK;
        }
        if (s.op == HE_CONCAT) {
            const uint64_t a_axis = s.left[0], b_axis = s.left[1];
            const uint64_t a_len = a_axis * s.inner, b_len = b_axis * s.inner;
            const uint64_t out_len = a_len + b_len;
            for (uint64_t o = 0; o < s.rows; ++o) {
                std::memcpy(out + o * out_len, a + o * a_len, a_len * sizeof(float));
                std::memcpy(out + o * out_len + a_len, b + o * b_len, b_len * sizeof(float));
            }
            return HE_OK;
        }
        if (s.op == HE_PAD) {
            const uint64_t src_axis = s.cols;
            const uint64_t before = s.left[0], after = s.left[1], mode = s.left[2];
            const uint64_t out_axis = src_axis + before + after;
            const float fill = heme::bits_to_float(static_cast<uint32_t>(s.flags));
            for (uint64_t o = 0; o < s.rows; ++o) {
                const float *sbase = a + o * src_axis * s.inner;
                float *dbase = out + o * out_axis * s.inner;
                for (uint64_t j = 0; j < out_axis; ++j) {
                    float *dst = dbase + j * s.inner;
                    if (j >= before && j < before + src_axis) {
                        std::memcpy(dst, sbase + (j - before) * s.inner, s.inner * sizeof(float));
                    } else if (mode == HE_PAD_CONSTANT) {
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] = fill;
                    } else if (mode == HE_PAD_REFLECT) {
                        const uint64_t sj = j < before ? (before - j)
                                                       : (src_axis - 2 - (j - before - src_axis));
                        std::memcpy(dst, sbase + sj * s.inner, s.inner * sizeof(float));
                    } else {
                        const uint64_t sj = j < before ? 0 : (src_axis - 1);
                        std::memcpy(dst, sbase + sj * s.inner, s.inner * sizeof(float));
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            const uint64_t base = heme::rand_uniform_base(a[0], b[0]);
            for (uint64_t i = 0; i < s.count; ++i) out[i] = heme::rand_uniform_value(base, i);
            return HE_OK;
        }
        if (s.op == HE_GATHER_AXIS) {
            const uint64_t src_axis = s.left[0];
            for (uint64_t i = 0; i < s.count; ++i) {
                const uint64_t k = i % s.inner;
                const uint64_t o = (i / s.inner) / s.cols;
                uint64_t idx = 0;
                if (heme::decode_index(b[i], src_axis, idx)) {
                    out[i] = a[(o * src_axis + idx) * s.inner + k];
                } else {
                    out[i] = 0.0f;
                }
            }
            return HE_OK;
        }
        if (s.op == HE_SCATTER_ADD) {
            const uint64_t dst_axis = s.left[0];
            std::memcpy(out, a, s.count * sizeof(float));
            const uint64_t work = s.rows * s.cols * s.inner;
            for (uint64_t i = 0; i < work; ++i) {
                const uint64_t k = i % s.inner;
                const uint64_t o = (i / s.inner) / s.cols;
                uint64_t idx = 0;
                if (heme::decode_index(b[i], dst_axis, idx)) {
                    out[(o * dst_axis + idx) * s.inner + k] += c[i];
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            const uint64_t src_axis = s.left[0];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    float *dst = out + (o * s.cols + j) * s.inner;
                    uint64_t idx = 0;
                    if (heme::decode_index(b[j], src_axis, idx)) {
                        std::memcpy(dst, a + (o * src_axis + idx) * s.inner, s.inner * sizeof(float));
                    } else {
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] = 0.0f;
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            const uint64_t dst_axis = s.left[0];
            std::memcpy(out, a, s.count * sizeof(float));
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    uint64_t idx = 0;
                    if (heme::decode_index(b[j], dst_axis, idx)) {
                        float *dst = out + (o * dst_axis + idx) * s.inner;
                        const float *src = c + (o * s.cols + j) * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] += src[k];
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t src_axis = s.cols, k_val = s.left[0];
            const bool largest = s.flags != 0;
            for (uint64_t o = 0; o < s.rows; ++o) {
                const uint64_t sbase = o * src_axis * s.inner;
                const uint64_t obase = o * k_val * s.inner;
                for (uint64_t m = 0; m < s.inner; ++m) {
                    bool has_prev = false;
                    float prev_val = 0.0f;
                    uint64_t prev_idx = 0;
                    for (uint64_t r = 0; r < k_val; ++r) {
                        bool found = false;
                        float best_val = 0.0f;
                        uint64_t best_idx = 0;
                        for (uint64_t j = 0; j < src_axis; ++j) {
                            const float v = a[sbase + j * s.inner + m];
                            if (has_prev && !heme::topk_better(prev_val, prev_idx, v, j, largest)) {
                                continue;
                            }
                            if (!found || heme::topk_better(v, j, best_val, best_idx, largest)) {
                                best_val = v;
                                best_idx = j;
                                found = true;
                            }
                        }
                        out[obase + r * s.inner + m] = static_cast<float>(best_idx);
                        prev_val = best_val;
                        prev_idx = best_idx;
                        has_prev = true;
                    }
                }
            }
            return HE_OK;
        }
        for (uint64_t i = 0; i < s.count; ++i) out[i] = heme::pointwise(s, i, a, b);
        return HE_OK;
    }
};

} // namespace

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<Reference>::api();
}
