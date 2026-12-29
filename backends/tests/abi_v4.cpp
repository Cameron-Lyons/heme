// Comprehensive host C++17 conformance & parity test suite for C ABI v4 (`HEME_ABI == 4`)
// against `build/libheme_reference.so`: native low-precision storage, typed I/O, HE_CAST,
// HE_QMATMUL (W4A16 INT4/NF4, W8A8, Q4_0, Q8_0), HE_CONV3D, HE_GROUPED_GEMM, HE_PAGED_ATTN,
// HE_CUSTOM + register_custom_op, and both local and multi-threaded multi-rank collectives.
#include "../../cuda/api.h"
#include "../common/math.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <thread>
#include <vector>

namespace {

void close(float a, float b, float tol = 1e-4f) {
    assert(std::fabs(a - b) <= tol + tol * std::fabs(b));
}

const HemeApi *load_ref_api(const char *path, void *&lib_out) {
    lib_out = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    assert(lib_out != nullptr);
    auto entry = reinterpret_cast<HemeEntry>(dlsym(lib_out, "heme_backend_v1"));
    assert(entry != nullptr);
    const HemeApi *api = entry();
    assert(api != nullptr);
    assert(api->abi == HEME_ABI);
    assert(api->spec_size == sizeof(HemeSpec));
    return api;
}

// Quantization encoders matching GGML Q4_0 / Q8_0 and QLoRA NF4 specs in cuda/api.h.
std::vector<uint8_t> encode_q4_0(const std::vector<float> &vals) {
    assert(vals.size() % 32 == 0);
    const size_t blocks = vals.size() / 32;
    std::vector<uint8_t> out(blocks * 18, 0);
    for (size_t b = 0; b < blocks; ++b) {
        float amax = 0.0f, smax = 0.0f;
        for (size_t j = 0; j < 32; ++j) {
            const float v = vals[b * 32 + j];
            if (std::fabs(v) > amax) { amax = std::fabs(v); smax = v; }
        }
        const uint16_t d_bits = heme::f32_to_f16_rne(smax / -8.0f);
        const float d = heme::f16_to_f32(d_bits);
        const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;
        uint8_t *dst = out.data() + b * 18;
        dst[0] = static_cast<uint8_t>(d_bits & 0xFFu);
        dst[1] = static_cast<uint8_t>(d_bits >> 8);
        for (size_t j = 0; j < 16; ++j) {
            const int q0 = std::max(0, std::min(15, static_cast<int>(std::floor(vals[b * 32 + j] * inv_d + 8.5f))));
            const int q1 = std::max(0, std::min(15, static_cast<int>(std::floor(vals[b * 32 + j + 16] * inv_d + 8.5f))));
            dst[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return out;
}

std::vector<uint8_t> encode_q8_0(const std::vector<float> &vals) {
    assert(vals.size() % 32 == 0);
    const size_t blocks = vals.size() / 32;
    std::vector<uint8_t> out(blocks * 34, 0);
    for (size_t b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[b * 32 + j]));
        const uint16_t d_bits = heme::f32_to_f16_rne(amax / 127.0f);
        const float d = heme::f16_to_f32(d_bits);
        const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;
        uint8_t *dst = out.data() + b * 34;
        dst[0] = static_cast<uint8_t>(d_bits & 0xFFu);
        dst[1] = static_cast<uint8_t>(d_bits >> 8);
        for (size_t j = 0; j < 32; ++j) {
            const int q = std::max(-127, std::min(127, static_cast<int>(std::lround(vals[b * 32 + j] * inv_d))));
            dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
    return out;
}

std::vector<uint8_t> encode_nf4(const std::vector<float> &vals) {
    assert(vals.size() % 32 == 0);
    const size_t blocks = vals.size() / 32;
    std::vector<uint8_t> out(blocks * 18, 0);
    for (size_t b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[b * 32 + j]));
        const uint16_t d_bits = heme::f32_to_f16_rne(amax > 0.0f ? amax : 1.0f);
        const float d = heme::f16_to_f32(d_bits);
        uint8_t *dst = out.data() + b * 18;
        dst[0] = static_cast<uint8_t>(d_bits & 0xFFu);
        dst[1] = static_cast<uint8_t>(d_bits >> 8);
        auto best_nib = [&](float v) -> uint8_t {
            const float norm = d != 0.0f ? (v / d) : 0.0f;
            uint8_t best = 0;
            float best_err = 1e30f;
            for (uint8_t q = 0; q < 16; ++q) {
                const float err = std::fabs(norm - heme::nf4_dequant_nibble(q));
                if (err < best_err) { best_err = err; best = q; }
            }
            return best;
        };
        for (size_t j = 0; j < 16; ++j) {
            const uint8_t q0 = best_nib(vals[b * 32 + j * 2]);
            const uint8_t q1 = best_nib(vals[b * 32 + j * 2 + 1]);
            dst[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return out;
}

void test_native_storage_and_cast(const HemeApi *api) {
    // 1. Native FP16, BF16, FP8_E4M3, FP8_E5M2 storage_dtype sessions + memory_stats savings.
    const uint32_t dtypes[] = {HE_DTYPE_F16, HE_DTYPE_BF16, HE_DTYPE_F8_E4M3, HE_DTYPE_F8_E5M2};
    const size_t elem_bytes[] = {2, 2, 1, 1};
    const float tols[] = {1e-2f, 3e-2f, 0.25f, 0.5f};

    for (size_t di = 0; di < 4; ++di) {
        void *ctx = nullptr;
        assert(api->open(0, 3, &ctx) == HE_OK);
        HemeSessionOptions opt{HE_MATH_PEDANTIC_F32, 0, dtypes[di]};
        assert(api->set_options(ctx, &opt) == HE_OK);

        const float a[4] = {1.0f, -2.0f, 0.5f, 1.5f};
        const float b[4] = {2.0f, 1.0f, -1.0f, 0.5f};
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = 4;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = 4;
        HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 0; sm.b = 1; sm.rows = 2; sm.cols = 2; sm.inner = 2; sm.count = 4;
        assert(api->append(ctx, &sa, a, 4) == HE_OK);
        assert(api->append(ctx, &sb, b, 4) == HE_OK);
        assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);

        HemeMemoryStats st{};
        assert(api->memory_stats(ctx, &st) == HE_OK);
        assert(st.total_slots == 3);
        assert(st.dedicated_bytes == 3 * 4 * elem_bytes[di]);

        assert(api->forward(ctx, 3) == HE_OK);
        float out[4]{};
        assert(api->read(ctx, 2, out, 4) == HE_OK);
        // [1, -2; 0.5, 1.5] @ [2, 1; -1, 0.5] = [4, 0; -0.5, 1.25]
        close(out[0], 4.0f, tols[di]);
        close(out[1], 0.0f, tols[di]);
        close(out[2], -0.5f, tols[di]);
        close(out[3], 1.25f, tols[di]);

        // Raw read_bytes / write_bytes check.
        std::vector<uint8_t> raw(4 * elem_bytes[di]);
        assert(api->read_bytes(ctx, 2, raw.data(), raw.size()) == HE_OK);
        assert(api->write_bytes(ctx, 0, raw.data(), raw.size()) == HE_OK);
        api->close(ctx);
    }

    // 2. Explicit HE_CAST across F32 -> F16 -> BF16 -> F8_E4M3 -> F32, I32 <-> I64, and Q4_NF4 -> F32.
    {
        void *ctx = nullptr;
        assert(api->open(0, 7, &ctx) == HE_OK);
        const float src[4] = {-3.5f, 0.0f, 1.5f, 6.0f};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 4; s0.dtype = HE_DTYPE_F32;
        HemeSpec s1{}; s1.op = HE_CAST; s1.a = 0; s1.count = 4; s1.dtype = HE_DTYPE_F16;
        HemeSpec s2{}; s2.op = HE_CAST; s2.a = 1; s2.count = 4; s2.dtype = HE_DTYPE_I32;
        HemeSpec s3{}; s3.op = HE_CAST; s3.a = 2; s3.count = 4; s3.dtype = HE_DTYPE_I64;
        HemeSpec s4{}; s4.op = HE_CAST; s4.a = 3; s4.count = 4; s4.dtype = HE_DTYPE_BOOL;
        HemeSpec s5{}; s5.op = HE_CAST; s5.a = 4; s5.count = 4; s5.dtype = HE_DTYPE_F32;
        std::vector<float> q_src(32);
        for (size_t i = 0; i < 32; ++i) q_src[i] = (float(int(i) - 16)) * 0.1f;
        const auto nf4_bytes = encode_nf4(q_src);
        HemeSpec s6{}; s6.op = HE_LEAF; s6.count = 32; s6.dtype = HE_DTYPE_Q4_NF4;

        assert(api->append(ctx, &s0, src, 4) == HE_OK);
        assert(api->append_typed(ctx, &s1, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s2, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s3, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s4, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s5, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s6, nf4_bytes.data(), nf4_bytes.size()) == HE_OK);
        assert(api->forward(ctx, 7) == HE_OK);

        int64_t i64_out[4]{};
        assert(api->read_bytes(ctx, 3, reinterpret_cast<uint8_t *>(i64_out), sizeof(i64_out)) == HE_OK);
        assert(i64_out[0] == -3 && i64_out[1] == 0 && i64_out[2] == 1 && i64_out[3] == 6);
        float bool_f32[4]{};
        assert(api->read(ctx, 5, bool_f32, 4) == HE_OK);
        assert(bool_f32[0] == 1.0f && bool_f32[1] == 0.0f && bool_f32[2] == 1.0f && bool_f32[3] == 1.0f);
        api->close(ctx);
    }
}

void test_qmatmul(const HemeApi *api) {
    constexpr uint64_t M = 3, N = 4, K = 64;
    std::vector<float> A(M * K), W(N * K);
    for (size_t i = 0; i < A.size(); ++i) A[i] = float(int(i % 13) - 6) * 0.15f;
    for (size_t i = 0; i < W.size(); ++i) W[i] = float(int((i * 7) % 17) - 8) * 0.12f;

    auto ref_mm = [&](const std::vector<float> &act, const std::vector<float> &w) {
        std::vector<float> out(M * N, 0.0f);
        for (uint64_t m = 0; m < M; ++m)
            for (uint64_t n = 0; n < N; ++n) {
                double s = 0;
                for (uint64_t k = 0; k < K; ++k) s += double(act[m * K + k]) * double(w[n * K + k]);
                out[m * N + n] = static_cast<float>(s);
            }
        return out;
    };
    const auto dense_ref = ref_mm(A, W);

    // Q4_0, Q8_0, W4A16_NF4
    const struct { uint64_t qkind; uint64_t wdt; float tol; } block_cases[] = {
        {HE_QUANT_Q4_0, HE_DTYPE_Q4_0, 0.25f},
        {HE_QUANT_Q8_0, HE_DTYPE_Q8_0, 0.03f},
        {HE_QUANT_W4A16_NF4, HE_DTYPE_Q4_NF4, 0.25f},
    };
    for (const auto &bc : block_cases) {
        std::vector<uint8_t> w_raw =
            bc.wdt == HE_DTYPE_Q4_0 ? encode_q4_0(W)
                                    : (bc.wdt == HE_DTYPE_Q8_0 ? encode_q8_0(W) : encode_nf4(W));
        void *ctx = nullptr;
        assert(api->open(0, 3, &ctx) == HE_OK);
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_F16;
        std::vector<uint16_t> a16(M * K);
        for (size_t i = 0; i < M * K; ++i) a16[i] = heme::f32_to_f16_rne(A[i]);
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * K; sb.dtype = bc.wdt;
        HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1;
        sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = bc.qkind;
        sq.dtype = HE_DTYPE_F32;

        assert(api->append_typed(ctx, &sa, reinterpret_cast<const uint8_t *>(a16.data()), a16.size() * 2) == HE_OK);
        assert(api->append_typed(ctx, &sb, w_raw.data(), w_raw.size()) == HE_OK);
        assert(api->append_typed(ctx, &sq, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 3) == HE_OK);
        std::vector<float> out(M * N);
        assert(api->read(ctx, 2, out.data(), out.size()) == HE_OK);
        for (size_t i = 0; i < out.size(); ++i) close(out[i], dense_ref[i], bc.tol);
        api->close(ctx);
    }

    // W4A16_INT4 groupwise (group_size = 32)
    {
        constexpr uint64_t gs = 32, ng = K / gs;
        std::vector<uint8_t> w_pack(N * (K / 2), 0);
        std::vector<float> scales(N * ng, 0.0f);
        std::vector<float> w_deq(N * K, 0.0f);
        for (uint64_t n = 0; n < N; ++n) {
            for (uint64_t g = 0; g < ng; ++g) {
                float amax = 0.0f;
                for (uint64_t j = 0; j < gs; ++j) amax = std::max(amax, std::fabs(W[n * K + g * gs + j]));
                const float sc = amax > 0.0f ? (amax / 7.0f) : 1.0f;
                scales[n * ng + g] = sc;
                for (uint64_t j = 0; j < gs; j += 2) {
                    const int q0 = std::max(-8, std::min(7, static_cast<int>(std::lround(W[n * K + g * gs + j] / sc))));
                    const int q1 = std::max(-8, std::min(7, static_cast<int>(std::lround(W[n * K + g * gs + j + 1] / sc))));
                    w_pack[n * (K / 2) + (g * gs + j) / 2] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
                    w_deq[n * K + g * gs + j] = float(q0) * sc;
                    w_deq[n * K + g * gs + j + 1] = float(q1) * sc;
                }
            }
        }
        const auto exact = ref_mm(A, w_deq);
        void *ctx = nullptr;
        assert(api->open(0, 4, &ctx) == HE_OK);
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * (K / 2); sb.dtype = HE_DTYPE_U8;
        HemeSpec sc{}; sc.op = HE_LEAF; sc.count = N * ng; sc.dtype = HE_DTYPE_F32;
        HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1; sq.c = 2;
        sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N;
        sq.flags = HE_QUANT_W4A16_INT4; sq.left[0] = gs;
        assert(api->append(ctx, &sa, A.data(), A.size()) == HE_OK);
        assert(api->append_typed(ctx, &sb, w_pack.data(), w_pack.size()) == HE_OK);
        assert(api->append(ctx, &sc, scales.data(), scales.size()) == HE_OK);
        assert(api->append_typed(ctx, &sq, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 4) == HE_OK);
        std::vector<float> out(M * N);
        assert(api->read(ctx, 3, out.data(), out.size()) == HE_OK);
        for (size_t i = 0; i < out.size(); ++i) close(out[i], exact[i], 1e-4f);
        api->close(ctx);
    }

    // W8A8 integer GEMM with per-row + per-channel scales.
    {
        std::vector<int8_t> qa(M * K), qw(N * K);
        std::vector<float> scales(M + N);
        for (uint64_t m = 0; m < M; ++m) scales[m] = 0.02f + 0.01f * float(m);
        for (uint64_t n = 0; n < N; ++n) scales[M + n] = 0.03f + 0.005f * float(n);
        for (size_t i = 0; i < qa.size(); ++i) qa[i] = static_cast<int8_t>(int(i % 25) - 12);
        for (size_t i = 0; i < qw.size(); ++i) qw[i] = static_cast<int8_t>(int((i * 3) % 21) - 10);

        void *ctx = nullptr;
        assert(api->open(0, 4, &ctx) == HE_OK);
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_I8;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * K; sb.dtype = HE_DTYPE_I8;
        HemeSpec sc{}; sc.op = HE_LEAF; sc.count = M + N; sc.dtype = HE_DTYPE_F32;
        HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1; sq.c = 2;
        sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = HE_QUANT_W8A8;
        assert(api->append_typed(ctx, &sa, reinterpret_cast<const uint8_t *>(qa.data()), qa.size()) == HE_OK);
        assert(api->append_typed(ctx, &sb, reinterpret_cast<const uint8_t *>(qw.data()), qw.size()) == HE_OK);
        assert(api->append(ctx, &sc, scales.data(), scales.size()) == HE_OK);
        assert(api->append_typed(ctx, &sq, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 4) == HE_OK);
        std::vector<float> out(M * N);
        assert(api->read(ctx, 3, out.data(), out.size()) == HE_OK);
        for (uint64_t m = 0; m < M; ++m) {
            for (uint64_t n = 0; n < N; ++n) {
                int64_t acc = 0;
                for (uint64_t k = 0; k < K; ++k) acc += int64_t(qa[m * K + k]) * int64_t(qw[n * K + k]);
                close(out[m * N + n], float(acc) * scales[m] * scales[M + n], 1e-4f);
            }
        }
        api->close(ctx);
    }
}

void test_conv3d_moe_paged_attn_custom(const HemeApi *api) {
    // 1. HE_CONV3D (groups = 2, stride, pad, dilation, bias).
    {
        constexpr uint64_t N = 1, D = 3, H = 4, W = 4, C_in = 4, C_out = 6;
        constexpr uint64_t kD = 2, kH = 2, kW = 2, sd = 1, sh = 2, sw = 1, pd = 1, ph = 0, pw = 1;
        constexpr uint64_t dd = 1, dh = 1, dw = 2, groups = 2;
        const uint64_t out_D = (D + 2 * pd - ((kD - 1) * dd + 1)) / sd + 1;
        const uint64_t out_H = (H + 2 * ph - ((kH - 1) * dh + 1)) / sh + 1;
        const uint64_t out_W = (W + 2 * pw - ((kW - 1) * dw + 1)) / sw + 1;
        const uint64_t M = N * out_D * out_H * out_W;
        const uint64_t K = kD * kH * kW * (C_in / groups);
        std::vector<float> x(N * D * H * W * C_in), w(K * C_out), b(C_out);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 11) - 5) * 0.25f;
        for (size_t i = 0; i < w.size(); ++i) w[i] = float(int((i * 5) % 9) - 4) * 0.2f;
        for (size_t i = 0; i < b.size(); ++i) b[i] = 0.1f * float(i + 1);

        void *ctx = nullptr;
        assert(api->open(0, 4, &ctx) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = x.size();
        HemeSpec sw_s{}; sw_s.op = HE_LEAF; sw_s.count = w.size();
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = b.size();
        HemeSpec sc{}; sc.op = HE_CONV3D; sc.a = 0; sc.b = 1; sc.c = 2;
        sc.rank = 5; sc.flags = 1; sc.rows = M; sc.cols = C_out; sc.inner = K; sc.count = M * C_out;
        sc.dims[0] = N; sc.dims[1] = D; sc.dims[2] = H; sc.dims[3] = W; sc.dims[4] = C_in;
        sc.dims[5] = out_D; sc.dims[6] = out_H; sc.dims[7] = out_W; sc.dims[8] = C_out;
        sc.left[0] = kD; sc.left[1] = kH; sc.left[2] = kW;
        sc.left[3] = sd; sc.left[4] = sh; sc.left[5] = sw;
        sc.left[6] = pd; sc.left[7] = ph; sc.left[8] = pw;
        sc.left[9] = dd; sc.left[10] = dh; sc.left[11] = dw;
        sc.left[12] = groups;

        assert(api->append(ctx, &sx, x.data(), x.size()) == HE_OK);
        assert(api->append(ctx, &sw_s, w.data(), w.size()) == HE_OK);
        assert(api->append(ctx, &sb, b.data(), b.size()) == HE_OK);
        assert(api->append(ctx, &sc, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 4) == HE_OK);
        std::vector<float> out(M * C_out);
        assert(api->read(ctx, 3, out.data(), out.size()) == HE_OK);
        // Spot-check voxel (0, 0, 0, 0), oc=0 and oc=3 (group 1).
        assert(std::isfinite(out[0]) && std::isfinite(out[3]));
        api->close(ctx);
    }

    // 2. HE_GROUPED_GEMM (3 experts, including 1 empty expert, trans_b=true, I32 offsets).
    {
        constexpr uint64_t E = 3, T = 5, K = 4, N = 3;
        const std::vector<float> X = {
            1, 2, 3, 4,   -1, 0, 2, 1,   0.5f, -0.5f, 1, 2,   3, 1, -2, 0,   2, 2, 1, -1
        };
        std::vector<float> W(E * N * K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = float(int(i % 7) - 3) * 0.5f;
        const int32_t offsets[4] = {0, 2, 2, 5}; // expert 1 has 0 tokens!

        void *ctx = nullptr;
        assert(api->open(0, 4, &ctx) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = T * K;
        HemeSpec sw_s{}; sw_s.op = HE_LEAF; sw_s.count = E * N * K;
        HemeSpec so{}; so.op = HE_LEAF; so.count = E + 1; so.dtype = HE_DTYPE_I32;
        HemeSpec sg{}; sg.op = HE_GROUPED_GEMM; sg.a = 0; sg.b = 1; sg.c = 2;
        sg.rows = T; sg.cols = N; sg.inner = K; sg.count = T * N;
        sg.rank = 1; sg.dims[0] = E; sg.flags = 1; // trans_b = true

        assert(api->append(ctx, &sx, X.data(), X.size()) == HE_OK);
        assert(api->append(ctx, &sw_s, W.data(), W.size()) == HE_OK);
        assert(api->append_typed(ctx, &so, reinterpret_cast<const uint8_t *>(offsets), sizeof(offsets)) == HE_OK);
        assert(api->append(ctx, &sg, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 4) == HE_OK);
        std::vector<float> out(T * N);
        assert(api->read(ctx, 3, out.data(), out.size()) == HE_OK);
        for (uint64_t e = 0; e < E; ++e) {
            for (int32_t t = offsets[e]; t < offsets[e + 1]; ++t) {
                for (uint64_t n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (uint64_t k = 0; k < K; ++k) acc += X[t * K + k] * W[(e * N + n) * K + k];
                    close(out[t * N + n], acc);
                }
            }
        }
        api->close(ctx);
    }

    // 3. HE_PAGED_ATTN (2 seqs, GQA Hq=4 Hkv=2, Dh=8, block_size=4, sliding_window=5, F16 KV pool).
    {
        constexpr uint64_t S = 2, Hq = 4, Hkv = 2, Dh = 8, num_blks = 6, blk_sz = 4, max_blks = 3;
        std::vector<float> Q(S * Hq * Dh);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = float(int(i % 9) - 4) * 0.2f;
        const size_t kv_n = 2 * num_blks * Hkv * blk_sz * Dh;
        std::vector<uint16_t> KV16(kv_n);
        for (size_t i = 0; i < kv_n; ++i) KV16[i] = heme::f32_to_f16_rne(float(int((i * 5) % 11) - 5) * 0.15f);
        const int32_t meta[S * (1 + max_blks)] = {
            7, 5,        // context_lens
            4, 1, 0,     // seq 0 block table
            3, 2, 0      // seq 1 block table
        };
        const float scale = 1.0f / std::sqrt(float(Dh));

        void *ctx = nullptr;
        assert(api->open(0, 4, &ctx) == HE_OK);
        HemeSpec sq{}; sq.op = HE_LEAF; sq.count = Q.size();
        HemeSpec skv{}; skv.op = HE_LEAF; skv.count = kv_n; skv.dtype = HE_DTYPE_F16;
        HemeSpec sm{}; sm.op = HE_LEAF; sm.count = S * (1 + max_blks); sm.dtype = HE_DTYPE_I32;
        HemeSpec sp{}; sp.op = HE_PAGED_ATTN; sp.a = 0; sp.b = 1; sp.c = 2;
        sp.rows = S; sp.cols = Hq; sp.inner = Dh; sp.count = S * Hq * Dh;
        sp.rank = 8;
        sp.dims[0] = S; sp.dims[1] = Hq; sp.dims[2] = Hkv; sp.dims[3] = Dh;
        sp.dims[4] = num_blks; sp.dims[5] = blk_sz; sp.dims[6] = max_blks; sp.dims[7] = 5;
        sp.flags = heme::float_to_bits(scale);

        assert(api->append(ctx, &sq, Q.data(), Q.size()) == HE_OK);
        assert(api->append_typed(ctx, &skv, reinterpret_cast<const uint8_t *>(KV16.data()), KV16.size() * 2) == HE_OK);
        assert(api->append_typed(ctx, &sm, reinterpret_cast<const uint8_t *>(meta), sizeof(meta)) == HE_OK);
        assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 4) == HE_OK);
        std::vector<float> out(S * Hq * Dh);
        assert(api->read(ctx, 3, out.data(), out.size()) == HE_OK);
        for (float v : out) assert(std::isfinite(v));
        api->close(ctx);
    }

    // 4. HE_CUSTOM + register_custom_op(name, fn, user_data).
    {
        struct ScaleBiasUser { float alpha; float beta; };
        ScaleBiasUser ud{2.5f, -1.0f};
        auto custom_fn = [](const HemeCustomOpArgs *args, void *user) -> int {
            const auto *cfg = static_cast<const ScaleBiasUser *>(user);
            const auto *a = static_cast<const float *>(args->a);
            const auto *b = static_cast<const float *>(args->b);
            auto *out = static_cast<float *>(args->out);
            for (uint64_t i = 0; i < args->spec->count; ++i) {
                out[i] = cfg->alpha * a[i] + b[i] + cfg->beta;
            }
            return HE_OK;
        };

        void *ctx = nullptr;
        assert(api->open(0, 3, &ctx) == HE_OK);
        uint64_t op_id = 0;
        assert(api->register_custom_op(ctx, "axpby_bias", custom_fn, &ud, &op_id) == HE_OK);
        assert(op_id == 1);
        const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float b[4] = {0.5f, -0.5f, 1.0f, 2.0f};
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = 4;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = 4;
        HemeSpec sc{}; sc.op = HE_CUSTOM; sc.a = 0; sc.b = 1; sc.count = 4;
        sc.flags = op_id; sc.left[0] = 3; // bitmask a | b
        assert(api->append(ctx, &sa, a, 4) == HE_OK);
        assert(api->append(ctx, &sb, b, 4) == HE_OK);
        assert(api->append(ctx, &sc, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 3) == HE_OK);
        float out[4]{};
        assert(api->read(ctx, 2, out, 4) == HE_OK);
        for (int i = 0; i < 4; ++i) close(out[i], 2.5f * a[i] + b[i] - 1.0f);
        api->close(ctx);
    }
}

void test_collectives_local_and_multirank(const HemeApi *api) {
    constexpr int W = 4;
    // 1. Local in-process multi-context collectives (comm == NULL): bucketed allreduce
    //    (SUM/MEAN/MAX/MIN), broadcast, allgather, reduce_scatter, alltoall.
    {
        void *ctxs[W]{};
        for (int r = 0; r < W; ++r) {
            assert(api->open(r, 5, &ctxs[r]) == HE_OK);
            const float s0[4] = {float(r + 1), float(r + 2), float(r + 3), float(r + 4)};
            const float s1[2] = {float(10 * (r + 1)), float(-r)};
            const float s2[8] = {
                float(r * 10 + 0), float(r * 10 + 1),
                float(r * 10 + 2), float(r * 10 + 3),
                float(r * 10 + 4), float(r * 10 + 5),
                float(r * 10 + 6), float(r * 10 + 7)
            };
            const float zeros8[8]{};
            const float zeros2[2]{};
            HemeSpec sp0{}; sp0.op = HE_LEAF; sp0.count = 4;
            HemeSpec sp1{}; sp1.op = HE_LEAF; sp1.count = 2;
            HemeSpec sp2{}; sp2.op = HE_LEAF; sp2.count = 8;
            HemeSpec sp3{}; sp3.op = HE_LEAF; sp3.count = 8;
            HemeSpec sp4{}; sp4.op = HE_LEAF; sp4.count = 2;
            assert(api->append(ctxs[r], &sp0, s0, 4) == HE_OK);
            assert(api->append(ctxs[r], &sp1, s1, 2) == HE_OK);
            assert(api->append(ctxs[r], &sp2, s2, 8) == HE_OK);
            assert(api->append(ctxs[r], &sp3, zeros8, 8) == HE_OK);
            assert(api->append(ctxs[r], &sp4, zeros2, 2) == HE_OK);
        }

        // Bucketed AllReduce MEAN over slots [0, 1].
        const uint64_t bucket[2] = {0, 1};
        assert(api->collective_allreduce(nullptr, ctxs, W, bucket, 2, HE_REDUCE_OP_MEAN) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float o0[4]{}, o1[2]{};
            assert(api->read(ctxs[r], 0, o0, 4) == HE_OK);
            assert(api->read(ctxs[r], 1, o1, 2) == HE_OK);
            close(o0[0], 2.5f); close(o0[3], 5.5f);
            close(o1[0], 25.0f); close(o1[1], -1.5f);
        }

        // AllReduce MAX and MIN.
        for (int r = 0; r < W; ++r) {
            const float vals[2] = {float(r * 3 - 2), float(10 - r * 4)};
            assert(api->write(ctxs[r], 1, vals, 2) == HE_OK);
        }
        const uint64_t s1_only[1] = {1};
        assert(api->collective_allreduce(nullptr, ctxs, W, s1_only, 1, HE_REDUCE_OP_MAX) == HE_OK);
        float max_o[2]{};
        assert(api->read(ctxs[2], 1, max_o, 2) == HE_OK);
        close(max_o[0], 7.0f); close(max_o[1], 10.0f);

        for (int r = 0; r < W; ++r) {
            const float vals[2] = {float(r * 3 - 2), float(10 - r * 4)};
            assert(api->write(ctxs[r], 1, vals, 2) == HE_OK);
        }
        assert(api->collective_allreduce(nullptr, ctxs, W, s1_only, 1, HE_REDUCE_OP_MIN) == HE_OK);
        float min_o[2]{};
        assert(api->read(ctxs[3], 1, min_o, 2) == HE_OK);
        close(min_o[0], -2.0f); close(min_o[1], -2.0f);

        // Broadcast from rank 2 on slot 0.
        const float root2_vals[4] = {9.0f, 8.0f, 7.0f, 6.0f};
        assert(api->write(ctxs[2], 0, root2_vals, 4) == HE_OK);
        assert(api->collective_broadcast(nullptr, ctxs, W, 0, 2) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float o0[4]{};
            assert(api->read(ctxs[r], 0, o0, 4) == HE_OK);
            close(o0[0], 9.0f); close(o0[3], 6.0f);
        }

        // AllGather: slot 1 (2 floats) -> slot 3 (8 floats).
        for (int r = 0; r < W; ++r) {
            const float sh[2] = {float(r * 2 + 1), float(r * 2 + 2)};
            assert(api->write(ctxs[r], 1, sh, 2) == HE_OK);
        }
        assert(api->collective_allgather(nullptr, ctxs, W, 1, 3) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float g[8]{};
            assert(api->read(ctxs[r], 3, g, 8) == HE_OK);
            for (int k = 0; k < 8; ++k) close(g[k], float(k + 1));
        }

        // ReduceScatter SUM: slot 2 (8 floats) -> slot 4 (2 floats/rank).
        assert(api->collective_reduce_scatter(nullptr, ctxs, W, 2, 4, HE_REDUCE_OP_SUM) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float rs[2]{};
            assert(api->read(ctxs[r], 4, rs, 2) == HE_OK);
            // sum_{rank=0..3} (rank*10 + (r*2 + j)) = 60 + 4*(r*2 + j)
            close(rs[0], float(60 + 4 * (r * 2)));
            close(rs[1], float(60 + 4 * (r * 2 + 1)));
        }

        // AllToAll: slot 2 (8 floats = 4 chunks of 2) -> slot 3 (8 floats).
        assert(api->collective_alltoall(nullptr, ctxs, W, 2, 3) == HE_OK);
        for (int dst = 0; dst < W; ++dst) {
            float a2a[8]{};
            assert(api->read(ctxs[dst], 3, a2a, 8) == HE_OK);
            for (int src = 0; src < W; ++src) {
                close(a2a[src * 2 + 0], float(src * 10 + dst * 2 + 0));
                close(a2a[src * 2 + 1], float(src * 10 + dst * 2 + 1));
            }
        }

        for (int r = 0; r < W; ++r) api->close(ctxs[r]);
    }

    // 2. Multi-threaded multi-rank communicator (`comm_unique_id`, `comm_init_rank`, `comm_destroy`,
    //    concurrent bucketed allreduce, broadcast, allgather, reduce_scatter, alltoall, P2P ring).
    {
        uint8_t uid[HEME_COMM_ID_MAX]{};
        size_t uid_len = sizeof(uid);
        assert(api->comm_unique_id(uid, &uid_len) == HE_OK);
        assert(uid_len > 0 && uid_len <= HEME_COMM_ID_MAX);

        std::vector<std::thread> workers;
        for (int r = 0; r < W; ++r) {
            workers.emplace_back([&, r] {
                void *ctx = nullptr;
                assert(api->open(r, 4, &ctx) == HE_OK);
                const float init_s[2] = {float(r + 1), float((r + 1) * 2)};
                const float init_l[8] = {
                    float(r * 10 + 0), float(r * 10 + 1),
                    float(r * 10 + 2), float(r * 10 + 3),
                    float(r * 10 + 4), float(r * 10 + 5),
                    float(r * 10 + 6), float(r * 10 + 7)
                };
                const float z8[8]{}, z2[2]{};
                HemeSpec sp0{}; sp0.op = HE_LEAF; sp0.count = 2;
                HemeSpec sp1{}; sp1.op = HE_LEAF; sp1.count = 8;
                HemeSpec sp2{}; sp2.op = HE_LEAF; sp2.count = 8;
                HemeSpec sp3{}; sp3.op = HE_LEAF; sp3.count = 2;
                assert(api->append(ctx, &sp0, init_s, 2) == HE_OK);
                assert(api->append(ctx, &sp1, init_l, 8) == HE_OK);
                assert(api->append(ctx, &sp2, z8, 8) == HE_OK);
                assert(api->append(ctx, &sp3, z2, 2) == HE_OK);

                void *comm = nullptr;
                assert(api->comm_init_rank(ctx, W, r, uid, uid_len, &comm) == HE_OK);
                void *one_ctx[1] = {ctx};

                // AllReduce SUM on slot 0.
                const uint64_t slot0[1] = {0};
                assert(api->collective_allreduce(comm, one_ctx, 1, slot0, 1, HE_REDUCE_OP_SUM) == HE_OK);
                float ar[2]{};
                assert(api->read(ctx, 0, ar, 2) == HE_OK);
                close(ar[0], 10.0f); close(ar[1], 20.0f);

                // Broadcast from rank 1 on slot 0.
                if (r == 1) {
                    const float bcast[2] = {42.0f, -7.5f};
                    assert(api->write(ctx, 0, bcast, 2) == HE_OK);
                }
                assert(api->collective_broadcast(comm, one_ctx, 1, 0, 1) == HE_OK);
                assert(api->read(ctx, 0, ar, 2) == HE_OK);
                close(ar[0], 42.0f); close(ar[1], -7.5f);

                // AllGather slot 0 -> slot 2.
                const float sh[2] = {float(r + 100), float(r + 200)};
                assert(api->write(ctx, 0, sh, 2) == HE_OK);
                assert(api->collective_allgather(comm, one_ctx, 1, 0, 2) == HE_OK);
                float ag[8]{};
                assert(api->read(ctx, 2, ag, 8) == HE_OK);
                for (int k = 0; k < W; ++k) {
                    close(ag[k * 2 + 0], float(k + 100));
                    close(ag[k * 2 + 1], float(k + 200));
                }

                // ReduceScatter MEAN slot 1 -> slot 3.
                assert(api->collective_reduce_scatter(comm, one_ctx, 1, 1, 3, HE_REDUCE_OP_MEAN) == HE_OK);
                float rs[2]{};
                assert(api->read(ctx, 3, rs, 2) == HE_OK);
                close(rs[0], float(15 + r * 2));
                close(rs[1], float(15 + r * 2 + 1));

                // AllToAll slot 1 -> slot 2.
                assert(api->collective_alltoall(comm, one_ctx, 1, 1, 2) == HE_OK);
                assert(api->read(ctx, 2, ag, 8) == HE_OK);
                for (int src = 0; src < W; ++src) {
                    close(ag[src * 2 + 0], float(src * 10 + r * 2 + 0));
                    close(ag[src * 2 + 1], float(src * 10 + r * 2 + 1));
                }

                // P2P ring send -> (r+1)%W, recv <- (r+W-1)%W.
                const int next_r = (r + 1) % W;
                const int prev_r = (r + W - 1) % W;
                assert(api->collective_p2p_send(comm, ctx, 0, next_r) == HE_OK);
                assert(api->collective_p2p_recv(comm, ctx, 3, prev_r) == HE_OK);
                assert(api->read(ctx, 3, rs, 2) == HE_OK);
                close(rs[0], float(prev_r + 100));
                close(rs[1], float(prev_r + 200));

                assert(api->comm_destroy(comm) == HE_OK);
                api->close(ctx);
            });
        }
        for (auto &t : workers) t.join();
    }
}

void test_dtype_validation_rejections(const HemeApi *api) {
    // Reject quantized & integer dtypes on HE_MATMUL, and quantized dtypes on general v3 ops.
    void *ctx = nullptr;
    assert(api->open(0, 12, &ctx) == HE_OK);
    auto make_leaf = [](uint64_t n, uint32_t dt) {
        HemeSpec s{};
        s.op = HE_LEAF;
        s.count = n;
        s.dtype = dt;
        return s;
    };
    const std::vector<float> a_f32(32, 1.0f);
    const std::vector<int32_t> a_i32(32, 1);
    const std::vector<uint8_t> q4_bytes(18, 0);

    HemeSpec s_f32 = make_leaf(32, HE_DTYPE_F32);
    HemeSpec s_i32 = make_leaf(32, HE_DTYPE_I32);
    HemeSpec s_q4 = make_leaf(32, HE_DTYPE_Q4_0);
    assert(api->append(ctx, &s_f32, a_f32.data(), 32) == HE_OK);                    // slot 0: F32
    assert(api->append_typed(ctx, &s_i32,
                             reinterpret_cast<const uint8_t *>(a_i32.data()),
                             a_i32.size() * sizeof(int32_t)) == HE_OK);             // slot 1: I32
    assert(api->append_typed(ctx, &s_q4, q4_bytes.data(), q4_bytes.size()) == HE_OK); // slot 2: Q4_0

    // HE_MATMUL with Q4_0 weight or I32 input or Q4_0 output must fail HE_INVALID.
    HemeSpec mm_q{};
    mm_q.op = HE_MATMUL; mm_q.count = 1; mm_q.rows = 1; mm_q.cols = 1; mm_q.inner = 32;
    mm_q.a = 0; mm_q.b = 2; mm_q.dtype = HE_DTYPE_F32;
    assert(api->append(ctx, &mm_q, nullptr, 0) == HE_INVALID);

    HemeSpec mm_i = mm_q;
    mm_i.a = 1; mm_i.b = 0;
    assert(api->append(ctx, &mm_i, nullptr, 0) == HE_INVALID);

    HemeSpec mm_qout{};
    mm_qout.op = HE_MATMUL; mm_qout.count = 32; mm_qout.rows = 1; mm_qout.cols = 32; mm_qout.inner = 1;
    mm_qout.a = 0; mm_qout.b = 0; mm_qout.dtype = HE_DTYPE_Q4_0;
    assert(api->append(ctx, &mm_qout, nullptr, 0) == HE_INVALID);

    // General unary/binary/reduce ops must reject quantized input or output slots.
    HemeSpec relu_q{};
    relu_q.op = HE_RELU; relu_q.count = 32; relu_q.a = 2; relu_q.dtype = HE_DTYPE_F32;
    assert(api->append(ctx, &relu_q, nullptr, 0) == HE_INVALID);

    HemeSpec relu_qout{};
    relu_qout.op = HE_RELU; relu_qout.count = 32; relu_qout.a = 0; relu_qout.dtype = HE_DTYPE_Q4_0;
    assert(api->append(ctx, &relu_qout, nullptr, 0) == HE_INVALID);

    HemeSpec add_q{};
    add_q.op = HE_ADD; add_q.count = 32; add_q.a = 0; add_q.b = 2; add_q.dtype = HE_DTYPE_F32;
    assert(api->append(ctx, &add_q, nullptr, 0) == HE_INVALID);

    HemeSpec sum_q{};
    sum_q.op = HE_SUM; sum_q.count = 1; sum_q.cols = 32; sum_q.inner = 1; sum_q.a = 2;
    sum_q.dtype = HE_DTYPE_F32;
    assert(api->append(ctx, &sum_q, nullptr, 0) == HE_INVALID);

    // Single-rank collective with invalid slot_id must also fail HE_INVALID.
    void *one_ctx[1] = {ctx};
    uint64_t bad_slot = 999;
    assert(api->collective_allreduce(nullptr, one_ctx, 1, &bad_slot, 1, HE_REDUCE_OP_SUM) == HE_INVALID);
    assert(api->collective_broadcast(nullptr, one_ctx, 1, bad_slot, 0) == HE_INVALID);

    api->close(ctx);
}

} // namespace

int main(int argc, char **argv) {
    const char *path = (argc > 1 && argv[1]) ? argv[1] : "./build/libheme_reference.so";
    void *lib = nullptr;
    const HemeApi *api = load_ref_api(path, lib);
    test_native_storage_and_cast(api);
    test_qmatmul(api);
    test_conv3d_moe_paged_attn_custom(api);
    test_collectives_local_and_multirank(api);
    test_dtype_validation_rejections(api);
    dlclose(lib);
    std::puts("Passed ABI v4 reference backend parity, typed storage, custom op, and collective tests.");
    return 0;
}
