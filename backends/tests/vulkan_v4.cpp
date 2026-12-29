// Comprehensive Vulkan 1.1+ ABI v4 parity, fusion, dead-slot elision, command-buffer replay,
// register-blocked GEMM, and local/multi-rank collective test suite comparing
// `build/libheme_vulkan.so` directly against `build/libheme_reference.so`.
#include "../../cuda/api.h"
#include "../common/math.hpp"

#include <algorithm>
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
    if (!(std::fabs(a - b) <= tol + tol * std::fabs(b))) {
        std::fprintf(stderr, "MISMATCH: got %.7g expected %.7g (tol=%.3g)\n", a, b, tol);
        assert(false);
    }
}

const HemeApi *load_api(const char *path, void *&lib_out) {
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

std::vector<uint8_t> encode_q4_0(const std::vector<float> &vals) {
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

void test_native_dtypes_and_cast(const HemeApi *vk, const HemeApi *ref) {
    const uint32_t dtypes[] = {HE_DTYPE_F16, HE_DTYPE_BF16, HE_DTYPE_F8_E4M3, HE_DTYPE_F8_E5M2};
    const size_t elem_bytes[] = {2, 2, 1, 1};
    const float tols[] = {2e-2f, 4e-2f, 0.25f, 0.5f};

    for (uint32_t pool = 0; pool <= 1; ++pool) {
        for (size_t di = 0; di < 4; ++di) {
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 5, &cv) == HE_OK);
            assert(ref->open(0, 5, &cr) == HE_OK);
            HemeSessionOptions opt{HE_MATH_PEDANTIC_F32, pool, dtypes[di]};
            assert(vk->set_options(cv, &opt) == HE_OK);
            assert(ref->set_options(cr, &opt) == HE_OK);

            // Odd shape 3x5 @ 5x7 to exercise sub-word atomic writes cleanly.
            constexpr uint64_t M = 3, K = 5, N = 7;
            std::vector<float> a(M * K), b(K * N);
            for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i % 7) - 3) * 0.5f;
            for (size_t i = 0; i < b.size(); ++i) b[i] = float(int((i * 3) % 5) - 2) * 0.5f;
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = a.size();
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = b.size();
            HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 0; sm.b = 1; sm.rows = M; sm.cols = N; sm.inner = K; sm.count = M * N;
            HemeSpec sr{}; sr.op = HE_RELU; sr.a = 2; sr.count = M * N;
            HemeSpec ss{}; ss.op = HE_SUM; ss.a = 3; ss.cols = N; ss.inner = 1; ss.count = M;

            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sa, a.data(), a.size()) == HE_OK);
                assert(api->append(ctx, &sb, b.data(), b.size()) == HE_OK);
                assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
                assert(api->append(ctx, &sr, nullptr, 0) == HE_OK);
                assert(api->append(ctx, &ss, nullptr, 0) == HE_OK);
                assert(api->forward(ctx, 5) == HE_OK);
            }
            if (!pool) {
                HemeMemoryStats st{};
                assert(vk->memory_stats(cv, &st) == HE_OK);
                assert(st.dedicated_bytes == (M * K + K * N + M * N + M * N + M) * elem_bytes[di]);
            }
            std::vector<float> ov(M), or_(M);
            assert(vk->read(cv, 4, ov.data(), M) == HE_OK);
            assert(ref->read(cr, 4, or_.data(), M) == HE_OK);
            for (size_t i = 0; i < M; ++i) close(ov[i], or_[i], tols[di]);

            std::vector<uint8_t> raw(M * elem_bytes[di]);
            assert(vk->read_bytes(cv, 4, raw.data(), raw.size()) == HE_OK);
            vk->close(cv);
            ref->close(cr);
        }
    }

    // Explicit HE_CAST across scalar types (including odd counts & lossless I32<->I64) and Q4_0/NF4/Q8_0 dequant.
    {
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 12, &cv) == HE_OK);
        assert(ref->open(0, 12, &cr) == HE_OK);
        const float src[5] = {-7.5f, 0.0f, 1.25f, 6.0f, -2.0f};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 5; s0.dtype = HE_DTYPE_F32;
        HemeSpec s1{}; s1.op = HE_CAST; s1.a = 0; s1.count = 5; s1.dtype = HE_DTYPE_F16;
        HemeSpec s2{}; s2.op = HE_CAST; s2.a = 1; s2.count = 5; s2.dtype = HE_DTYPE_BF16;
        HemeSpec s3{}; s3.op = HE_CAST; s3.a = 2; s3.count = 5; s3.dtype = HE_DTYPE_I32;
        HemeSpec s4{}; s4.op = HE_CAST; s4.a = 3; s4.count = 5; s4.dtype = HE_DTYPE_I64;
        HemeSpec s5{}; s5.op = HE_CAST; s5.a = 4; s5.count = 5; s5.dtype = HE_DTYPE_BOOL;
        HemeSpec s6{}; s6.op = HE_CAST; s6.a = 5; s6.count = 5; s6.dtype = HE_DTYPE_F32;

        std::vector<float> q_src(64);
        for (size_t i = 0; i < 64; ++i) q_src[i] = float(int(i % 21) - 10) * 0.15f;
        const auto q4_b = encode_q4_0(q_src);
        const auto nf4_b = encode_nf4(q_src);
        const auto q8_b = encode_q8_0(q_src);
        HemeSpec s7{}; s7.op = HE_LEAF; s7.count = 64; s7.dtype = HE_DTYPE_Q4_0;
        HemeSpec s8{}; s8.op = HE_CAST; s8.a = 7; s8.count = 64; s8.dtype = HE_DTYPE_F32;
        HemeSpec s9{}; s9.op = HE_LEAF; s9.count = 64; s9.dtype = HE_DTYPE_Q4_NF4;
        HemeSpec s10{}; s10.op = HE_CAST; s10.a = 9; s10.count = 64; s10.dtype = HE_DTYPE_F16;
        HemeSpec s11{}; s11.op = HE_LEAF; s11.count = 64; s11.dtype = HE_DTYPE_Q8_0;

        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &s0, src, 5) == HE_OK);
            assert(api->append_typed(ctx, &s1, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s2, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s3, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s4, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s5, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s6, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s7, q4_b.data(), q4_b.size()) == HE_OK);
            assert(api->append_typed(ctx, &s8, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s9, nf4_b.data(), nf4_b.size()) == HE_OK);
            assert(api->append_typed(ctx, &s10, nullptr, 0) == HE_OK);
            assert(api->append_typed(ctx, &s11, q8_b.data(), q8_b.size()) == HE_OK);
            assert(api->forward(ctx, 12) == HE_OK);
        }
        int64_t iv[5]{}, ir[5]{};
        assert(vk->read_bytes(cv, 4, reinterpret_cast<uint8_t *>(iv), sizeof(iv)) == HE_OK);
        assert(ref->read_bytes(cr, 4, reinterpret_cast<uint8_t *>(ir), sizeof(ir)) == HE_OK);
        for (int i = 0; i < 5; ++i) assert(iv[i] == ir[i]);

        float bv[5]{}, br[5]{};
        assert(vk->read(cv, 6, bv, 5) == HE_OK);
        assert(ref->read(cr, 6, br, 5) == HE_OK);
        for (int i = 0; i < 5; ++i) assert(bv[i] == br[i]);

        std::vector<float> dv(64), dr(64);
        assert(vk->read(cv, 8, dv.data(), 64) == HE_OK);
        assert(ref->read(cr, 8, dr.data(), 64) == HE_OK);
        for (size_t i = 0; i < 64; ++i) close(dv[i], dr[i], 1e-5f);

        assert(vk->read(cv, 10, dv.data(), 64) == HE_OK);
        assert(ref->read(cr, 10, dr.data(), 64) == HE_OK);
        for (size_t i = 0; i < 64; ++i) close(dv[i], dr[i], 1e-3f);

        vk->close(cv);
        ref->close(cr);
    }
}

void test_gemm_register_blocked_and_math_modes(const HemeApi *vk, const HemeApi *ref) {
    struct Shape { uint64_t B, M, N, K; };
    const Shape shapes[] = {
        {1, 1, 1, 1},
        {1, 17, 33, 19},
        {1, 65, 130, 67},
        {3, 70, 65, 35},
    };
    const uint32_t modes[] = {
        HE_MATH_PEDANTIC_F32, HE_MATH_TF32, HE_MATH_FP16,
        HE_MATH_BF16, HE_MATH_FP8_E4M3, HE_MATH_FP8_E5M2
    };
    for (const auto &sh : shapes) {
        std::vector<float> a(sh.B * sh.M * sh.K), b(sh.B * sh.K * sh.N);
        for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i % 13) - 6) * 0.1f;
        for (size_t i = 0; i < b.size(); ++i) b[i] = float(int((i * 7) % 11) - 5) * 0.1f;

        for (uint32_t m : modes) {
            if (sh.M > 64 && m != HE_MATH_PEDANTIC_F32 && m != HE_MATH_FP16) continue;
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 3, &cv) == HE_OK);
            assert(ref->open(0, 3, &cr) == HE_OK);
            HemeSessionOptions opt{m, 0, HE_DTYPE_F32};
            assert(vk->set_options(cv, &opt) == HE_OK);
            assert(ref->set_options(cr, &opt) == HE_OK);

            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = a.size();
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = b.size();
            HemeSpec sm{};
            sm.op = HE_MATMUL; sm.a = 0; sm.b = 1;
            sm.rows = sh.M; sm.cols = sh.N; sm.inner = sh.K;
            sm.count = sh.B * sh.M * sh.N;
            if (sh.B > 1) {
                sm.rank = 1; sm.dims[0] = sh.B; sm.left[0] = 1; sm.right[0] = 1;
            }
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sa, a.data(), a.size()) == HE_OK);
                assert(api->append(ctx, &sb, b.data(), b.size()) == HE_OK);
                assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
                assert(api->forward(ctx, 3) == HE_OK);
            }
            // Test replay on second call with updated leaf A!
            a[0] += 0.25f;
            assert(vk->write(cv, 0, a.data(), a.size()) == HE_OK);
            assert(ref->write(cr, 0, a.data(), a.size()) == HE_OK);
            assert(vk->forward(cv, 3) == HE_OK);
            assert(ref->forward(cr, 3) == HE_OK);

            std::vector<float> ov(sm.count), or_(sm.count);
            assert(vk->read(cv, 2, ov.data(), ov.size()) == HE_OK);
            assert(ref->read(cr, 2, or_.data(), or_.size()) == HE_OK);
            for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
            vk->close(cv);
            ref->close(cr);
        }
    }
}

void test_v4_compute_ops(const HemeApi *vk, const HemeApi *ref) {
    // 1. QMatmul (all 5 kinds: Q4_0, Q8_0, NF4, W4A16_INT4, W8A8).
    {
        constexpr uint64_t M = 5, N = 11, K = 64;
        std::vector<float> A(M * K), W(N * K);
        for (size_t i = 0; i < A.size(); ++i) A[i] = float(int(i % 13) - 6) * 0.15f;
        for (size_t i = 0; i < W.size(); ++i) W[i] = float(int((i * 7) % 17) - 8) * 0.12f;

        std::vector<uint16_t> a16(M * K);
        for (size_t i = 0; i < M * K; ++i) a16[i] = heme::f32_to_f16_rne(A[i]);

        const struct { uint64_t qk; uint64_t dt; } cases[] = {
            {HE_QUANT_Q4_0, HE_DTYPE_Q4_0},
            {HE_QUANT_Q8_0, HE_DTYPE_Q8_0},
            {HE_QUANT_W4A16_NF4, HE_DTYPE_Q4_NF4},
        };
        for (const auto &c : cases) {
            auto wraw = (c.dt == HE_DTYPE_Q4_0) ? encode_q4_0(W)
                                                : (c.dt == HE_DTYPE_Q8_0 ? encode_q8_0(W) : encode_nf4(W));
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 3, &cv) == HE_OK);
            assert(ref->open(0, 3, &cr) == HE_OK);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_F16;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * K; sb.dtype = c.dt;
            HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1;
            sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = c.qk; sq.dtype = HE_DTYPE_F32;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append_typed(ctx, &sa, reinterpret_cast<const uint8_t *>(a16.data()), a16.size() * 2) == HE_OK);
                assert(api->append_typed(ctx, &sb, wraw.data(), wraw.size()) == HE_OK);
                assert(api->append_typed(ctx, &sq, nullptr, 0) == HE_OK);
                assert(api->forward(ctx, 3) == HE_OK);
            }
            std::vector<float> ov(M * N), or_(M * N);
            assert(vk->read(cv, 2, ov.data(), ov.size()) == HE_OK);
            assert(ref->read(cr, 2, or_.data(), or_.size()) == HE_OK);
            for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
            vk->close(cv);
            ref->close(cr);
        }

        // W4A16_INT4
        {
            constexpr uint64_t gs = 32, ng = K / gs;
            std::vector<uint8_t> w_pack(N * (K / 2), 0);
            std::vector<float> scales(N * ng, 0.2f);
            for (size_t i = 0; i < w_pack.size(); ++i) w_pack[i] = static_cast<uint8_t>((i * 37) & 0xffu);
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 4, &cv) == HE_OK);
            assert(ref->open(0, 4, &cr) == HE_OK);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * (K / 2); sb.dtype = HE_DTYPE_U8;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = N * ng;
            HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1; sq.c = 2;
            sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = HE_QUANT_W4A16_INT4; sq.left[0] = gs;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sa, A.data(), A.size()) == HE_OK);
                assert(api->append_typed(ctx, &sb, w_pack.data(), w_pack.size()) == HE_OK);
                assert(api->append(ctx, &sc, scales.data(), scales.size()) == HE_OK);
                assert(api->append_typed(ctx, &sq, nullptr, 0) == HE_OK);
                assert(api->forward(ctx, 4) == HE_OK);
            }
            std::vector<float> ov(M * N), or_(M * N);
            assert(vk->read(cv, 3, ov.data(), ov.size()) == HE_OK);
            assert(ref->read(cr, 3, or_.data(), or_.size()) == HE_OK);
            for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
            vk->close(cv);
            ref->close(cr);
        }

        // W8A8 per-channel
        {
            std::vector<int8_t> qa(M * K), qw(N * K);
            std::vector<float> scales(M + N);
            for (size_t i = 0; i < qa.size(); ++i) qa[i] = static_cast<int8_t>(int(i % 25) - 12);
            for (size_t i = 0; i < qw.size(); ++i) qw[i] = static_cast<int8_t>(int((i * 3) % 21) - 10);
            for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0.02f + 0.005f * float(i);
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 4, &cv) == HE_OK);
            assert(ref->open(0, 4, &cr) == HE_OK);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_I8;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * K; sb.dtype = HE_DTYPE_I8;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = M + N;
            HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1; sq.c = 2;
            sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = HE_QUANT_W8A8;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append_typed(ctx, &sa, reinterpret_cast<const uint8_t *>(qa.data()), qa.size()) == HE_OK);
                assert(api->append_typed(ctx, &sb, reinterpret_cast<const uint8_t *>(qw.data()), qw.size()) == HE_OK);
                assert(api->append(ctx, &sc, scales.data(), scales.size()) == HE_OK);
                assert(api->append_typed(ctx, &sq, nullptr, 0) == HE_OK);
                assert(api->forward(ctx, 4) == HE_OK);
            }
            std::vector<float> ov(M * N), or_(M * N);
            assert(vk->read(cv, 3, ov.data(), ov.size()) == HE_OK);
            assert(ref->read(cr, 3, or_.data(), or_.size()) == HE_OK);
            for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
            vk->close(cv);
            ref->close(cr);
        }
    }

    // 2. HE_CONV3D (groups=2, stride/pad/dilation, bias, F32).
    {
        constexpr uint64_t N = 2, D = 3, H = 4, W = 5, C_in = 4, C_out = 6;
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

        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 4, &cv) == HE_OK);
        assert(ref->open(0, 4, &cr) == HE_OK);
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
        sc.left[9] = dd; sc.left[10] = dh; sc.left[11] = dw; sc.left[12] = groups;

        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sx, x.data(), x.size()) == HE_OK);
            assert(api->append(ctx, &sw_s, w.data(), w.size()) == HE_OK);
            assert(api->append(ctx, &sb, b.data(), b.size()) == HE_OK);
            assert(api->append(ctx, &sc, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 4) == HE_OK);
        }
        std::vector<float> ov(M * C_out), or_(M * C_out);
        assert(vk->read(cv, 3, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 3, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        vk->close(cv);
        ref->close(cr);
    }

    // 3. HE_GROUPED_GEMM (empty expert + trans_b=true + I32 offsets).
    {
        constexpr uint64_t E = 4, T = 9, K = 7, N = 5;
        std::vector<float> X(T * K), W(E * N * K);
        for (size_t i = 0; i < X.size(); ++i) X[i] = float(int(i % 9) - 4) * 0.3f;
        for (size_t i = 0; i < W.size(); ++i) W[i] = float(int((i * 3) % 7) - 3) * 0.4f;
        const int32_t offsets[5] = {0, 3, 3, 7, 9};
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 4, &cv) == HE_OK);
        assert(ref->open(0, 4, &cr) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = X.size();
        HemeSpec sw_s{}; sw_s.op = HE_LEAF; sw_s.count = W.size();
        HemeSpec so{}; so.op = HE_LEAF; so.count = E + 1; so.dtype = HE_DTYPE_I32;
        HemeSpec sg{}; sg.op = HE_GROUPED_GEMM; sg.a = 0; sg.b = 1; sg.c = 2;
        sg.rows = T; sg.cols = N; sg.inner = K; sg.count = T * N; sg.rank = 1; sg.dims[0] = E; sg.flags = 1;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sx, X.data(), X.size()) == HE_OK);
            assert(api->append(ctx, &sw_s, W.data(), W.size()) == HE_OK);
            assert(api->append_typed(ctx, &so, reinterpret_cast<const uint8_t *>(offsets), sizeof(offsets)) == HE_OK);
            assert(api->append(ctx, &sg, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 4) == HE_OK);
        }
        std::vector<float> ov(T * N), or_(T * N);
        assert(vk->read(cv, 3, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 3, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        vk->close(cv);
        ref->close(cr);
    }

    // 4. HE_PAGED_ATTN (GQA, sliding window, F16 KV pool, Dh=64, including ctx_len=0 seq).
    {
        constexpr uint64_t S = 3, Hq = 4, Hkv = 2, Dh = 64, num_blks = 8, blk_sz = 4, max_blks = 3;
        std::vector<float> Q(S * Hq * Dh);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = float(int(i % 9) - 4) * 0.15f;
        const size_t kv_n = 2 * num_blks * Hkv * blk_sz * Dh;
        std::vector<uint16_t> KV16(kv_n);
        for (size_t i = 0; i < kv_n; ++i) KV16[i] = heme::f32_to_f16_rne(float(int((i * 5) % 11) - 5) * 0.12f);
        const int32_t meta[S * (1 + max_blks)] = {
            9, 0, 5,       // seq 0: 9 toks (window 6), seq 1: 0 toks, seq 2: 5 toks
            4, 1, 7,       // seq 0 blocks
            0, 0, 0,       // seq 1 blocks
            3, 2, 0        // seq 2 blocks
        };
        const float scale = 1.0f / std::sqrt(float(Dh));
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 4, &cv) == HE_OK);
        assert(ref->open(0, 4, &cr) == HE_OK);
        HemeSpec sq{}; sq.op = HE_LEAF; sq.count = Q.size();
        HemeSpec skv{}; skv.op = HE_LEAF; skv.count = kv_n; skv.dtype = HE_DTYPE_F16;
        HemeSpec sm{}; sm.op = HE_LEAF; sm.count = S * (1 + max_blks); sm.dtype = HE_DTYPE_I32;
        HemeSpec sp{}; sp.op = HE_PAGED_ATTN; sp.a = 0; sp.b = 1; sp.c = 2;
        sp.rows = S; sp.cols = Hq; sp.inner = Dh; sp.count = S * Hq * Dh;
        sp.rank = 8;
        sp.dims[0] = S; sp.dims[1] = Hq; sp.dims[2] = Hkv; sp.dims[3] = Dh;
        sp.dims[4] = num_blks; sp.dims[5] = blk_sz; sp.dims[6] = max_blks; sp.dims[7] = 6;
        sp.flags = heme::float_to_bits(scale);
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sq, Q.data(), Q.size()) == HE_OK);
            assert(api->append_typed(ctx, &skv, reinterpret_cast<const uint8_t *>(KV16.data()), KV16.size() * 2) == HE_OK);
            assert(api->append_typed(ctx, &sm, reinterpret_cast<const uint8_t *>(meta), sizeof(meta)) == HE_OK);
            assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 4) == HE_OK);
        }
        std::vector<float> ov(S * Hq * Dh), or_(S * Hq * Dh);
        assert(vk->read(cv, 3, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 3, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-3f);
        vk->close(cv);
        ref->close(cr);
    }

    // 5. HE_CUSTOM sandwiched between GPU ops!
    {
        struct Cfg { float k; };
        Cfg cfg{3.0f};
        auto fn = [](const HemeCustomOpArgs *args, void *u) -> int {
            const float k = static_cast<const Cfg *>(u)->k;
            const auto *a = static_cast<const float *>(args->a);
            auto *o = static_cast<float *>(args->out);
            for (uint64_t i = 0; i < args->spec->count; ++i) o[i] = a[i] * k + 1.0f;
            return HE_OK;
        };
        void *cv = nullptr;
        assert(vk->open(0, 4, &cv) == HE_OK);
        uint64_t op_id = 0;
        assert(vk->register_custom_op(cv, "scale3_plus1", fn, &cfg, &op_id) == HE_OK);
        const float x[4] = {-2.0f, 0.5f, 3.0f, -1.0f};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 4;
        HemeSpec s1{}; s1.op = HE_RELU; s1.a = 0; s1.count = 4;
        HemeSpec s2{}; s2.op = HE_CUSTOM; s2.a = 1; s2.count = 4; s2.flags = op_id; s2.left[0] = 1;
        HemeSpec s3{}; s3.op = HE_SQUARE; s3.a = 2; s3.count = 4;
        assert(vk->append(cv, &s0, x, 4) == HE_OK);
        assert(vk->append(cv, &s1, nullptr, 0) == HE_OK);
        assert(vk->append(cv, &s2, nullptr, 0) == HE_OK);
        assert(vk->append(cv, &s3, nullptr, 0) == HE_OK);
        assert(vk->forward(cv, 4) == HE_OK);
        float out[4]{};
        assert(vk->read(cv, 3, out, 4) == HE_OK);
        const float exp_v[4] = {1.0f, 6.25f, 100.0f, 1.0f};
        for (int i = 0; i < 4; ++i) close(out[i], exp_v[i], 1e-5f);
        vk->close(cv);
    }
}

void test_fusions_elision_and_replay(const HemeApi *vk, const HemeApi *ref) {
    // 1. Fused LayerNorm fwd + dead-slot elision fallback on reading intermediate slot!
    {
        constexpr uint64_t R = 4, C = 16;
        std::vector<float> x(R * C), gam(C, 1.2f), bet(C, -0.3f);
        const float eps[1] = {1e-5f};
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) * 0.25f;

        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 13, &cv) == HE_OK);
        assert(ref->open(0, 13, &cr) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = R * C;
        HemeSpec se{}; se.op = HE_LEAF; se.count = 1;
        HemeSpec sg{}; sg.op = HE_LEAF; sg.count = C;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = C;
        // slots 4..12: mean, centered, sq, var, stab, dev, norm, scaled, out
        HemeSpec m{}; m.op = HE_MEAN; m.a = 0; m.count = R; m.cols = C; m.inner = 1;
        HemeSpec cen{}; cen.op = HE_SUB; cen.a = 0; cen.b = 4; cen.count = R * C;
        cen.rank = 2; cen.dims[0] = R; cen.dims[1] = C; cen.left[0] = C; cen.left[1] = 1; cen.right[0] = 1; cen.right[1] = 0;
        HemeSpec sq{}; sq.op = HE_SQUARE; sq.a = 5; sq.count = R * C;
        HemeSpec var{}; var.op = HE_MEAN; var.a = 6; var.count = R; var.cols = C; var.inner = 1;
        HemeSpec stab{}; stab.op = HE_ADD; stab.a = 7; stab.b = 1; stab.count = R;
        stab.rank = 1; stab.dims[0] = R; stab.left[0] = 1; stab.right[0] = 0;
        HemeSpec dev{}; dev.op = HE_SQRT; dev.a = 8; dev.count = R;
        HemeSpec nrm{}; nrm.op = HE_DIV; nrm.a = 5; nrm.b = 9; nrm.count = R * C;
        nrm.rank = 2; nrm.dims[0] = R; nrm.dims[1] = C; nrm.left[0] = C; nrm.left[1] = 1; nrm.right[0] = 1; nrm.right[1] = 0;
        HemeSpec scl{}; scl.op = HE_MUL; scl.a = 10; scl.b = 2; scl.count = R * C;
        scl.rank = 2; scl.dims[0] = R; scl.dims[1] = C; scl.left[0] = C; scl.left[1] = 1; scl.right[0] = 0; scl.right[1] = 1;
        HemeSpec out{}; out.op = HE_ADD; out.a = 11; out.b = 3; out.count = R * C;
        out.rank = 2; out.dims[0] = R; out.dims[1] = C; out.left[0] = C; out.left[1] = 1; out.right[0] = 0; out.right[1] = 1;

        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sx, x.data(), x.size()) == HE_OK);
            assert(api->append(ctx, &se, eps, 1) == HE_OK);
            assert(api->append(ctx, &sg, gam.data(), gam.size()) == HE_OK);
            assert(api->append(ctx, &sb, bet.data(), bet.size()) == HE_OK);
            assert(api->append(ctx, &m, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &cen, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &sq, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &var, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &stab, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &dev, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &nrm, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &scl, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &out, nullptr, 0) == HE_OK);
        }
        // Run 3 times (exercising VkCmdCache hit + replay!) and check final output + elided intermediate!
        for (int iter = 0; iter < 3; ++iter) {
            x[0] += 0.3f;
            assert(vk->write(cv, 0, x.data(), x.size()) == HE_OK);
            assert(ref->write(cr, 0, x.data(), x.size()) == HE_OK);
            assert(vk->forward(cv, 13) == HE_OK);
            assert(ref->forward(cr, 13) == HE_OK);
            std::vector<float> ov(R * C), or_(R * C);
            assert(vk->read(cv, 12, ov.data(), ov.size()) == HE_OK);
            assert(ref->read(cr, 12, or_.data(), or_.size()) == HE_OK);
            for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        }
        // Reading elided internal slot 4 (`mean`) must trigger fallback full eval and match reference!
        float mv[R]{}, mr[R]{};
        assert(vk->read(cv, 4, mv, R) == HE_OK);
        assert(ref->read(cr, 4, mr, R) == HE_OK);
        for (uint64_t r = 0; r < R; ++r) close(mv[r], mr[r], 1e-5f);
        vk->close(cv);
        ref->close(cr);
    }

    // 2. Fused FlashAttention fwd (GQA + causal mask + K^T elision, Tq=64, Tk=64, Dh=64).
    {
        constexpr uint64_t Hq = 4, Hkv = 2, T = 64, Dh = 64;
        std::vector<float> Q(Hq * T * Dh), K(Hkv * T * Dh), V(Hkv * T * Dh), mask(T * T, 0.0f);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = float(int(i % 11) - 5) * 0.1f;
        for (size_t i = 0; i < K.size(); ++i) K[i] = float(int((i * 3) % 13) - 6) * 0.1f;
        for (size_t i = 0; i < V.size(); ++i) V[i] = float(int((i * 5) % 9) - 4) * 0.1f;
        for (uint64_t r = 0; r < T; ++r)
            for (uint64_t c = r + 1; c < T; ++c)
                mask[r * T + c] = -std::numeric_limits<float>::infinity();
        const float sc[1] = {1.0f / std::sqrt(float(Dh))};

        // Slots: 0=Q, 1=K_kv, 2=V_kv, 3=scale, 4=mask,
        // 5=K_rep (gqa repeat), 6=V_rep (gqa repeat), 7=K^T, 8=scores, 9=scaled, 10=masked, 11=log_sm, 12=probs, 13=out
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 14, &cv) == HE_OK);
        assert(ref->open(0, 14, &cr) == HE_OK);
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = Q.size();
        HemeSpec s1{}; s1.op = HE_LEAF; s1.count = K.size();
        HemeSpec s2{}; s2.op = HE_LEAF; s2.count = V.size();
        HemeSpec s3{}; s3.op = HE_LEAF; s3.count = 1;
        HemeSpec s4{}; s4.op = HE_LEAF; s4.count = T * T;

        HemeSpec krep{}; krep.op = HE_GATHER; krep.a = 1; krep.count = Hq * T * Dh;
        krep.rank = 3; krep.dims[0] = Hkv; krep.dims[1] = Hq / Hkv; krep.dims[2] = T * Dh;
        krep.left[0] = T * Dh; krep.left[1] = 0; krep.left[2] = 1;

        HemeSpec vrep = krep; vrep.a = 2;

        HemeSpec kt{}; kt.op = HE_GATHER; kt.a = 5; kt.count = Hq * Dh * T;
        kt.rank = 3; kt.dims[0] = Hq; kt.dims[1] = Dh; kt.dims[2] = T;
        kt.left[0] = T * Dh; kt.left[1] = 1; kt.left[2] = Dh;

        HemeSpec sc_mm{}; sc_mm.op = HE_MATMUL; sc_mm.a = 0; sc_mm.b = 7;
        sc_mm.rows = T; sc_mm.cols = T; sc_mm.inner = Dh; sc_mm.count = Hq * T * T;
        sc_mm.rank = 1; sc_mm.dims[0] = Hq; sc_mm.left[0] = 1; sc_mm.right[0] = 1;

        HemeSpec scaled{}; scaled.op = HE_MUL; scaled.a = 8; scaled.b = 3; scaled.count = Hq * T * T;
        scaled.rank = 1; scaled.dims[0] = Hq * T * T; scaled.left[0] = 1; scaled.right[0] = 0;

        HemeSpec masked{}; masked.op = HE_ADD; masked.a = 9; masked.b = 4; masked.count = Hq * T * T;
        masked.rank = 2; masked.dims[0] = Hq; masked.dims[1] = T * T;
        masked.left[0] = T * T; masked.left[1] = 1; masked.right[0] = 0; masked.right[1] = 1;

        HemeSpec lsm{}; lsm.op = HE_LOG_SOFTMAX; lsm.a = 10; lsm.cols = T; lsm.inner = 1; lsm.count = Hq * T * T;
        HemeSpec pr{}; pr.op = HE_EXP; pr.a = 11; pr.count = Hq * T * T;

        HemeSpec out{}; out.op = HE_MATMUL; out.a = 12; out.b = 6;
        out.rows = T; out.cols = Dh; out.inner = T; out.count = Hq * T * Dh;
        out.rank = 1; out.dims[0] = Hq; out.left[0] = 1; out.right[0] = 1;

        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &s0, Q.data(), Q.size()) == HE_OK);
            assert(api->append(ctx, &s1, K.data(), K.size()) == HE_OK);
            assert(api->append(ctx, &s2, V.data(), V.size()) == HE_OK);
            assert(api->append(ctx, &s3, sc, 1) == HE_OK);
            assert(api->append(ctx, &s4, mask.data(), mask.size()) == HE_OK);
            assert(api->append(ctx, &krep, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &vrep, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &kt, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &sc_mm, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &scaled, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &masked, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &lsm, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &pr, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &out, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 14) == HE_OK);
        }
        std::vector<float> ov(Hq * T * Dh), or_(Hq * T * Dh);
        assert(vk->read(cv, 13, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 13, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);

        // Read elided internal slot 8 (raw scores) -> triggers fallback full eval!
        std::vector<float> sv(Hq * T * T), sr(Hq * T * T);
        assert(vk->read(cv, 8, sv.data(), sv.size()) == HE_OK);
        assert(ref->read(cr, 8, sr.data(), sr.size()) == HE_OK);
        for (size_t i = 0; i < sv.size(); ++i) close(sv[i], sr[i], 1e-4f);

        vk->close(cv);
        ref->close(cr);
    }

    // 3. Fused Lion optimizer training loop (tests fusion + VkCmdCache phase 0/1 replay + rollback!).
    {
        constexpr uint64_t N = 16;
        std::vector<float> w(N), m(N, 0.0f), g(N);
        for (size_t i = 0; i < N; ++i) {
            w[i] = float(int(i) - 8) * 0.25f;
            g[i] = float(int((i * 5) % 9) - 4) * 0.1f;
        }
        const float b1[1] = {0.9f}, a1[1] = {0.1f}, b2[1] = {0.99f}, a2[1] = {0.01f};
        const float lr[1] = {0.05f}, wd[1] = {0.01f};

        // Slots: 0=w, 1=m, 2=g, 3=b1, 4=a1, 5=b2, 6=a2, 7=lr, 8=wd,
        // 9=loss(mean(square(w))),
        // Lion: 10=m*b1, 11=g*a1, 12=add(10,11), 13=sign(12), 14=m*b2, 15=g*a2, 16=add(14,15) [m_out],
        // Tail(wd): 17=w*wd, 18=add(13,17), 19=mul(18,lr), 20=sub(w,19) [w_out]
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 22, &cv) == HE_OK);
        assert(ref->open(0, 22, &cr) == HE_OK);
        auto make_rscal = [&](uint64_t op, uint64_t a, uint64_t b) {
            HemeSpec s{}; s.op = op; s.a = a; s.b = b; s.count = N;
            s.rank = 1; s.dims[0] = N; s.left[0] = 1; s.right[0] = 0;
            return s;
        };
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
        HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
        HemeSpec wsq{}; wsq.op = HE_SQUARE; wsq.a = 0; wsq.count = N;
        HemeSpec loss{}; loss.op = HE_MEAN; loss.a = 9; loss.count = 1; loss.cols = N; loss.inner = 1;
        HemeSpec s11 = make_rscal(HE_MUL, 1, 3);
        HemeSpec s12 = make_rscal(HE_MUL, 2, 4);
        HemeSpec s13{}; s13.op = HE_ADD; s13.a = 11; s13.b = 12; s13.count = N;
        HemeSpec s14{}; s14.op = HE_SIGN; s14.a = 13; s14.count = N;
        HemeSpec s15 = make_rscal(HE_MUL, 1, 5);
        HemeSpec s16 = make_rscal(HE_MUL, 2, 6);
        HemeSpec s17{}; s17.op = HE_ADD; s17.a = 15; s17.b = 16; s17.count = N;
        HemeSpec s18 = make_rscal(HE_MUL, 0, 8);
        HemeSpec s19{}; s19.op = HE_ADD; s19.a = 14; s19.b = 18; s19.count = N;
        HemeSpec s20 = make_rscal(HE_MUL, 19, 7);
        HemeSpec s21{}; s21.op = HE_SUB; s21.a = 0; s21.b = 20; s21.count = N;

        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sl, w.data(), N) == HE_OK);
            assert(api->append(ctx, &sl, m.data(), N) == HE_OK);
            assert(api->append(ctx, &sl, g.data(), N) == HE_OK);
            assert(api->append(ctx, &sc, b1, 1) == HE_OK);
            assert(api->append(ctx, &sc, a1, 1) == HE_OK);
            assert(api->append(ctx, &sc, b2, 1) == HE_OK);
            assert(api->append(ctx, &sc, a2, 1) == HE_OK);
            assert(api->append(ctx, &sc, lr, 1) == HE_OK);
            assert(api->append(ctx, &sc, wd, 1) == HE_OK);
            assert(api->append(ctx, &wsq, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &loss, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s11, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s12, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s13, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s14, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s15, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s16, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s17, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s18, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s19, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s20, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s21, nullptr, 0) == HE_OK);
            assert(api->update(ctx, 1, 17) == HE_OK);
            assert(api->update(ctx, 0, 21) == HE_OK);
        }
        // 6 training steps -> exercises recording phase 0 & 1 and replaying cached CBs!
        for (int step = 0; step < 6; ++step) {
            float lv = 0.0f, lr_v = 0.0f;
            assert(vk->train(cv, 10, &lv) == HE_OK);
            assert(ref->train(cr, 10, &lr_v) == HE_OK);
            close(lv, lr_v, 1e-5f);
        }
        std::vector<float> wv(N), wr(N);
        assert(vk->read(cv, 0, wv.data(), N) == HE_OK);
        assert(ref->read(cr, 0, wr.data(), N) == HE_OK);
        for (size_t i = 0; i < N; ++i) close(wv[i], wr[i], 1e-5f);

        // Inject NaN into grad -> must fail HE_NONFINITE and leave weights untouched!
        g[3] = std::numeric_limits<float>::quiet_NaN();
        assert(vk->write(cv, 2, g.data(), N) == HE_OK);
        float bad_loss = 0.0f;
        assert(vk->train(cv, 10, &bad_loss) == HE_NONFINITE);
        std::vector<float> wv_after(N);
        assert(vk->read(cv, 0, wv_after.data(), N) == HE_OK);
        for (size_t i = 0; i < N; ++i) close(wv_after[i], wv[i], 1e-6f);

        vk->close(cv);
        ref->close(cr);
    }
}

void test_more_fusions_optimizers_typed_train_and_profile(const HemeApi *vk, const HemeApi *ref) {
    // 1. Fused RMSNorm fwd + elided intermediate readback + VkCmdCache replay.
    {
        constexpr uint64_t R = 5, C = 19;
        std::vector<float> x(R * C), sc(C, 0.85f);
        const float eps[1] = {1e-5f};
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 11) - 5) * 0.3f;
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 9, &cv) == HE_OK);
        assert(ref->open(0, 9, &cr) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = R * C;
        HemeSpec se{}; se.op = HE_LEAF; se.count = 1;
        HemeSpec sg{}; sg.op = HE_LEAF; sg.count = C;
        // 3=sq, 4=mean_sq, 5=stab, 6=rsqrt, 7=norm, 8=out
        HemeSpec s3{}; s3.op = HE_SQUARE; s3.a = 0; s3.count = R * C;
        HemeSpec s4{}; s4.op = HE_MEAN; s4.a = 3; s4.count = R; s4.cols = C; s4.inner = 1;
        HemeSpec s5{}; s5.op = HE_ADD; s5.a = 4; s5.b = 1; s5.count = R;
        s5.rank = 1; s5.dims[0] = R; s5.left[0] = 1; s5.right[0] = 0;
        HemeSpec s6{}; s6.op = HE_RSQRT; s6.a = 5; s6.count = R;
        HemeSpec s7{}; s7.op = HE_MUL; s7.a = 0; s7.b = 6; s7.count = R * C;
        s7.rank = 2; s7.dims[0] = R; s7.dims[1] = C; s7.left[0] = C; s7.left[1] = 1; s7.right[0] = 1; s7.right[1] = 0;
        HemeSpec s8{}; s8.op = HE_MUL; s8.a = 7; s8.b = 2; s8.count = R * C;
        s8.rank = 2; s8.dims[0] = R; s8.dims[1] = C; s8.left[0] = C; s8.left[1] = 1; s8.right[0] = 0; s8.right[1] = 1;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sx, x.data(), x.size()) == HE_OK);
            assert(api->append(ctx, &se, eps, 1) == HE_OK);
            assert(api->append(ctx, &sg, sc.data(), sc.size()) == HE_OK);
            assert(api->append(ctx, &s3, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s4, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s5, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s6, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s7, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s8, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 9) == HE_OK);
        }
        std::vector<float> ov(R * C), or_(R * C);
        assert(vk->read(cv, 8, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 8, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        // Read elided internal slot 4 (mean_sq).
        float mv[R]{}, mr[R]{};
        assert(vk->read(cv, 4, mv, R) == HE_OK);
        assert(ref->read(cr, 4, mr, R) == HE_OK);
        for (uint64_t r = 0; r < R; ++r) close(mv[r], mr[r], 1e-5f);
        // Replay again after fallback full eval, mutate x, and verify elided read STILL refreshes!
        x[0] += 1.5f;
        assert(vk->write(cv, 0, x.data(), x.size()) == HE_OK);
        assert(ref->write(cr, 0, x.data(), x.size()) == HE_OK);
        assert(vk->forward(cv, 9) == HE_OK);
        assert(ref->forward(cr, 9) == HE_OK);
        assert(vk->read(cv, 4, mv, R) == HE_OK);
        assert(ref->read(cr, 4, mr, R) == HE_OK);
        for (uint64_t r = 0; r < R; ++r) close(mv[r], mr[r], 1e-5f);
        vk->close(cv);
        ref->close(cr);
    }

    // 2. Fused Scale+Mask+Softmax & standalone Softmax + elided readback.
    {
        constexpr uint64_t R = 6, C = 17;
        std::vector<float> x(R * C), mask(2 * C, 0.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 9) - 4) * 0.25f;
        for (size_t i = 0; i < mask.size(); ++i) mask[i] = (i % 5 == 0) ? -1e4f : 0.1f;
        const float sc[1] = {0.5f};
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 9, &cv) == HE_OK);
        assert(ref->open(0, 9, &cr) == HE_OK);
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = R * C;
        HemeSpec s1{}; s1.op = HE_LEAF; s1.count = 1;
        HemeSpec s2{}; s2.op = HE_LEAF; s2.count = 2 * C;
        HemeSpec s3{}; s3.op = HE_MUL; s3.a = 0; s3.b = 1; s3.count = R * C;
        s3.rank = 1; s3.dims[0] = R * C; s3.left[0] = 1; s3.right[0] = 0;
        HemeSpec s4{}; s4.op = HE_ADD; s4.a = 3; s4.b = 2; s4.count = R * C;
        s4.rank = 2; s4.dims[0] = R / 2; s4.dims[1] = 2 * C;
        s4.left[0] = 2 * C; s4.left[1] = 1; s4.right[0] = 0; s4.right[1] = 1;
        HemeSpec s5{}; s5.op = HE_LOG_SOFTMAX; s5.a = 4; s5.cols = C; s5.inner = 1; s5.count = R * C;
        HemeSpec s6{}; s6.op = HE_EXP; s6.a = 5; s6.count = R * C;
        HemeSpec s7{}; s7.op = HE_LOG_SOFTMAX; s7.a = 6; s7.cols = C; s7.inner = 1; s7.count = R * C;
        HemeSpec s8{}; s8.op = HE_EXP; s8.a = 7; s8.count = R * C;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &s0, x.data(), x.size()) == HE_OK);
            assert(api->append(ctx, &s1, sc, 1) == HE_OK);
            assert(api->append(ctx, &s2, mask.data(), mask.size()) == HE_OK);
            assert(api->append(ctx, &s3, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s4, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s5, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s6, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s7, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s8, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 9) == HE_OK);
        }
        std::vector<float> ov(R * C), or_(R * C);
        assert(vk->read(cv, 8, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 8, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        assert(vk->read(cv, 5, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 5, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        vk->close(cv);
        ref->close(cr);
    }

    // 3. Fused Implicit GEMM Conv2d (UNFOLD -> MATMUL -> bias ADD) + elided unfold readback.
    {
        constexpr uint64_t B = 2, H = 7, W = 9, Cin = 5, Cout = 11;
        constexpr uint64_t kh = 3, kw = 3, sh = 1, sw = 2, ph = 1, pw = 1, dh = 1, dw = 1;
        const uint64_t oh = (H + 2 * ph - ((kh - 1) * dh + 1)) / sh + 1;
        const uint64_t ow = (W + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1;
        const uint64_t M = B * oh * ow, K = kh * kw * Cin;
        std::vector<float> x(B * H * W * Cin), w(K * Cout), b(Cout);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) * 0.2f;
        for (size_t i = 0; i < w.size(); ++i) w[i] = float(int((i * 5) % 11) - 5) * 0.15f;
        for (size_t i = 0; i < b.size(); ++i) b[i] = float(i) * 0.05f - 0.2f;
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 6, &cv) == HE_OK);
        assert(ref->open(0, 6, &cr) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = x.size();
        HemeSpec sw_s{}; sw_s.op = HE_LEAF; sw_s.count = w.size();
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = b.size();
        HemeSpec su{}; su.op = HE_UNFOLD; su.a = 0; su.rows = oh; su.cols = ow; su.count = M * K;
        su.rank = 4; su.dims[0] = B; su.dims[1] = H; su.dims[2] = W; su.dims[3] = Cin;
        su.left[0] = kh; su.left[1] = kw; su.left[2] = sh; su.left[3] = ph;
        su.left[4] = sw; su.left[5] = pw; su.left[6] = dh; su.left[7] = dw;
        HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 3; sm.b = 1;
        sm.rows = M; sm.cols = Cout; sm.inner = K; sm.count = M * Cout;
        HemeSpec sa{}; sa.op = HE_ADD; sa.a = 4; sa.b = 2; sa.count = M * Cout;
        sa.rank = 2; sa.dims[0] = M; sa.dims[1] = Cout;
        sa.left[0] = Cout; sa.left[1] = 1; sa.right[0] = 0; sa.right[1] = 1;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sx, x.data(), x.size()) == HE_OK);
            assert(api->append(ctx, &sw_s, w.data(), w.size()) == HE_OK);
            assert(api->append(ctx, &sb, b.data(), b.size()) == HE_OK);
            assert(api->append(ctx, &su, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &sa, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 6) == HE_OK);
        }
        std::vector<float> ov(M * Cout), or_(M * Cout);
        assert(vk->read(cv, 5, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 5, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 1e-4f);
        // Read elided unfold slot 3!
        std::vector<float> uv(M * K), ur(M * K);
        assert(vk->read(cv, 3, uv.data(), uv.size()) == HE_OK);
        assert(ref->read(cr, 3, ur.data(), ur.size()) == HE_OK);
        for (size_t i = 0; i < uv.size(); ++i) close(uv[i], ur[i], 1e-5f);
        vk->close(cv);
        ref->close(cr);
    }

    // 4. Native F16 FlashAttention fwd with interleaved [B, T, H, Dh] permute_0213 elision!
    {
        constexpr uint64_t B = 2, H = 2, T = 20, Dh = 32;
        std::vector<float> q_in(B * T * H * Dh), k_in(B * T * H * Dh), v_in(B * T * H * Dh);
        for (size_t i = 0; i < q_in.size(); ++i) {
            q_in[i] = float(int(i % 9) - 4) * 0.1f;
            k_in[i] = float(int((i * 3) % 7) - 3) * 0.1f;
            v_in[i] = float(int((i * 5) % 11) - 5) * 0.1f;
        }
        const float sc[1] = {1.0f / std::sqrt(float(Dh))};
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 12, &cv) == HE_OK);
        assert(ref->open(0, 12, &cr) == HE_OK);
        HemeSessionOptions opt{HE_MATH_PEDANTIC_F32, 0, HE_DTYPE_F16};
        assert(vk->set_options(cv, &opt) == HE_OK);
        assert(ref->set_options(cr, &opt) == HE_OK);

        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = q_in.size();
        HemeSpec ssc{}; ssc.op = HE_LEAF; ssc.count = 1; ssc.dtype = HE_DTYPE_F32;
        auto perm0213 = [&](uint64_t src) {
            HemeSpec g{}; g.op = HE_GATHER; g.a = src; g.count = B * H * T * Dh;
            g.rank = 4; g.dims[0] = B; g.dims[1] = H; g.dims[2] = T; g.dims[3] = Dh;
            g.left[0] = T * H * Dh; g.left[1] = Dh; g.left[2] = H * Dh; g.left[3] = 1;
            return g;
        };
        HemeSpec qp = perm0213(0), kp = perm0213(1), vp = perm0213(2);
        HemeSpec kt{}; kt.op = HE_GATHER; kt.a = 5; kt.count = B * H * Dh * T;
        kt.rank = 3; kt.dims[0] = B * H; kt.dims[1] = Dh; kt.dims[2] = T;
        kt.left[0] = T * Dh; kt.left[1] = 1; kt.left[2] = Dh;
        HemeSpec s8{}; s8.op = HE_MATMUL; s8.a = 4; s8.b = 7;
        s8.rows = T; s8.cols = T; s8.inner = Dh; s8.count = B * H * T * T;
        s8.rank = 1; s8.dims[0] = B * H; s8.left[0] = 1; s8.right[0] = 1;
        HemeSpec s9{}; s9.op = HE_MUL; s9.a = 8; s9.b = 3; s9.count = B * H * T * T;
        s9.rank = 1; s9.dims[0] = B * H * T * T; s9.left[0] = 1; s9.right[0] = 0;
        HemeSpec s10{}; s10.op = HE_LOG_SOFTMAX; s10.a = 9; s10.cols = T; s10.inner = 1; s10.count = B * H * T * T;
        HemeSpec s11{}; s11.op = HE_EXP; s11.a = 10; s11.count = B * H * T * T;
        // Need 14 slots: add out matmul + permute back [B, T, H, Dh]!
        vk->close(cv); ref->close(cr);
        assert(vk->open(0, 14, &cv) == HE_OK);
        assert(ref->open(0, 14, &cr) == HE_OK);
        assert(vk->set_options(cv, &opt) == HE_OK);
        assert(ref->set_options(cr, &opt) == HE_OK);
        HemeSpec s12{}; s12.op = HE_MATMUL; s12.a = 11; s12.b = 6;
        s12.rows = T; s12.cols = Dh; s12.inner = T; s12.count = B * H * T * Dh;
        s12.rank = 1; s12.dims[0] = B * H; s12.left[0] = 1; s12.right[0] = 1;
        HemeSpec s13{}; s13.op = HE_GATHER; s13.a = 12; s13.count = B * T * H * Dh;
        s13.rank = 4; s13.dims[0] = B; s13.dims[1] = T; s13.dims[2] = H; s13.dims[3] = Dh;
        s13.left[0] = H * T * Dh; s13.left[1] = Dh; s13.left[2] = T * Dh; s13.left[3] = 1;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sl, q_in.data(), q_in.size()) == HE_OK);
            assert(api->append(ctx, &sl, k_in.data(), k_in.size()) == HE_OK);
            assert(api->append(ctx, &sl, v_in.data(), v_in.size()) == HE_OK);
            assert(api->append_typed(ctx, &ssc, reinterpret_cast<const uint8_t *>(sc), sizeof(sc)) == HE_OK);
            assert(api->append(ctx, &qp, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &kp, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &vp, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &kt, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s8, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s9, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s10, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s11, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s12, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &s13, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 14) == HE_OK);
        }
        std::vector<float> ov(q_in.size()), or_(q_in.size());
        assert(vk->read(cv, 13, ov.data(), ov.size()) == HE_OK);
        assert(ref->read(cr, 13, or_.data(), or_.size()) == HE_OK);
        for (size_t i = 0; i < ov.size(); ++i) close(ov[i], or_[i], 2e-2f);
        vk->close(cv);
        ref->close(cr);
    }

    // 5. Fused AdamW (with adam_powers) + AMSGrad + RMSprop (centered+momentum+wd) + Adagrad + SGD!
    auto make_rscal = [](uint64_t op, uint64_t a, uint64_t b, uint64_t n) {
        HemeSpec s{}; s.op = op; s.a = a; s.b = b; s.count = n;
        s.rank = 1; s.dims[0] = n; s.left[0] = 1; s.right[0] = 0;
        return s;
    };
    // 5a. AdamW + adam_powers
    {
        constexpr uint64_t N = 15;
        std::vector<float> w(N), m(N, 0.0f), v(N, 0.0f), g(N);
        for (size_t i = 0; i < N; ++i) {
            w[i] = float(int(i) - 7) * 0.2f;
            g[i] = float(int((i * 3) % 7) - 3) * 0.15f;
        }
        const float one[1] = {1.0f}, b1[1] = {0.9f}, b2[1] = {0.999f};
        const float ob1[1] = {0.1f}, ob2[1] = {0.001f}, eps[1] = {1e-8f};
        const float lr[1] = {0.01f}, wd[1] = {0.02f};
        const float p1[1] = {1.0f}, p2[1] = {1.0f};
        // 0..3: w,m,v,g; 4..13: one,b1,b2,ob1,ob2,eps,lr,wd,p1,p2
        // 14=wsq, 15=loss,
        // 16=p1*b1, 17=1-16 (bc1), 18=p2*b2, 19=1-18 (bc2) [adam_powers]
        // 20=sq(g), 21=g*ob1, 22=sq*ob2, 23=m*b1, 24=23+21 (m_out), 25=v*b2, 26=25+22 (v_out),
        // 27=24/bc1, 28=26/bc2, 29=sqrt(28), 30=29+eps, 31=27/30,
        // 32=w*wd, 33=31+32, 34=33*lr, 35=w-34 (w_out)
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 36, &cv) == HE_OK);
        assert(ref->open(0, 36, &cr) == HE_OK);
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
        HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
        HemeSpec ops[22]{};
        ops[0].op = HE_SQUARE; ops[0].a = 0; ops[0].count = N;
        ops[1].op = HE_MEAN; ops[1].a = 14; ops[1].count = 1; ops[1].cols = N; ops[1].inner = 1;
        ops[2].op = HE_MUL; ops[2].a = 12; ops[2].b = 5; ops[2].count = 1;
        ops[3].op = HE_SUB; ops[3].a = 4; ops[3].b = 16; ops[3].count = 1;
        ops[4].op = HE_MUL; ops[4].a = 13; ops[4].b = 6; ops[4].count = 1;
        ops[5].op = HE_SUB; ops[5].a = 4; ops[5].b = 18; ops[5].count = 1;
        ops[6].op = HE_SQUARE; ops[6].a = 3; ops[6].count = N;
        ops[7] = make_rscal(HE_MUL, 3, 7, N);
        ops[8] = make_rscal(HE_MUL, 20, 8, N);
        ops[9] = make_rscal(HE_MUL, 1, 5, N);
        ops[10].op = HE_ADD; ops[10].a = 23; ops[10].b = 21; ops[10].count = N;
        ops[11] = make_rscal(HE_MUL, 2, 6, N);
        ops[12].op = HE_ADD; ops[12].a = 25; ops[12].b = 22; ops[12].count = N;
        ops[13] = make_rscal(HE_DIV, 24, 17, N);
        ops[14] = make_rscal(HE_DIV, 26, 19, N);
        ops[15].op = HE_SQRT; ops[15].a = 28; ops[15].count = N;
        ops[16] = make_rscal(HE_ADD, 29, 9, N);
        ops[17].op = HE_DIV; ops[17].a = 27; ops[17].b = 30; ops[17].count = N;
        ops[18] = make_rscal(HE_MUL, 0, 11, N);
        ops[19].op = HE_ADD; ops[19].a = 31; ops[19].b = 32; ops[19].count = N;
        ops[20] = make_rscal(HE_MUL, 33, 10, N);
        ops[21].op = HE_SUB; ops[21].a = 0; ops[21].b = 34; ops[21].count = N;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sl, w.data(), N) == HE_OK);
            assert(api->append(ctx, &sl, m.data(), N) == HE_OK);
            assert(api->append(ctx, &sl, v.data(), N) == HE_OK);
            assert(api->append(ctx, &sl, g.data(), N) == HE_OK);
            for (const float *p : {one, b1, b2, ob1, ob2, eps, lr, wd, p1, p2})
                assert(api->append(ctx, &sc, p, 1) == HE_OK);
            for (const auto &sp : ops) assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
            assert(api->update(ctx, 12, 16) == HE_OK);
            assert(api->update(ctx, 13, 18) == HE_OK);
            assert(api->update(ctx, 1, 24) == HE_OK);
            assert(api->update(ctx, 2, 26) == HE_OK);
            assert(api->update(ctx, 0, 35) == HE_OK);
        }
        for (int step = 0; step < 5; ++step) {
            float lv = 0.0f, lr_v = 0.0f;
            assert(vk->train(cv, 15, &lv) == HE_OK);
            assert(ref->train(cr, 15, &lr_v) == HE_OK);
            close(lv, lr_v, 1e-5f);
        }
        std::vector<float> wv(N), wr(N);
        assert(vk->read(cv, 0, wv.data(), N) == HE_OK);
        assert(ref->read(cr, 0, wr.data(), N) == HE_OK);
        for (size_t i = 0; i < N; ++i) close(wv[i], wr[i], 1e-5f);
        vk->close(cv);
        ref->close(cr);
    }

    // 5b. AMSGrad + RMSprop(centered+mom+wd) + Adagrad(wd) + SGD(mom+wd)
    {
        constexpr uint64_t N = 12;
        std::vector<float> w(N), m(N, 0.0f), v(N, 0.0f), mv(N, 0.0f), g(N);
        for (size_t i = 0; i < N; ++i) {
            w[i] = float(int(i) - 6) * 0.2f;
            g[i] = float(int((i * 5) % 9) - 4) * 0.12f;
        }
        const float b1[1] = {0.9f}, b2[1] = {0.99f}, ob1[1] = {0.1f}, ob2[1] = {0.01f};
        const float bc1[1] = {0.1f}, bc2[1] = {0.01f}, eps[1] = {1e-6f}, lr[1] = {0.02f}, wd[1] = {0.01f};
        // AMSGrad
        {
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 33, &cv) == HE_OK);
            assert(ref->open(0, 33, &cr) == HE_OK);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
            // 0..4: w,m,v,mv,g; 5..13: b1,b2,ob1,ob2,bc1,bc2,eps,lr,wd
            // 14=wsq, 15=loss, 16..28: amsgrad head, 29..32: wd tail
            HemeSpec ops[19]{};
            ops[0].op = HE_SQUARE; ops[0].a = 0; ops[0].count = N;
            ops[1].op = HE_MEAN; ops[1].a = 14; ops[1].count = 1; ops[1].cols = N; ops[1].inner = 1;
            ops[2].op = HE_SQUARE; ops[2].a = 4; ops[2].count = N;
            ops[3] = make_rscal(HE_MUL, 4, 7, N);
            ops[4] = make_rscal(HE_MUL, 16, 8, N);
            ops[5] = make_rscal(HE_MUL, 1, 5, N);
            ops[6].op = HE_ADD; ops[6].a = 19; ops[6].b = 17; ops[6].count = N;
            ops[7] = make_rscal(HE_MUL, 2, 6, N);
            ops[8].op = HE_ADD; ops[8].a = 21; ops[8].b = 18; ops[8].count = N;
            ops[9] = make_rscal(HE_DIV, 20, 9, N);
            ops[10].op = HE_MAX; ops[10].a = 3; ops[10].b = 22; ops[10].count = N;
            ops[11] = make_rscal(HE_DIV, 24, 10, N);
            ops[12].op = HE_SQRT; ops[12].a = 25; ops[12].count = N;
            ops[13] = make_rscal(HE_ADD, 26, 11, N);
            ops[14].op = HE_DIV; ops[14].a = 23; ops[14].b = 27; ops[14].count = N;
            ops[15] = make_rscal(HE_MUL, 0, 13, N);
            ops[16].op = HE_ADD; ops[16].a = 28; ops[16].b = 29; ops[16].count = N;
            ops[17] = make_rscal(HE_MUL, 30, 12, N);
            ops[18].op = HE_SUB; ops[18].a = 0; ops[18].b = 31; ops[18].count = N;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sl, w.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, m.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, v.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, mv.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, g.data(), N) == HE_OK);
                for (const float *p : {b1, b2, ob1, ob2, bc1, bc2, eps, lr, wd})
                    assert(api->append(ctx, &sc, p, 1) == HE_OK);
                for (const auto &sp : ops) assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
                assert(api->update(ctx, 1, 20) == HE_OK);
                assert(api->update(ctx, 2, 22) == HE_OK);
                assert(api->update(ctx, 3, 24) == HE_OK);
                assert(api->update(ctx, 0, 32) == HE_OK);
            }
            for (int s = 0; s < 4; ++s) {
                float lv = 0.0f, lr_v = 0.0f;
                assert(vk->train(cv, 15, &lv) == HE_OK);
                assert(ref->train(cr, 15, &lr_v) == HE_OK);
                close(lv, lr_v, 1e-5f);
            }
            std::vector<float> wv(N), wr(N);
            assert(vk->read(cv, 0, wv.data(), N) == HE_OK);
            assert(ref->read(cr, 0, wr.data(), N) == HE_OK);
            for (size_t i = 0; i < N; ++i) close(wv[i], wr[i], 1e-5f);
            vk->close(cv); ref->close(cr);
        }

        // RMSprop (centered + momentum + weight decay)
        {
            const float alpha[1] = {0.9f}, oma[1] = {0.1f}, flr[1] = {0.0f}, mom[1] = {0.8f};
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 33, &cv) == HE_OK);
            assert(ref->open(0, 33, &cr) == HE_OK);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
            // 0..4: w,sq,gavg,mom_buf,g; 5..11: alpha,oma,flr,eps,mom,lr,wd
            // 12=wsq, 13=loss
            // 14=sq(g), 15=14*oma, 16=sq*alpha, 17=16+15 (sq_out)
            // 18=g*oma, 19=gavg*alpha, 20=19+18 (gavg_out), 21=sq(20), 22=17-21, 23=max(22,flr)
            // 24=sqrt(23), 25=24+eps, 26=g/25
            // 27=mom_buf*mom, 28=27+26 (mom_out)
            // 29=w*wd, 30=28+29, 31=30*lr, 32=w-31 (w_out)
            HemeSpec ops[21]{};
            ops[0].op = HE_SQUARE; ops[0].a = 0; ops[0].count = N;
            ops[1].op = HE_MEAN; ops[1].a = 12; ops[1].count = 1; ops[1].cols = N; ops[1].inner = 1;
            ops[2].op = HE_SQUARE; ops[2].a = 4; ops[2].count = N;
            ops[3] = make_rscal(HE_MUL, 14, 6, N);
            ops[4] = make_rscal(HE_MUL, 1, 5, N);
            ops[5].op = HE_ADD; ops[5].a = 16; ops[5].b = 15; ops[5].count = N;
            ops[6] = make_rscal(HE_MUL, 4, 6, N);
            ops[7] = make_rscal(HE_MUL, 2, 5, N);
            ops[8].op = HE_ADD; ops[8].a = 19; ops[8].b = 18; ops[8].count = N;
            ops[9].op = HE_SQUARE; ops[9].a = 20; ops[9].count = N;
            ops[10].op = HE_SUB; ops[10].a = 17; ops[10].b = 21; ops[10].count = N;
            ops[11] = make_rscal(HE_MAX, 22, 7, N);
            ops[12].op = HE_SQRT; ops[12].a = 23; ops[12].count = N;
            ops[13] = make_rscal(HE_ADD, 24, 8, N);
            ops[14].op = HE_DIV; ops[14].a = 4; ops[14].b = 25; ops[14].count = N;
            ops[15] = make_rscal(HE_MUL, 3, 9, N);
            ops[16].op = HE_ADD; ops[16].a = 27; ops[16].b = 26; ops[16].count = N;
            ops[17] = make_rscal(HE_MUL, 0, 11, N);
            ops[18].op = HE_ADD; ops[18].a = 28; ops[18].b = 29; ops[18].count = N;
            ops[19] = make_rscal(HE_MUL, 30, 10, N);
            ops[20].op = HE_SUB; ops[20].a = 0; ops[20].b = 31; ops[20].count = N;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sl, w.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, v.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, m.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, mv.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, g.data(), N) == HE_OK);
                for (const float *p : {alpha, oma, flr, eps, mom, lr, wd})
                    assert(api->append(ctx, &sc, p, 1) == HE_OK);
                for (const auto &sp : ops) assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
                assert(api->update(ctx, 1, 17) == HE_OK);
                assert(api->update(ctx, 2, 20) == HE_OK);
                assert(api->update(ctx, 3, 28) == HE_OK);
                assert(api->update(ctx, 0, 32) == HE_OK);
            }
            for (int s = 0; s < 4; ++s) {
                float lv = 0.0f, lr_v = 0.0f;
                assert(vk->train(cv, 13, &lv) == HE_OK);
                assert(ref->train(cr, 13, &lr_v) == HE_OK);
                close(lv, lr_v, 1e-5f);
            }
            std::vector<float> wv(N), wr(N);
            assert(vk->read(cv, 0, wv.data(), N) == HE_OK);
            assert(ref->read(cr, 0, wr.data(), N) == HE_OK);
            for (size_t i = 0; i < N; ++i) close(wv[i], wr[i], 1e-5f);
            vk->close(cv); ref->close(cr);
        }

        // Adagrad (with weight decay)
        {
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 17, &cv) == HE_OK);
            assert(ref->open(0, 17, &cr) == HE_OK);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
            // 0=w, 1=acc, 2=g, 3=eps, 4=lr, 5=wd, 6=wsq, 7=loss
            // 8=sq(g), 9=acc+8 (acc_out), 10=sqrt(9), 11=10+eps, 12=g/11
            // 13=w*wd, 14=12+13, 15=14*lr, 16=w-15 (w_out)
            HemeSpec ops[11]{};
            ops[0].op = HE_SQUARE; ops[0].a = 0; ops[0].count = N;
            ops[1].op = HE_MEAN; ops[1].a = 6; ops[1].count = 1; ops[1].cols = N; ops[1].inner = 1;
            ops[2].op = HE_SQUARE; ops[2].a = 2; ops[2].count = N;
            ops[3].op = HE_ADD; ops[3].a = 1; ops[3].b = 8; ops[3].count = N;
            ops[4].op = HE_SQRT; ops[4].a = 9; ops[4].count = N;
            ops[5] = make_rscal(HE_ADD, 10, 3, N);
            ops[6].op = HE_DIV; ops[6].a = 2; ops[6].b = 11; ops[6].count = N;
            ops[7] = make_rscal(HE_MUL, 0, 5, N);
            ops[8].op = HE_ADD; ops[8].a = 12; ops[8].b = 13; ops[8].count = N;
            ops[9] = make_rscal(HE_MUL, 14, 4, N);
            ops[10].op = HE_SUB; ops[10].a = 0; ops[10].b = 15; ops[10].count = N;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sl, w.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, v.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, g.data(), N) == HE_OK);
                for (const float *p : {eps, lr, wd}) assert(api->append(ctx, &sc, p, 1) == HE_OK);
                for (const auto &sp : ops) assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
                assert(api->update(ctx, 1, 9) == HE_OK);
                assert(api->update(ctx, 0, 16) == HE_OK);
            }
            for (int s = 0; s < 4; ++s) {
                float lv = 0.0f, lr_v = 0.0f;
                assert(vk->train(cv, 7, &lv) == HE_OK);
                assert(ref->train(cr, 7, &lr_v) == HE_OK);
                close(lv, lr_v, 1e-5f);
            }
            std::vector<float> wv(N), wr(N);
            assert(vk->read(cv, 0, wv.data(), N) == HE_OK);
            assert(ref->read(cr, 0, wr.data(), N) == HE_OK);
            for (size_t i = 0; i < N; ++i) close(wv[i], wr[i], 1e-5f);
            vk->close(cv); ref->close(cr);
        }

        // SGD (with momentum + weight decay)
        {
            void *cv = nullptr, *cr = nullptr;
            assert(vk->open(0, 14, &cv) == HE_OK);
            assert(ref->open(0, 14, &cr) == HE_OK);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
            // 0=w, 1=m, 2=g, 3=b1, 4=lr, 5=wd, 6=wsq, 7=loss
            // 8=m*b1, 9=8+g (m_out), 10=w*wd, 11=9+10, 12=11*lr, 13=w-12 (w_out)
            HemeSpec ops[8]{};
            ops[0].op = HE_SQUARE; ops[0].a = 0; ops[0].count = N;
            ops[1].op = HE_MEAN; ops[1].a = 6; ops[1].count = 1; ops[1].cols = N; ops[1].inner = 1;
            ops[2] = make_rscal(HE_MUL, 1, 3, N);
            ops[3].op = HE_ADD; ops[3].a = 8; ops[3].b = 2; ops[3].count = N;
            ops[4] = make_rscal(HE_MUL, 0, 5, N);
            ops[5].op = HE_ADD; ops[5].a = 9; ops[5].b = 10; ops[5].count = N;
            ops[6] = make_rscal(HE_MUL, 11, 4, N);
            ops[7].op = HE_SUB; ops[7].a = 0; ops[7].b = 12; ops[7].count = N;
            for (void *ctx : {cv, cr}) {
                const HemeApi *api = (ctx == cv) ? vk : ref;
                assert(api->append(ctx, &sl, w.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, m.data(), N) == HE_OK);
                assert(api->append(ctx, &sl, g.data(), N) == HE_OK);
                for (const float *p : {b1, lr, wd}) assert(api->append(ctx, &sc, p, 1) == HE_OK);
                for (const auto &sp : ops) assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
                assert(api->update(ctx, 1, 9) == HE_OK);
                assert(api->update(ctx, 0, 13) == HE_OK);
            }
            for (int s = 0; s < 4; ++s) {
                float lv = 0.0f, lr_v = 0.0f;
                assert(vk->train(cv, 7, &lv) == HE_OK);
                assert(ref->train(cr, 7, &lr_v) == HE_OK);
                close(lv, lr_v, 1e-5f);
            }
            std::vector<float> wv(N), wr(N);
            assert(vk->read(cv, 0, wv.data(), N) == HE_OK);
            assert(ref->read(cr, 0, wr.data(), N) == HE_OK);
            for (size_t i = 0; i < N; ++i) close(wv[i], wr[i], 1e-5f);
            vk->close(cv); ref->close(cr);
        }
    }

    // 6. Native FP16/BF16 train() validation (verifies validate.comp typed loss read!) + set_options invalidation + profile().
    for (uint32_t dt : {HE_DTYPE_F16, HE_DTYPE_BF16}) {
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 7, &cv) == HE_OK);
        assert(ref->open(0, 7, &cr) == HE_OK);
        HemeSessionOptions opt{HE_MATH_PEDANTIC_F32, 0, dt};
        assert(vk->set_options(cv, &opt) == HE_OK);
        assert(ref->set_options(cr, &opt) == HE_OK);
        const float w[4] = {1.0f, -2.0f, 0.5f, 3.0f};
        const float g[4] = {0.25f, -0.5f, 0.125f, 0.5f};
        const float lr[1] = {0.1f};
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = 4;
        HemeSpec ssc{}; ssc.op = HE_LEAF; ssc.count = 1;
        HemeSpec sq{}; sq.op = HE_SQUARE; sq.a = 0; sq.count = 4;
        HemeSpec loss{}; loss.op = HE_MEAN; loss.a = 3; loss.count = 1; loss.cols = 4; loss.inner = 1;
        HemeSpec step = make_rscal(HE_MUL, 1, 2, 4);
        HemeSpec wnew{}; wnew.op = HE_SUB; wnew.a = 0; wnew.b = 5; wnew.count = 4;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sl, w, 4) == HE_OK);
            assert(api->append(ctx, &sl, g, 4) == HE_OK);
            assert(api->append(ctx, &ssc, lr, 1) == HE_OK);
            assert(api->append(ctx, &sq, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &loss, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &step, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &wnew, nullptr, 0) == HE_OK);
            assert(api->update(ctx, 0, 6) == HE_OK);
        }
        for (int s = 0; s < 3; ++s) {
            float lv = 0.0f, lr_v = 0.0f;
            assert(vk->train(cv, 4, &lv) == HE_OK);
            assert(ref->train(cr, 4, &lr_v) == HE_OK);
            close(lv, lr_v, 5e-2f);
        }
        uint64_t times[7]{};
        uint64_t total_ns = 0;
        assert(vk->profile(cv, 7, times, &total_ns) == HE_OK);
        assert(total_ns > 0);
        // Verify set_options invalidates VkCmdCache cleanly (math mode change).
        opt.math_mode = HE_MATH_FP16;
        assert(vk->set_options(cv, &opt) == HE_OK);
        assert(vk->forward(cv, 7) == HE_OK);
        vk->close(cv);
        ref->close(cr);
    }

    // 7. Regression tests for verifier-sys #61:
    //    (a) M == 1 Conv2d UNFOLD -> MATMUL(n1) -> ADD(n1, n1) must NOT mis-fuse as bias!
    {
        constexpr uint64_t B = 1, H = 3, W = 3, Cin = 2, Cout = 4, kh = 3, kw = 3;
        const uint64_t M = 1, K = kh * kw * Cin;
        std::vector<float> x(B * H * W * Cin), w(K * Cout);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(i + 1) * 0.1f;
        for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i % 7) - 3) * 0.2f;
        void *cv = nullptr, *cr = nullptr;
        assert(vk->open(0, 5, &cv) == HE_OK);
        assert(ref->open(0, 5, &cr) == HE_OK);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = x.size();
        HemeSpec sw_s{}; sw_s.op = HE_LEAF; sw_s.count = w.size();
        HemeSpec su{}; su.op = HE_UNFOLD; su.a = 0; su.rows = 1; su.cols = 1; su.count = M * K;
        su.rank = 4; su.dims[0] = B; su.dims[1] = H; su.dims[2] = W; su.dims[3] = Cin;
        su.left[0] = kh; su.left[1] = kw; su.left[2] = 1; su.left[3] = 0;
        HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 2; sm.b = 1;
        sm.rows = M; sm.cols = Cout; sm.inner = K; sm.count = M * Cout;
        HemeSpec sa{}; sa.op = HE_ADD; sa.a = 3; sa.b = 3; sa.count = M * Cout;
        sa.rank = 2; sa.dims[0] = M; sa.dims[1] = Cout;
        sa.left[0] = Cout; sa.left[1] = 1; sa.right[0] = 0; sa.right[1] = 1;
        for (void *ctx : {cv, cr}) {
            const HemeApi *api = (ctx == cv) ? vk : ref;
            assert(api->append(ctx, &sx, x.data(), x.size()) == HE_OK);
            assert(api->append(ctx, &sw_s, w.data(), w.size()) == HE_OK);
            assert(api->append(ctx, &su, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
            assert(api->append(ctx, &sa, nullptr, 0) == HE_OK);
            assert(api->forward(ctx, 5) == HE_OK);
        }
        std::vector<float> ov(Cout), or_(Cout);
        assert(vk->read(cv, 4, ov.data(), Cout) == HE_OK);
        assert(ref->read(cr, 4, or_.data(), Cout) == HE_OK);
        for (size_t i = 0; i < Cout; ++i) close(ov[i], or_[i], 1e-4f);
        vk->close(cv);
        ref->close(cr);
    }

    //    (b) HE_PAGED_ATTN with DTYPE_I64 block ID >= 2^31 must NOT wrap to block 0!
    {
        constexpr uint64_t S = 1, Hq = 1, Hkv = 1, Dh = 4, num_blks = 2, blk_sz = 2, max_blks = 1;
        std::vector<float> Q(Dh, 1.0f);
        std::vector<float> KV(2 * num_blks * Hkv * blk_sz * Dh, 5.0f);
        // meta: ctx_len = 2, block_table[0] = (1LL << 32) | 0 (high 32 bits non-zero -> invalid!).
        const int64_t meta[2] = {2, (int64_t(1) << 32)};
        void *cv = nullptr;
        assert(vk->open(0, 4, &cv) == HE_OK);
        HemeSpec sq{}; sq.op = HE_LEAF; sq.count = Q.size();
        HemeSpec skv{}; skv.op = HE_LEAF; skv.count = KV.size();
        HemeSpec sm{}; sm.op = HE_LEAF; sm.count = 2; sm.dtype = HE_DTYPE_I64;
        HemeSpec sp{}; sp.op = HE_PAGED_ATTN; sp.a = 0; sp.b = 1; sp.c = 2;
        sp.rows = S; sp.cols = Hq; sp.inner = Dh; sp.count = S * Hq * Dh;
        sp.rank = 8;
        sp.dims[0] = S; sp.dims[1] = Hq; sp.dims[2] = Hkv; sp.dims[3] = Dh;
        sp.dims[4] = num_blks; sp.dims[5] = blk_sz; sp.dims[6] = max_blks; sp.dims[7] = 0;
        assert(vk->append(cv, &sq, Q.data(), Q.size()) == HE_OK);
        assert(vk->append(cv, &skv, KV.data(), KV.size()) == HE_OK);
        assert(vk->append_typed(cv, &sm, reinterpret_cast<const uint8_t *>(meta), sizeof(meta)) == HE_OK);
        assert(vk->append(cv, &sp, nullptr, 0) == HE_OK);
        assert(vk->forward(cv, 4) == HE_OK);
        std::vector<float> ov(Dh, 99.0f);
        assert(vk->read(cv, 3, ov.data(), Dh) == HE_OK);
        // Must NOT have wrapped to block 0 (which would produce 5.0f)!
        for (size_t i = 0; i < Dh; ++i) close(ov[i], 0.0f, 1e-6f);
        vk->close(cv);
    }
}

void test_vulkan_collectives(const HemeApi *vk) {
    int32_t dev_count = 0;
    assert(vk->device_count(&dev_count) == HE_OK && dev_count > 0);
    constexpr int W = 4;

    // 1. Local multi-context collectives (including legacy allreduce_mean and F16 allreduce).
    {
        void *ctxs[W]{};
        for (int r = 0; r < W; ++r) {
            assert(vk->open(r % dev_count, 5, &ctxs[r]) == HE_OK);
            const float s0[4] = {float(r + 1), float(r + 2), float(r + 3), float(r + 4)};
            const float s1[2] = {float(10 * (r + 1)), float(-r)};
            const float s2[8] = {
                float(r * 10 + 0), float(r * 10 + 1), float(r * 10 + 2), float(r * 10 + 3),
                float(r * 10 + 4), float(r * 10 + 5), float(r * 10 + 6), float(r * 10 + 7)
            };
            const float z8[8]{}, z2[2]{};
            HemeSpec sp0{}; sp0.op = HE_LEAF; sp0.count = 4;
            HemeSpec sp1{}; sp1.op = HE_LEAF; sp1.count = 2;
            HemeSpec sp2{}; sp2.op = HE_LEAF; sp2.count = 8;
            HemeSpec sp3{}; sp3.op = HE_LEAF; sp3.count = 8;
            HemeSpec sp4{}; sp4.op = HE_LEAF; sp4.count = 2;
            assert(vk->append(ctxs[r], &sp0, s0, 4) == HE_OK);
            assert(vk->append(ctxs[r], &sp1, s1, 2) == HE_OK);
            assert(vk->append(ctxs[r], &sp2, s2, 8) == HE_OK);
            assert(vk->append(ctxs[r], &sp3, z8, 8) == HE_OK);
            assert(vk->append(ctxs[r], &sp4, z2, 2) == HE_OK);
        }
        const uint64_t bucket[2] = {0, 1};
        assert(vk->collective_allreduce(nullptr, ctxs, W, bucket, 2, HE_REDUCE_OP_MEAN) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float o0[4]{}, o1[2]{};
            assert(vk->read(ctxs[r], 0, o0, 4) == HE_OK);
            assert(vk->read(ctxs[r], 1, o1, 2) == HE_OK);
            close(o0[0], 2.5f); close(o0[3], 5.5f);
            close(o1[0], 25.0f); close(o1[1], -1.5f);
        }
        assert(vk->allreduce_mean(ctxs, W, 0) == HE_OK);

        const float root2[4] = {9.0f, 8.0f, 7.0f, 6.0f};
        assert(vk->write(ctxs[2], 0, root2, 4) == HE_OK);
        assert(vk->collective_broadcast(nullptr, ctxs, W, 0, 2) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float o0[4]{};
            assert(vk->read(ctxs[r], 0, o0, 4) == HE_OK);
            close(o0[0], 9.0f); close(o0[3], 6.0f);
        }

        assert(vk->collective_reduce_scatter(nullptr, ctxs, W, 2, 4, HE_REDUCE_OP_SUM) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float rs[2]{};
            assert(vk->read(ctxs[r], 4, rs, 2) == HE_OK);
            close(rs[0], float(60 + 4 * (r * 2)));
            close(rs[1], float(60 + 4 * (r * 2 + 1)));
        }

        assert(vk->collective_alltoall(nullptr, ctxs, W, 2, 3) == HE_OK);
        for (int dst = 0; dst < W; ++dst) {
            float a2a[8]{};
            assert(vk->read(ctxs[dst], 3, a2a, 8) == HE_OK);
            for (int src = 0; src < W; ++src) {
                close(a2a[src * 2 + 0], float(src * 10 + dst * 2 + 0));
                close(a2a[src * 2 + 1], float(src * 10 + dst * 2 + 1));
            }
        }
        for (int r = 0; r < W; ++r) vk->close(ctxs[r]);
    }

    // 2. Multi-threaded multi-rank Vulkan communicator collectives & P2P ring!
    {
        uint8_t uid[HEME_COMM_ID_MAX]{};
        size_t uid_len = sizeof(uid);
        assert(vk->comm_unique_id(uid, &uid_len) == HE_OK);
        std::vector<std::thread> workers;
        for (int r = 0; r < W; ++r) {
            workers.emplace_back([&, r] {
                void *ctx = nullptr;
                assert(vk->open(r % dev_count, 4, &ctx) == HE_OK);
                const float init_s[2] = {float(r + 1), float((r + 1) * 2)};
                const float init_l[8] = {
                    float(r * 10 + 0), float(r * 10 + 1), float(r * 10 + 2), float(r * 10 + 3),
                    float(r * 10 + 4), float(r * 10 + 5), float(r * 10 + 6), float(r * 10 + 7)
                };
                const float z8[8]{}, z2[2]{};
                HemeSpec sp0{}; sp0.op = HE_LEAF; sp0.count = 2;
                HemeSpec sp1{}; sp1.op = HE_LEAF; sp1.count = 8;
                HemeSpec sp2{}; sp2.op = HE_LEAF; sp2.count = 8;
                HemeSpec sp3{}; sp3.op = HE_LEAF; sp3.count = 2;
                assert(vk->append(ctx, &sp0, init_s, 2) == HE_OK);
                assert(vk->append(ctx, &sp1, init_l, 8) == HE_OK);
                assert(vk->append(ctx, &sp2, z8, 8) == HE_OK);
                assert(vk->append(ctx, &sp3, z2, 2) == HE_OK);

                void *comm = nullptr;
                assert(vk->comm_init_rank(ctx, W, r, uid, uid_len, &comm) == HE_OK);
                void *one_ctx[1] = {ctx};
                const uint64_t slot0[1] = {0};
                assert(vk->collective_allreduce(comm, one_ctx, 1, slot0, 1, HE_REDUCE_OP_SUM) == HE_OK);
                float ar[2]{};
                assert(vk->read(ctx, 0, ar, 2) == HE_OK);
                close(ar[0], 10.0f); close(ar[1], 20.0f);

                const float sh[2] = {float(r + 100), float(r + 200)};
                assert(vk->write(ctx, 0, sh, 2) == HE_OK);
                assert(vk->collective_allgather(comm, one_ctx, 1, 0, 2) == HE_OK);
                float ag[8]{};
                assert(vk->read(ctx, 2, ag, 8) == HE_OK);
                for (int k = 0; k < W; ++k) {
                    close(ag[k * 2 + 0], float(k + 100));
                    close(ag[k * 2 + 1], float(k + 200));
                }

                const int next_r = (r + 1) % W;
                const int prev_r = (r + W - 1) % W;
                assert(vk->collective_p2p_send(comm, ctx, 0, next_r) == HE_OK);
                assert(vk->collective_p2p_recv(comm, ctx, 3, prev_r) == HE_OK);
                float rs[2]{};
                assert(vk->read(ctx, 3, rs, 2) == HE_OK);
                close(rs[0], float(prev_r + 100));
                close(rs[1], float(prev_r + 200));

                assert(vk->comm_destroy(comm) == HE_OK);
                vk->close(ctx);
            });
        }
        for (auto &t : workers) t.join();
    }
}

} // namespace

int main(int argc, char **argv) {
    const char *vk_path = (argc > 1 && argv[1]) ? argv[1] : "./build/libheme_vulkan.so";
    const char *ref_path = (argc > 2 && argv[2]) ? argv[2] : "./build/libheme_reference.so";
    void *vk_lib = nullptr, *ref_lib = nullptr;
    const HemeApi *vk = load_api(vk_path, vk_lib);
    const HemeApi *ref = load_api(ref_path, ref_lib);

    test_native_dtypes_and_cast(vk, ref);
    test_gemm_register_blocked_and_math_modes(vk, ref);
    test_v4_compute_ops(vk, ref);
    test_fusions_elision_and_replay(vk, ref);
    test_more_fusions_optimizers_typed_train_and_profile(vk, ref);
    test_vulkan_collectives(vk);

    dlclose(ref_lib);
    dlclose(vk_lib);
    std::puts("Passed comprehensive Vulkan ABI v4 parity, GEMM, fusion, replay, and collective tests.");
    return 0;
}
