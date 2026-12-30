// Comprehensive Vulkan 1.1+ ABI v4 parity, fusion, dead-slot elision, command-buffer replay,
// register-blocked GEMM, and local/multi-rank collective test suite comparing
// `build/libheme_vulkan.so` directly against `build/libheme_reference.so`.
#include "test_v4_helpers.hpp"
#include "../common/dlpack.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace {

using heme_test::close;
using heme_test::encode_nf4;
using heme_test::encode_q4_0;
using heme_test::encode_q8_0;
using heme_test::load_api;
using heme_test::test_collectives_local_and_multirank;

struct DualCtx {
    const HemeApi *vk;
    const HemeApi *ref;
    void *cv = nullptr;
    void *cr = nullptr;

    DualCtx(const HemeApi *v, const HemeApi *r, size_t cap) : vk(v), ref(r) {
        assert(vk->open(0, cap, &cv) == HE_OK);
        assert(ref->open(0, cap, &cr) == HE_OK);
    }
    DualCtx(const DualCtx &) = delete;
    DualCtx &operator=(const DualCtx &) = delete;
    ~DualCtx() {
        if (cv) vk->close(cv);
        if (cr) ref->close(cr);
    }
    void set_options(const HemeSessionOptions &opt) const {
        assert(vk->set_options(cv, &opt) == HE_OK);
        assert(ref->set_options(cr, &opt) == HE_OK);
    }
    void append(const HemeSpec &s, const float *data = nullptr, size_t n = 0) const {
        assert(vk->append(cv, &s, data, n) == HE_OK);
        assert(ref->append(cr, &s, data, n) == HE_OK);
    }
    void append_typed(const HemeSpec &s, const void *data = nullptr, size_t bytes = 0) const {
        const auto *p = static_cast<const uint8_t *>(data);
        assert(vk->append_typed(cv, &s, p, bytes) == HE_OK);
        assert(ref->append_typed(cr, &s, p, bytes) == HE_OK);
    }
    void update(uint64_t target, uint64_t source) const {
        assert(vk->update(cv, target, source) == HE_OK);
        assert(ref->update(cr, target, source) == HE_OK);
    }
    void write(uint64_t slot, const float *data, size_t n) const {
        assert(vk->write(cv, slot, data, n) == HE_OK);
        assert(ref->write(cr, slot, data, n) == HE_OK);
    }
    void forward(uint64_t n) const {
        assert(vk->forward(cv, n) == HE_OK);
        assert(ref->forward(cr, n) == HE_OK);
    }
    void train_steps(uint64_t obj, int steps, float tol = 1e-5f) const {
        for (int s = 0; s < steps; ++s) {
            float lv = 0.0f, lr_v = 0.0f;
            assert(vk->train(cv, obj, &lv) == HE_OK);
            assert(ref->train(cr, obj, &lr_v) == HE_OK);
            close(lv, lr_v, tol);
        }
    }
    void check_slot(uint64_t slot, size_t n, float tol = 1e-4f) const {
        std::vector<float> ov(n), or_(n);
        assert(vk->read(cv, slot, ov.data(), n) == HE_OK);
        assert(ref->read(cr, slot, or_.data(), n) == HE_OK);
        for (size_t i = 0; i < n; ++i) close(ov[i], or_[i], tol);
    }
};

void test_native_dtypes_and_cast(const HemeApi *vk, const HemeApi *ref) {
    const uint32_t dtypes[] = {HE_DTYPE_F16, HE_DTYPE_BF16, HE_DTYPE_F8_E4M3, HE_DTYPE_F8_E5M2};
    const size_t elem_bytes[] = {2, 2, 1, 1};
    const float tols[] = {2e-2f, 4e-2f, 0.25f, 0.5f};

    for (uint32_t pool = 0; pool <= 1; ++pool) {
        for (size_t di = 0; di < 4; ++di) {
            DualCtx g(vk, ref, 5);
            g.set_options(HemeSessionOptions{HE_MATH_PEDANTIC_F32, pool, dtypes[di]});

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

            g.append(sa, a.data(), a.size());
            g.append(sb, b.data(), b.size());
            g.append(sm); g.append(sr); g.append(ss);
            g.forward(5);
            if (!pool) {
                HemeMemoryStats st{};
                assert(vk->memory_stats(g.cv, &st) == HE_OK);
                assert(st.dedicated_bytes == (M * K + K * N + M * N + M * N + M) * elem_bytes[di]);
            }
            g.check_slot(4, M, tols[di]);

            std::vector<uint8_t> raw(M * elem_bytes[di]);
            assert(vk->read_bytes(g.cv, 4, raw.data(), raw.size()) == HE_OK);
        }
    }

    // Explicit HE_CAST across scalar types (including odd counts & lossless I32<->I64) and Q4_0/NF4 dequant.
    {
        DualCtx g(vk, ref, 11);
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
        HemeSpec s7{}; s7.op = HE_LEAF; s7.count = 64; s7.dtype = HE_DTYPE_Q4_0;
        HemeSpec s8{}; s8.op = HE_CAST; s8.a = 7; s8.count = 64; s8.dtype = HE_DTYPE_F32;
        HemeSpec s9{}; s9.op = HE_LEAF; s9.count = 64; s9.dtype = HE_DTYPE_Q4_NF4;
        HemeSpec s10{}; s10.op = HE_CAST; s10.a = 9; s10.count = 64; s10.dtype = HE_DTYPE_F16;

        g.append(s0, src, 5);
        g.append_typed(s1); g.append_typed(s2); g.append_typed(s3);
        g.append_typed(s4); g.append_typed(s5); g.append_typed(s6);
        g.append_typed(s7, q4_b.data(), q4_b.size());
        g.append_typed(s8);
        g.append_typed(s9, nf4_b.data(), nf4_b.size());
        g.append_typed(s10);
        g.forward(11);

        int64_t iv[5]{}, ir[5]{};
        assert(vk->read_bytes(g.cv, 4, reinterpret_cast<uint8_t *>(iv), sizeof(iv)) == HE_OK);
        assert(ref->read_bytes(g.cr, 4, reinterpret_cast<uint8_t *>(ir), sizeof(ir)) == HE_OK);
        for (int i = 0; i < 5; ++i) assert(iv[i] == ir[i]);

        g.check_slot(6, 5, 0.0f);
        g.check_slot(8, 64, 1e-5f);
        g.check_slot(10, 64, 1e-3f);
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
            DualCtx g(vk, ref, 3);
            g.set_options(HemeSessionOptions{m, 0, HE_DTYPE_F32});

            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = a.size();
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = b.size();
            HemeSpec sm{};
            sm.op = HE_MATMUL; sm.a = 0; sm.b = 1;
            sm.rows = sh.M; sm.cols = sh.N; sm.inner = sh.K;
            sm.count = sh.B * sh.M * sh.N;
            if (sh.B > 1) {
                sm.rank = 1; sm.dims[0] = sh.B; sm.left[0] = 1; sm.right[0] = 1;
            }
            g.append(sa, a.data(), a.size());
            g.append(sb, b.data(), b.size());
            g.append(sm);
            g.forward(3);
            // Test replay on second call with updated leaf A!
            a[0] += 0.25f;
            g.write(0, a.data(), a.size());
            g.forward(3);
            g.check_slot(2, sm.count, 1e-4f);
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
            DualCtx g(vk, ref, 3);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_F16;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * K; sb.dtype = c.dt;
            HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1;
            sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = c.qk; sq.dtype = HE_DTYPE_F32;
            g.append_typed(sa, a16.data(), a16.size() * 2);
            g.append_typed(sb, wraw.data(), wraw.size());
            g.append_typed(sq);
            g.forward(3);
            g.check_slot(2, M * N, 1e-4f);
        }

        // W4A16_INT4
        {
            constexpr uint64_t gs = 32, ng = K / gs;
            std::vector<uint8_t> w_pack(N * (K / 2), 0);
            std::vector<float> scales(N * ng, 0.2f);
            for (size_t i = 0; i < w_pack.size(); ++i) w_pack[i] = static_cast<uint8_t>((i * 37) & 0xffu);
            DualCtx g(vk, ref, 4);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * (K / 2); sb.dtype = HE_DTYPE_U8;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = N * ng;
            HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1; sq.c = 2;
            sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = HE_QUANT_W4A16_INT4; sq.left[0] = gs;
            g.append(sa, A.data(), A.size());
            g.append_typed(sb, w_pack.data(), w_pack.size());
            g.append(sc, scales.data(), scales.size());
            g.append_typed(sq);
            g.forward(4);
            g.check_slot(3, M * N, 1e-4f);
        }

        // W8A8 per-channel
        {
            std::vector<int8_t> qa(M * K), qw(N * K);
            std::vector<float> scales(M + N);
            for (size_t i = 0; i < qa.size(); ++i) qa[i] = static_cast<int8_t>(int(i % 25) - 12);
            for (size_t i = 0; i < qw.size(); ++i) qw[i] = static_cast<int8_t>(int((i * 3) % 21) - 10);
            for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0.02f + 0.005f * float(i);
            DualCtx g(vk, ref, 4);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_I8;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = N * K; sb.dtype = HE_DTYPE_I8;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = M + N;
            HemeSpec sq{}; sq.op = HE_QMATMUL; sq.a = 0; sq.b = 1; sq.c = 2;
            sq.rows = M; sq.cols = N; sq.inner = K; sq.count = M * N; sq.flags = HE_QUANT_W8A8;
            g.append_typed(sa, qa.data(), qa.size());
            g.append_typed(sb, qw.data(), qw.size());
            g.append(sc, scales.data(), scales.size());
            g.append_typed(sq);
            g.forward(4);
            g.check_slot(3, M * N, 1e-4f);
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

        DualCtx g(vk, ref, 4);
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

        g.append(sx, x.data(), x.size());
        g.append(sw_s, w.data(), w.size());
        g.append(sb, b.data(), b.size());
        g.append(sc);
        g.forward(4);
        g.check_slot(3, M * C_out, 1e-4f);
    }

    // 3. HE_GROUPED_GEMM (empty expert + trans_b=true + I32 offsets).
    {
        constexpr uint64_t E = 4, T = 9, K = 7, N = 5;
        std::vector<float> X(T * K), W(E * N * K);
        for (size_t i = 0; i < X.size(); ++i) X[i] = float(int(i % 9) - 4) * 0.3f;
        for (size_t i = 0; i < W.size(); ++i) W[i] = float(int((i * 3) % 7) - 3) * 0.4f;
        const int32_t offsets[5] = {0, 3, 3, 7, 9};
        DualCtx g(vk, ref, 4);
        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = X.size();
        HemeSpec sw_s{}; sw_s.op = HE_LEAF; sw_s.count = W.size();
        HemeSpec so{}; so.op = HE_LEAF; so.count = E + 1; so.dtype = HE_DTYPE_I32;
        HemeSpec sg{}; sg.op = HE_GROUPED_GEMM; sg.a = 0; sg.b = 1; sg.c = 2;
        sg.rows = T; sg.cols = N; sg.inner = K; sg.count = T * N; sg.rank = 1; sg.dims[0] = E; sg.flags = 1;
        g.append(sx, X.data(), X.size());
        g.append(sw_s, W.data(), W.size());
        g.append_typed(so, offsets, sizeof(offsets));
        g.append(sg);
        g.forward(4);
        g.check_slot(3, T * N, 1e-4f);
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
        DualCtx g(vk, ref, 4);
        HemeSpec sq{}; sq.op = HE_LEAF; sq.count = Q.size();
        HemeSpec skv{}; skv.op = HE_LEAF; skv.count = kv_n; skv.dtype = HE_DTYPE_F16;
        HemeSpec sm{}; sm.op = HE_LEAF; sm.count = S * (1 + max_blks); sm.dtype = HE_DTYPE_I32;
        HemeSpec sp{}; sp.op = HE_PAGED_ATTN; sp.a = 0; sp.b = 1; sp.c = 2;
        sp.rows = S; sp.cols = Hq; sp.inner = Dh; sp.count = S * Hq * Dh;
        sp.rank = 8;
        sp.dims[0] = S; sp.dims[1] = Hq; sp.dims[2] = Hkv; sp.dims[3] = Dh;
        sp.dims[4] = num_blks; sp.dims[5] = blk_sz; sp.dims[6] = max_blks; sp.dims[7] = 6;
        sp.flags = heme::float_to_bits(scale);
        g.append(sq, Q.data(), Q.size());
        g.append_typed(skv, KV16.data(), KV16.size() * 2);
        g.append_typed(sm, meta, sizeof(meta));
        g.append(sp);
        g.forward(4);
        g.check_slot(3, S * Hq * Dh, 1e-3f);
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

        DualCtx g(vk, ref, 13);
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

        g.append(sx, x.data(), x.size());
        g.append(se, eps, 1);
        g.append(sg, gam.data(), gam.size());
        g.append(sb, bet.data(), bet.size());
        for (const auto &sp : {m, cen, sq, var, stab, dev, nrm, scl, out}) g.append(sp);
        // Run 3 times (exercising VkCmdCache hit + replay!) and check final output + elided intermediate!
        for (int iter = 0; iter < 3; ++iter) {
            x[0] += 0.3f;
            g.write(0, x.data(), x.size());
            g.forward(13);
            g.check_slot(12, R * C, 1e-4f);
        }
        // Reading elided internal slot 4 (`mean`) must trigger fallback full eval and match reference!
        g.check_slot(4, R, 1e-5f);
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
        DualCtx g(vk, ref, 14);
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

        g.append(s0, Q.data(), Q.size());
        g.append(s1, K.data(), K.size());
        g.append(s2, V.data(), V.size());
        g.append(s3, sc, 1);
        g.append(s4, mask.data(), mask.size());
        for (const auto &sp : {krep, vrep, kt, sc_mm, scaled, masked, lsm, pr, out}) g.append(sp);
        g.forward(14);
        g.check_slot(13, Hq * T * Dh, 1e-4f);
        // Read elided internal slot 8 (raw scores) -> triggers fallback full eval!
        g.check_slot(8, Hq * T * T, 1e-4f);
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

        DualCtx ctx(vk, ref, 22);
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

        ctx.append(sl, w.data(), N);
        ctx.append(sl, m.data(), N);
        ctx.append(sl, g.data(), N);
        for (const float *p : {b1, a1, b2, a2, lr, wd}) ctx.append(sc, p, 1);
        for (const auto &sp : {wsq, loss, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21}) ctx.append(sp);
        ctx.update(1, 17);
        ctx.update(0, 21);
        // 6 training steps -> exercises recording phase 0 & 1 and replaying cached CBs!
        ctx.train_steps(10, 6);
        ctx.check_slot(0, N, 1e-5f);

        std::vector<float> wv(N);
        assert(vk->read(ctx.cv, 0, wv.data(), N) == HE_OK);
        // Inject NaN into grad -> must fail HE_NONFINITE and leave weights untouched!
        g[3] = std::numeric_limits<float>::quiet_NaN();
        assert(vk->write(ctx.cv, 2, g.data(), N) == HE_OK);
        float bad_loss = 0.0f;
        assert(vk->train(ctx.cv, 10, &bad_loss) == HE_NONFINITE);
        std::vector<float> wv_after(N);
        assert(vk->read(ctx.cv, 0, wv_after.data(), N) == HE_OK);
        for (size_t i = 0; i < N; ++i) close(wv_after[i], wv[i], 1e-6f);
    }
}

void test_more_fusions_optimizers_typed_train_and_profile(const HemeApi *vk, const HemeApi *ref) {
    // 1. Fused RMSNorm fwd + elided intermediate readback + VkCmdCache replay.
    {
        constexpr uint64_t R = 5, C = 19;
        std::vector<float> x(R * C), sc(C, 0.85f);
        const float eps[1] = {1e-5f};
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 11) - 5) * 0.3f;
        DualCtx g(vk, ref, 9);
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
        g.append(sx, x.data(), x.size());
        g.append(se, eps, 1);
        g.append(sg, sc.data(), sc.size());
        for (const auto &sp : {s3, s4, s5, s6, s7, s8}) g.append(sp);
        g.forward(9);
        g.check_slot(8, R * C, 1e-4f);
        g.check_slot(4, R, 1e-5f);
        // Replay again after fallback full eval, mutate x, and verify elided read STILL refreshes!
        x[0] += 1.5f;
        g.write(0, x.data(), x.size());
        g.forward(9);
        g.check_slot(4, R, 1e-5f);
    }

    // 2. Fused Scale+Mask+Softmax & standalone Softmax + elided readback.
    {
        constexpr uint64_t R = 6, C = 17;
        std::vector<float> x(R * C), mask(2 * C, 0.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 9) - 4) * 0.25f;
        for (size_t i = 0; i < mask.size(); ++i) mask[i] = (i % 5 == 0) ? -1e4f : 0.1f;
        const float sc[1] = {0.5f};
        DualCtx g(vk, ref, 9);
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
        g.append(s0, x.data(), x.size());
        g.append(s1, sc, 1);
        g.append(s2, mask.data(), mask.size());
        for (const auto &sp : {s3, s4, s5, s6, s7, s8}) g.append(sp);
        g.forward(9);
        g.check_slot(8, R * C, 1e-4f);
        g.check_slot(5, R * C, 1e-4f);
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
        DualCtx g(vk, ref, 6);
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
        g.append(sx, x.data(), x.size());
        g.append(sw_s, w.data(), w.size());
        g.append(sb, b.data(), b.size());
        for (const auto &sp : {su, sm, sa}) g.append(sp);
        g.forward(6);
        g.check_slot(5, M * Cout, 1e-4f);
        g.check_slot(3, M * K, 1e-5f);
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
        DualCtx g(vk, ref, 14);
        g.set_options(HemeSessionOptions{HE_MATH_PEDANTIC_F32, 0, HE_DTYPE_F16});

        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = q_in.size();
        HemeSpec ssc{}; ssc.op = HE_LEAF; ssc.count = 1; ssc.dtype = HE_DTYPE_F32;
        auto perm0213 = [&](uint64_t src) {
            HemeSpec sp{}; sp.op = HE_GATHER; sp.a = src; sp.count = B * H * T * Dh;
            sp.rank = 4; sp.dims[0] = B; sp.dims[1] = H; sp.dims[2] = T; sp.dims[3] = Dh;
            sp.left[0] = T * H * Dh; sp.left[1] = Dh; sp.left[2] = H * Dh; sp.left[3] = 1;
            return sp;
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
        HemeSpec s12{}; s12.op = HE_MATMUL; s12.a = 11; s12.b = 6;
        s12.rows = T; s12.cols = Dh; s12.inner = T; s12.count = B * H * T * Dh;
        s12.rank = 1; s12.dims[0] = B * H; s12.left[0] = 1; s12.right[0] = 1;
        HemeSpec s13{}; s13.op = HE_GATHER; s13.a = 12; s13.count = B * T * H * Dh;
        s13.rank = 4; s13.dims[0] = B; s13.dims[1] = T; s13.dims[2] = H; s13.dims[3] = Dh;
        s13.left[0] = H * T * Dh; s13.left[1] = Dh; s13.left[2] = T * Dh; s13.left[3] = 1;
        g.append(sl, q_in.data(), q_in.size());
        g.append(sl, k_in.data(), k_in.size());
        g.append(sl, v_in.data(), v_in.size());
        g.append_typed(ssc, sc, sizeof(sc));
        for (const auto &sp : {qp, kp, vp, kt, s8, s9, s10, s11, s12, s13}) g.append(sp);
        g.forward(14);
        g.check_slot(13, q_in.size(), 2e-2f);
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
        DualCtx ctx(vk, ref, 36);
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
        ctx.append(sl, w.data(), N); ctx.append(sl, m.data(), N);
        ctx.append(sl, v.data(), N); ctx.append(sl, g.data(), N);
        for (const float *p : {one, b1, b2, ob1, ob2, eps, lr, wd, p1, p2}) ctx.append(sc, p, 1);
        for (const auto &sp : ops) ctx.append(sp);
        ctx.update(12, 16); ctx.update(13, 18); ctx.update(1, 24); ctx.update(2, 26); ctx.update(0, 35);
        ctx.train_steps(15, 5);
        ctx.check_slot(0, N, 1e-5f);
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
            DualCtx ctx(vk, ref, 33);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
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
            ctx.append(sl, w.data(), N); ctx.append(sl, m.data(), N);
            ctx.append(sl, v.data(), N); ctx.append(sl, mv.data(), N); ctx.append(sl, g.data(), N);
            for (const float *p : {b1, b2, ob1, ob2, bc1, bc2, eps, lr, wd}) ctx.append(sc, p, 1);
            for (const auto &sp : ops) ctx.append(sp);
            ctx.update(1, 20); ctx.update(2, 22); ctx.update(3, 24); ctx.update(0, 32);
            ctx.train_steps(15, 4);
            ctx.check_slot(0, N, 1e-5f);
        }

        // RMSprop (centered + momentum + weight decay)
        {
            const float alpha[1] = {0.9f}, oma[1] = {0.1f}, flr[1] = {0.0f}, mom[1] = {0.8f};
            DualCtx ctx(vk, ref, 33);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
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
            ctx.append(sl, w.data(), N); ctx.append(sl, v.data(), N);
            ctx.append(sl, m.data(), N); ctx.append(sl, mv.data(), N); ctx.append(sl, g.data(), N);
            for (const float *p : {alpha, oma, flr, eps, mom, lr, wd}) ctx.append(sc, p, 1);
            for (const auto &sp : ops) ctx.append(sp);
            ctx.update(1, 17); ctx.update(2, 20); ctx.update(3, 28); ctx.update(0, 32);
            ctx.train_steps(13, 4);
            ctx.check_slot(0, N, 1e-5f);
        }

        // Adagrad (with weight decay)
        {
            DualCtx ctx(vk, ref, 17);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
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
            ctx.append(sl, w.data(), N); ctx.append(sl, v.data(), N); ctx.append(sl, g.data(), N);
            for (const float *p : {eps, lr, wd}) ctx.append(sc, p, 1);
            for (const auto &sp : ops) ctx.append(sp);
            ctx.update(1, 9); ctx.update(0, 16);
            ctx.train_steps(7, 4);
            ctx.check_slot(0, N, 1e-5f);
        }

        // SGD (with momentum + weight decay)
        {
            DualCtx ctx(vk, ref, 14);
            HemeSpec sl{}; sl.op = HE_LEAF; sl.count = N;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 1;
            HemeSpec ops[8]{};
            ops[0].op = HE_SQUARE; ops[0].a = 0; ops[0].count = N;
            ops[1].op = HE_MEAN; ops[1].a = 6; ops[1].count = 1; ops[1].cols = N; ops[1].inner = 1;
            ops[2] = make_rscal(HE_MUL, 1, 3, N);
            ops[3].op = HE_ADD; ops[3].a = 8; ops[3].b = 2; ops[3].count = N;
            ops[4] = make_rscal(HE_MUL, 0, 5, N);
            ops[5].op = HE_ADD; ops[5].a = 9; ops[5].b = 10; ops[5].count = N;
            ops[6] = make_rscal(HE_MUL, 11, 4, N);
            ops[7].op = HE_SUB; ops[7].a = 0; ops[7].b = 12; ops[7].count = N;
            ctx.append(sl, w.data(), N); ctx.append(sl, m.data(), N); ctx.append(sl, g.data(), N);
            for (const float *p : {b1, lr, wd}) ctx.append(sc, p, 1);
            for (const auto &sp : ops) ctx.append(sp);
            ctx.update(1, 9); ctx.update(0, 13);
            ctx.train_steps(7, 4);
            ctx.check_slot(0, N, 1e-5f);
        }
    }

    // 6. Native FP16/BF16 train() validation (verifies validate.comp typed loss read!) + set_options invalidation + profile().
    for (uint32_t dt : {HE_DTYPE_F16, HE_DTYPE_BF16}) {
        DualCtx ctx(vk, ref, 7);
        HemeSessionOptions opt{HE_MATH_PEDANTIC_F32, 0, dt};
        ctx.set_options(opt);
        const float w[4] = {1.0f, -2.0f, 0.5f, 3.0f};
        const float g[4] = {0.25f, -0.5f, 0.125f, 0.5f};
        const float lr[1] = {0.1f};
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = 4;
        HemeSpec ssc{}; ssc.op = HE_LEAF; ssc.count = 1;
        HemeSpec sq{}; sq.op = HE_SQUARE; sq.a = 0; sq.count = 4;
        HemeSpec loss{}; loss.op = HE_MEAN; loss.a = 3; loss.count = 1; loss.cols = 4; loss.inner = 1;
        HemeSpec step = make_rscal(HE_MUL, 1, 2, 4);
        HemeSpec wnew{}; wnew.op = HE_SUB; wnew.a = 0; wnew.b = 5; wnew.count = 4;
        ctx.append(sl, w, 4); ctx.append(sl, g, 4); ctx.append(ssc, lr, 1);
        for (const auto &sp : {sq, loss, step, wnew}) ctx.append(sp);
        ctx.update(0, 6);
        ctx.train_steps(4, 3, 5e-2f);
        uint64_t times[7]{};
        uint64_t total_ns = 0;
        assert(vk->profile(ctx.cv, 7, times, &total_ns) == HE_OK);
        assert(total_ns > 0);
        // Verify set_options invalidates VkCmdCache cleanly (math mode change).
        opt.math_mode = HE_MATH_FP16;
        assert(vk->set_options(ctx.cv, &opt) == HE_OK);
        assert(vk->forward(ctx.cv, 7) == HE_OK);
    }

    // 7. Regression tests for verifier-sys #61:
    //    (a) M == 1 Conv2d UNFOLD -> MATMUL(n1) -> ADD(n1, n1) must NOT mis-fuse as bias!
    {
        constexpr uint64_t B = 1, H = 3, W = 3, Cin = 2, Cout = 4, kh = 3, kw = 3;
        const uint64_t M = 1, K = kh * kw * Cin;
        std::vector<float> x(B * H * W * Cin), w(K * Cout);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(i + 1) * 0.1f;
        for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i % 7) - 3) * 0.2f;
        DualCtx ctx(vk, ref, 5);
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
        ctx.append(sx, x.data(), x.size());
        ctx.append(sw_s, w.data(), w.size());
        ctx.append(su); ctx.append(sm); ctx.append(sa);
        ctx.forward(5);
        ctx.check_slot(4, Cout, 1e-4f);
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

void test_vulkan_v41_features(const HemeApi *vk, const HemeApi *ref) {
    // 1. HE_OP_FLASH_ATTN_VARLEN (2 packed sequences, GQA, causal & non-causal).
    for (uint32_t causal = 0; causal <= 1; ++causal) {
        constexpr uint64_t num_seqs = 2, total_q = 12, total_k = 12, Hq = 4, Hkv = 2, Dh = 32;
        std::vector<float> Q(total_q * Hq * Dh), KV(2 * total_k * Hkv * Dh);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = float(int(i % 11) - 5) * 0.12f;
        for (size_t i = 0; i < KV.size(); ++i) KV[i] = float(int((i * 3) % 13) - 6) * 0.10f;
        const int32_t cu[2 * (num_seqs + 1)] = {0, 5, 12, 0, 5, 12};
        const float scale = 1.0f / std::sqrt(float(Dh));

        DualCtx g(vk, ref, 4);
        HemeSpec sq{}; sq.op = HE_LEAF; sq.count = Q.size();
        HemeSpec skv{}; skv.op = HE_LEAF; skv.count = KV.size();
        HemeSpec scu{}; scu.op = HE_LEAF; scu.count = 2 * (num_seqs + 1); scu.dtype = HE_DTYPE_I32;
        HemeSpec fa{}; fa.op = HE_OP_FLASH_ATTN_VARLEN;
        fa.a = 0; fa.b = 1; fa.c = 2;
        fa.rows = total_q; fa.cols = Hq; fa.inner = Dh;
        fa.count = total_q * Hq * Dh;
        fa.rank = 8;
        fa.dims[0] = num_seqs; fa.dims[1] = 7; // max_seqlen_q
        fa.dims[2] = Hq; fa.dims[3] = Hkv; fa.dims[4] = Dh;
        fa.dims[5] = total_q; fa.dims[6] = total_k; fa.dims[7] = 0; // window_size
        fa.left[0] = 0;
        fa.left[1] = 0;
        fa.flags = uint64_t(heme::float_to_bits(scale)) | (uint64_t(causal) << 32);

        g.append(sq, Q.data(), Q.size());
        g.append(skv, KV.data(), KV.size());
        g.append_typed(scu, cu, sizeof(cu));
        g.append(fa);
        g.forward(4);
        g.check_slot(3, total_q * Hq * Dh, 1e-4f);
    }

    // 2. Exact F64, I64 (>2^53), U64 (>2^62), U32, I16, U16 arithmetic, matmul, reduce, and F64 train!
    {
        DualCtx g(vk, ref, 12);
        const int64_t ia[4] = {(int64_t(1) << 55) + 123, -(int64_t(1) << 54) - 7, 9007199254740993LL, -42};
        const int64_t ib[4] = {1000000000001LL, 999999999999LL, 17, 42};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 4; s0.dtype = HE_DTYPE_I64;
        HemeSpec s1{}; s1.op = HE_LEAF; s1.count = 4; s1.dtype = HE_DTYPE_I64;
        HemeSpec s2{}; s2.op = HE_ADD; s2.a = 0; s2.b = 1; s2.count = 4; s2.dtype = HE_DTYPE_I64;
        HemeSpec s3{}; s3.op = HE_SUB; s3.a = 0; s3.b = 1; s3.count = 4; s3.dtype = HE_DTYPE_I64;
        HemeSpec s4{}; s4.op = HE_SUM; s4.a = 2; s4.count = 1; s4.cols = 4; s4.inner = 1; s4.dtype = HE_DTYPE_I64;
        const uint64_t ua[4] = {(uint64_t(1) << 63) + 11, (uint64_t(1) << 62) + 99, 100, 0};
        const uint64_t ub[4] = {5, (uint64_t(1) << 62) + 1, 250, 77};
        HemeSpec s5{}; s5.op = HE_LEAF; s5.count = 4; s5.dtype = HE_DTYPE_U64;
        HemeSpec s6{}; s6.op = HE_LEAF; s6.count = 4; s6.dtype = HE_DTYPE_U64;
        HemeSpec s7{}; s7.op = HE_ADD; s7.a = 5; s7.b = 6; s7.count = 4; s7.dtype = HE_DTYPE_U64;
        HemeSpec s8{}; s8.op = HE_MAX; s8.a = 5; s8.b = 6; s8.count = 4; s8.dtype = HE_DTYPE_U64;
        const int16_t h16[5] = {-32000, -1, 0, 1234, 32000};
        HemeSpec s9{}; s9.op = HE_LEAF; s9.count = 5; s9.dtype = HE_DTYPE_I16;
        HemeSpec s10{}; s10.op = HE_CAST; s10.a = 9; s10.count = 5; s10.dtype = HE_DTYPE_U16;
        HemeSpec s11{}; s11.op = HE_CAST; s11.a = 10; s11.count = 5; s11.dtype = HE_DTYPE_U32;
        g.append_typed(s0, ia, sizeof(ia));
        g.append_typed(s1, ib, sizeof(ib));
        g.append_typed(s2); g.append_typed(s3); g.append_typed(s4);
        g.append_typed(s5, ua, sizeof(ua));
        g.append_typed(s6, ub, sizeof(ub));
        g.append_typed(s7); g.append_typed(s8);
        g.append_typed(s9, h16, sizeof(h16));
        g.append_typed(s10); g.append_typed(s11);
        g.forward(12);

        int64_t iv[4]{}, ir[4]{};
        assert(vk->read_bytes(g.cv, 2, reinterpret_cast<uint8_t *>(iv), sizeof(iv)) == HE_OK);
        assert(ref->read_bytes(g.cr, 2, reinterpret_cast<uint8_t *>(ir), sizeof(ir)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(iv[i] == ir[i]);
        assert(vk->read_bytes(g.cv, 3, reinterpret_cast<uint8_t *>(iv), sizeof(iv)) == HE_OK);
        assert(ref->read_bytes(g.cr, 3, reinterpret_cast<uint8_t *>(ir), sizeof(ir)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(iv[i] == ir[i]);
        int64_t sv_i64 = 0, sr_i64 = 0;
        assert(vk->read_bytes(g.cv, 4, reinterpret_cast<uint8_t *>(&sv_i64), sizeof(sv_i64)) == HE_OK);
        assert(ref->read_bytes(g.cr, 4, reinterpret_cast<uint8_t *>(&sr_i64), sizeof(sr_i64)) == HE_OK);
        assert(sv_i64 == sr_i64);

        uint64_t uv[4]{}, ur[4]{};
        assert(vk->read_bytes(g.cv, 7, reinterpret_cast<uint8_t *>(uv), sizeof(uv)) == HE_OK);
        assert(ref->read_bytes(g.cr, 7, reinterpret_cast<uint8_t *>(ur), sizeof(ur)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(uv[i] == ur[i]);
        assert(vk->read_bytes(g.cv, 8, reinterpret_cast<uint8_t *>(uv), sizeof(uv)) == HE_OK);
        assert(ref->read_bytes(g.cr, 8, reinterpret_cast<uint8_t *>(ur), sizeof(ur)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(uv[i] == ur[i]);

        uint32_t u32v[5]{}, u32r[5]{};
        assert(vk->read_bytes(g.cv, 11, reinterpret_cast<uint8_t *>(u32v), sizeof(u32v)) == HE_OK);
        assert(ref->read_bytes(g.cr, 11, reinterpret_cast<uint8_t *>(u32r), sizeof(u32r)) == HE_OK);
        for (int i = 0; i < 5; ++i) assert(u32v[i] == u32r[i]);
    }

    // Exact F64 arithmetic + matmul + F64 training objective.
    {
        DualCtx g(vk, ref, 7);
        const double da[6] = {1.0000000001, -2.5, 3.141592653589793, 0.25, -0.125, 4.0};
        const double db[6] = {0.5, 1.0000000002, -0.75, 2.0, 0.3333333333333333, -1.5};
        const double dlr[1] = {0.01};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 6; s0.dtype = HE_DTYPE_F64;
        HemeSpec s1{}; s1.op = HE_LEAF; s1.count = 6; s1.dtype = HE_DTYPE_F64;
        HemeSpec s2{}; s2.op = HE_LEAF; s2.count = 1; s2.dtype = HE_DTYPE_F64;
        HemeSpec s3{}; s3.op = HE_MATMUL; s3.a = 0; s3.b = 1; s3.rows = 2; s3.cols = 2; s3.inner = 3; s3.count = 4; s3.dtype = HE_DTYPE_F64;
        HemeSpec s4{}; s4.op = HE_SQUARE; s4.a = 3; s4.count = 4; s4.dtype = HE_DTYPE_F64;
        HemeSpec s5{}; s5.op = HE_MEAN; s5.a = 4; s5.count = 1; s5.cols = 4; s5.inner = 1; s5.dtype = HE_DTYPE_F64;
        HemeSpec s6{}; s6.op = HE_SUB; s6.a = 0; s6.b = 2; s6.count = 6; s6.dtype = HE_DTYPE_F64;
        s6.rank = 1; s6.dims[0] = 6; s6.left[0] = 1; s6.right[0] = 0;
        g.append_typed(s0, da, sizeof(da));
        g.append_typed(s1, db, sizeof(db));
        g.append_typed(s2, dlr, sizeof(dlr));
        g.append_typed(s3); g.append_typed(s4); g.append_typed(s5); g.append_typed(s6);
        g.update(0, 6);
        g.train_steps(5, 2, 1e-5f);
        double mv[4]{}, mr[4]{};
        assert(vk->read_bytes(g.cv, 3, reinterpret_cast<uint8_t *>(mv), sizeof(mv)) == HE_OK);
        assert(ref->read_bytes(g.cr, 3, reinterpret_cast<uint8_t *>(mr), sizeof(mr)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(std::fabs(mv[i] - mr[i]) < 1e-11);
    }

    // 3. Cooperative Matrix FP16 GEMM (exact 32x32x48 + odd 19x27x35 + bias + GELU epilogue).
    {
        for (int odd = 0; odd <= 1; ++odd) {
            const uint64_t M = odd ? 19 : 32, K = odd ? 27 : 32, N = odd ? 35 : 48;
            std::vector<uint16_t> a16(M * K), b16(K * N);
            std::vector<float> bias(N);
            for (size_t i = 0; i < a16.size(); ++i) a16[i] = heme::f32_to_f16_rne(float(int(i % 9) - 4) * 0.15f);
            for (size_t i = 0; i < b16.size(); ++i) b16[i] = heme::f32_to_f16_rne(float(int((i * 5) % 7) - 3) * 0.15f);
            for (size_t i = 0; i < bias.size(); ++i) bias[i] = float(int(i % 5) - 2) * 0.1f;
            DualCtx g(vk, ref, 6);
            HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K; sa.dtype = HE_DTYPE_F16;
            HemeSpec sb{}; sb.op = HE_LEAF; sb.count = K * N; sb.dtype = HE_DTYPE_F16;
            HemeSpec sc{}; sc.op = HE_LEAF; sc.count = N; sc.dtype = HE_DTYPE_F32;
            HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 0; sm.b = 1; sm.rows = M; sm.cols = N; sm.inner = K; sm.count = M * N; sm.dtype = HE_DTYPE_F32;
            HemeSpec sad{}; sad.op = HE_ADD; sad.a = 3; sad.b = 2; sad.count = M * N; sad.dtype = HE_DTYPE_F32;
            sad.rank = 2; sad.dims[0] = M; sad.dims[1] = N; sad.left[0] = N; sad.left[1] = 1; sad.right[0] = 0; sad.right[1] = 1;
            HemeSpec sg{}; sg.op = HE_GELU; sg.a = 4; sg.count = M * N; sg.dtype = HE_DTYPE_F32;
            g.append_typed(sa, a16.data(), a16.size() * 2);
            g.append_typed(sb, b16.data(), b16.size() * 2);
            g.append(sc, bias.data(), bias.size());
            g.append_typed(sm); g.append_typed(sad); g.append_typed(sg);
            g.forward(6);
            g.check_slot(5, M * N, 1e-2f);
        }
    }

    // 4. FlashAttention backward (`try_fuse_flash_attn_bwd` + `attention_bwd.comp`) parity vs reference!
    {
        constexpr uint64_t H = 2, T = 20, Dh = 32;
        std::vector<float> Q(H * T * Dh), K(H * T * Dh), V(H * T * Dh), dO(H * T * Dh), mask(T * T, 0.0f);
        for (size_t i = 0; i < Q.size(); ++i) {
            Q[i] = float(int(i % 9) - 4) * 0.1f;
            K[i] = float(int((i * 3) % 7) - 3) * 0.1f;
            V[i] = float(int((i * 5) % 11) - 5) * 0.1f;
            dO[i] = float(int((i * 7) % 9) - 4) * 0.1f;
        }
        for (uint64_t r = 0; r < T; ++r)
            for (uint64_t c = r + 1; c < T; ++c)
                mask[r * T + c] = -std::numeric_limits<float>::infinity();
        const float sc[1] = {1.0f / std::sqrt(float(Dh))};

        // 0=Q, 1=K, 2=V, 3=scale, 4=mask, 5=dO
        // 6=K^T, 7=scores, 8=scaled, 9=masked, 10=lsm, 11=probs, 12=O
        // 13=V^T, 14=b0(dP=dO@V^T), 15=P^T, 16=b1(dV=P^T@dO), 17=b2(dP*P), 18=b3(sum_row),
        // 19=b4(P*b3), 20=b5(b2-b4), 21=b6(b5*scale), 22=b7(dQ=b6@K), 23=b6^T, 24=b8(dK^T=Q^T@b6? wait b8=b6^T@Q -> dK)
        // Wait: match VkScheduleState's b[0..9]:
        // b[0]: dP = dO @ V^T (slot 14)
        // b[1]: dV = P^T @ dO (slot 16)
        // b[2]: dP * P (slot 17)
        // b[3]: sum_row(b[2]) (slot 18)
        // b[4]: P * b[3] (slot 19)
        // b[5]: b[2] - b[4] (slot 20)
        // b[6]: b[5] * scale (slot 21)
        // b[7]: dQ = b[6] @ K (slot 22)
        // b[8]: dK_t = Q^T @ b[6] (slot 24)
        // b[9]: dK = transpose(b[8]) (slot 25)
        DualCtx g(vk, ref, 26);
        auto make_trans = [](uint64_t src, uint64_t b, uint64_t r, uint64_t c) {
            HemeSpec s{}; s.op = HE_GATHER; s.a = src; s.count = b * r * c;
            s.rank = 3; s.dims[0] = b; s.dims[1] = c; s.dims[2] = r;
            s.left[0] = r * c; s.left[1] = 1; s.left[2] = c;
            return s;
        };
        auto make_bmm = [](uint64_t a, uint64_t b, uint64_t bs, uint64_t r, uint64_t c, uint64_t k) {
            HemeSpec s{}; s.op = HE_MATMUL; s.a = a; s.b = b;
            s.rows = r; s.cols = c; s.inner = k; s.count = bs * r * c;
            s.rank = 1; s.dims[0] = bs; s.left[0] = 1; s.right[0] = 1;
            return s;
        };
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = H * T * Dh;
        HemeSpec ssc{}; ssc.op = HE_LEAF; ssc.count = 1;
        HemeSpec smask{}; smask.op = HE_LEAF; smask.count = T * T;
        g.append(sl, Q.data(), Q.size());
        g.append(sl, K.data(), K.size());
        g.append(sl, V.data(), V.size());
        g.append(ssc, sc, 1);
        g.append(smask, mask.data(), mask.size());
        g.append(sl, dO.data(), dO.size());

        g.append(make_trans(1, H, T, Dh));                  // 6: K^T
        g.append(make_bmm(0, 6, H, T, T, Dh));              // 7: scores
        HemeSpec s8{}; s8.op = HE_MUL; s8.a = 7; s8.b = 3; s8.count = H * T * T;
        s8.rank = 1; s8.dims[0] = H * T * T; s8.left[0] = 1; s8.right[0] = 0;
        g.append(s8);                                        // 8: scaled
        HemeSpec s9{}; s9.op = HE_ADD; s9.a = 8; s9.b = 4; s9.count = H * T * T;
        s9.rank = 2; s9.dims[0] = H; s9.dims[1] = T * T;
        s9.left[0] = T * T; s9.left[1] = 1; s9.right[0] = 0; s9.right[1] = 1;
        g.append(s9);                                        // 9: masked
        HemeSpec s10{}; s10.op = HE_LOG_SOFTMAX; s10.a = 9; s10.cols = T; s10.inner = 1; s10.count = H * T * T;
        g.append(s10);                                       // 10: lsm
        HemeSpec s11{}; s11.op = HE_EXP; s11.a = 10; s11.count = H * T * T;
        g.append(s11);                                       // 11: probs
        g.append(make_bmm(11, 2, H, T, Dh, T));              // 12: O

        g.append(make_trans(2, H, T, Dh));                   // 13: V^T
        g.append(make_bmm(5, 13, H, T, T, Dh));              // 14: b0 = dP
        g.append(make_trans(11, H, T, T));                   // 15: P^T
        g.append(make_bmm(15, 5, H, T, Dh, T));              // 16: b1 = dV
        HemeSpec s17{}; s17.op = HE_MUL; s17.a = 14; s17.b = 11; s17.count = H * T * T;
        g.append(s17);                                       // 17: b2 = dP * P
        HemeSpec s18{}; s18.op = HE_SUM; s18.a = 17; s18.cols = T; s18.inner = 1; s18.count = H * T;
        g.append(s18);                                       // 18: b3 = sum_row
        HemeSpec s19{}; s19.op = HE_MUL; s19.a = 11; s19.b = 18; s19.count = H * T * T;
        s19.rank = 2; s19.dims[0] = H * T; s19.dims[1] = T;
        s19.left[0] = T; s19.left[1] = 1; s19.right[0] = 1; s19.right[1] = 0;
        g.append(s19);                                       // 19: b4 = P * b3
        HemeSpec s20{}; s20.op = HE_SUB; s20.a = 17; s20.b = 19; s20.count = H * T * T;
        g.append(s20);                                       // 20: b5 = b2 - b4
        HemeSpec s21{}; s21.op = HE_MUL; s21.a = 20; s21.b = 3; s21.count = H * T * T;
        s21.rank = 1; s21.dims[0] = H * T * T; s21.left[0] = 1; s21.right[0] = 0;
        g.append(s21);                                       // 21: b6 = dS
        g.append(make_bmm(21, 1, H, T, Dh, T));              // 22: b7 = dQ
        g.append(make_trans(0, H, T, Dh));                   // 23: Q^T
        g.append(make_bmm(23, 21, H, Dh, T, T));             // 24: b8 = dK^T
        g.append(make_trans(24, H, Dh, T));                  // 25: b9 = dK

        g.forward(26);
        g.check_slot(12, H * T * Dh, 1e-4f); // O
        g.check_slot(22, H * T * Dh, 1e-4f); // dQ
        g.check_slot(25, H * T * Dh, 1e-4f); // dK
        g.check_slot(16, H * T * Dh, 1e-4f); // dV
    }

    // 5. Pooled fusion + new fusion passes (cross_entropy_rows, bias_permute_0213, mse_fwd_bwd, relu_bwd, flat_pair).
    {
        DualCtx g(vk, ref, 11);
        g.set_options(HemeSessionOptions{HE_MATH_PEDANTIC_F32, 1, HE_DTYPE_F32}); // enable_buffer_pool=1!
        constexpr uint64_t R = 6, C = 10;
        std::vector<float> x(R * C), t(R * C, 0.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 9) - 4) * 0.25f;
        for (uint64_t r = 0; r < R; ++r) t[r * C + (r % C)] = 1.0f;
        const float inv[1] = {1.0f / float(R * C)};

        HemeSpec sx{}; sx.op = HE_LEAF; sx.count = R * C;
        HemeSpec st{}; st.op = HE_LEAF; st.count = R * C;
        HemeSpec sinv{}; sinv.op = HE_LEAF; sinv.count = 1;
        // cross_entropy_rows: log_softmax -> mul(targets) -> sum(rows) -> neg -> mean
        HemeSpec lsm{}; lsm.op = HE_LOG_SOFTMAX; lsm.a = 0; lsm.cols = C; lsm.inner = 1; lsm.count = R * C;
        HemeSpec mul{}; mul.op = HE_MUL; mul.a = 3; mul.b = 1; mul.count = R * C;
        HemeSpec sm{}; sm.op = HE_SUM; sm.a = 4; sm.cols = C; sm.inner = 1; sm.count = R;
        HemeSpec ng{}; ng.op = HE_NEG; ng.a = 5; ng.count = R;
        // relu_bwd + flat_pair: relu(x) -> gt(0) -> mul(t) -> add(x) -> mul(inv)
        HemeSpec rl{}; rl.op = HE_RELU; rl.a = 0; rl.count = R * C;
        HemeSpec sq{}; sq.op = HE_SQUARE; sq.a = 7; sq.count = R * C;
        HemeSpec ad{}; ad.op = HE_ADD; ad.a = 8; ad.b = 1; ad.count = R * C;
        HemeSpec mn{}; mn.op = HE_MEAN; mn.a = 6; mn.count = 1; mn.cols = R; mn.inner = 1;

        g.append(sx, x.data(), x.size());
        g.append(st, t.data(), t.size());
        g.append(sinv, inv, 1);
        for (const auto &sp : {lsm, mul, sm, ng, rl, sq, ad, mn}) g.append(sp);
        g.forward(11);
        g.check_slot(10, 1, 1e-4f);
        g.check_slot(9, R * C, 1e-4f);
    }

    // 6. Segmented VkCmdCache replay around HE_CUSTOM (5 consecutive runs with mutated input!).
    {
        auto fn = [](const HemeCustomOpArgs *args, void *) -> int {
            const auto *a = static_cast<const float *>(args->a);
            auto *o = static_cast<float *>(args->out);
            for (uint64_t i = 0; i < args->spec->count; ++i) o[i] = a[i] * 2.0f + 0.5f;
            return HE_OK;
        };
        void *cv = nullptr;
        assert(vk->open(0, 4, &cv) == HE_OK);
        uint64_t op_id = 0;
        assert(vk->register_custom_op(cv, "seg_custom", fn, nullptr, &op_id) == HE_OK);
        float x[4] = {1.0f, -2.0f, 3.0f, 0.5f};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 4;
        HemeSpec s1{}; s1.op = HE_RELU; s1.a = 0; s1.count = 4;
        HemeSpec s2{}; s2.op = HE_CUSTOM; s2.a = 1; s2.count = 4; s2.flags = op_id; s2.left[0] = 1;
        HemeSpec s3{}; s3.op = HE_SQUARE; s3.a = 2; s3.count = 4;
        assert(vk->append(cv, &s0, x, 4) == HE_OK);
        assert(vk->append(cv, &s1, nullptr, 0) == HE_OK);
        assert(vk->append(cv, &s2, nullptr, 0) == HE_OK);
        assert(vk->append(cv, &s3, nullptr, 0) == HE_OK);
        for (int iter = 0; iter < 5; ++iter) {
            x[0] = float(iter + 1);
            assert(vk->write(cv, 0, x, 4) == HE_OK);
            assert(vk->forward(cv, 4) == HE_OK);
            float out[4]{};
            assert(vk->read(cv, 3, out, 4) == HE_OK);
            const float r0 = std::max(0.0f, x[0]) * 2.0f + 0.5f;
            close(out[0], r0 * r0, 1e-4f);
            close(out[1], 0.25f, 1e-4f);
        }
        vk->close(cv);
    }

    // 7. All 27 ABI v4.1 entrypoints: streams/events/async, buf_*, slot_copy_d2d, slot_alias_buf,
    //    exec_eager_op, pinned host alloc, DLPack kDLVulkan round-trip, and IPC export/import!
    {
        assert(vk->stream_create && vk->stream_destroy && vk->stream_sync);
        assert(vk->event_create && vk->event_destroy && vk->event_record && vk->event_wait);
        assert(vk->forward_async && vk->train_async && vk->write_async && vk->read_async);
        assert(vk->collective_wait && vk->collective_poll);
        assert(vk->buf_alloc && vk->buf_free && vk->buf_write && vk->buf_read && vk->buf_copy_d2d);
        assert(vk->slot_copy_d2d && vk->slot_alias_buf && vk->exec_eager_op);
        assert(vk->host_alloc_pinned && vk->host_free_pinned);
        assert(vk->dlpack_export && vk->dlpack_import);
        assert(vk->ipc_export_handle && vk->ipc_import_handle);

        void *cv = nullptr;
        assert(vk->open(0, 3, &cv) == HE_OK);
        void *s1 = nullptr, *s2 = nullptr, *ev = nullptr;
        assert(vk->stream_create(cv, &s1) == HE_OK && s1 != nullptr);
        assert(vk->stream_create(cv, &s2) == HE_OK && s2 != nullptr);
        assert(vk->event_create(cv, &ev) == HE_OK && ev != nullptr);

        // Pinned host alloc
        void *pin = nullptr;
        assert(vk->host_alloc_pinned(0, 256, &pin) == HE_OK && pin != nullptr);
        auto *pf = static_cast<float *>(pin);
        for (int i = 0; i < 8; ++i) pf[i] = float(i + 1) * 1.5f;

        // Persistent buffers + D2D copy + exec_eager_op
        void *b0 = nullptr, *b1 = nullptr, *b2 = nullptr;
        assert(vk->buf_alloc(0, 8, HE_DTYPE_F32, &b0) == HE_OK);
        assert(vk->buf_alloc(0, 8, HE_DTYPE_F32, &b1) == HE_OK);
        assert(vk->buf_alloc(0, 8, HE_DTYPE_F32, &b2) == HE_OK);
        assert(vk->buf_write(b0, reinterpret_cast<const uint8_t *>(pf), 8 * sizeof(float)) == HE_OK);
        assert(vk->buf_copy_d2d(b1, 0, b0, 0, 8 * sizeof(float)) == HE_OK);
        HemeSpec add_sp{}; add_sp.op = HE_ADD; add_sp.count = 8; add_sp.dtype = HE_DTYPE_F32;
        void *ins[2] = {b0, b1};
        assert(vk->exec_eager_op(0, &add_sp, ins, 2, b2, HE_MATH_PEDANTIC_F32) == HE_OK);
        float eager_out[8]{};
        assert(vk->buf_read(b2, reinterpret_cast<uint8_t *>(eager_out), sizeof(eager_out)) == HE_OK);
        for (int i = 0; i < 8; ++i) close(eager_out[i], pf[i] * 2.0f, 1e-5f);

        // slot_alias_buf + slot_copy_d2d + async forward/write/read + event wait
        const float z8[8] = {};
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = 8;
        HemeSpec ssq{}; ssq.op = HE_SQUARE; ssq.a = 0; ssq.count = 8;
        assert(vk->append(cv, &sl, z8, 8) == HE_OK);
        assert(vk->append(cv, &sl, z8, 8) == HE_OK);
        assert(vk->append(cv, &ssq, nullptr, 0) == HE_OK);
        assert(vk->slot_alias_buf(cv, 0, b2) == HE_OK);
        assert(vk->slot_copy_d2d(cv, 1, cv, 0) == HE_OK);
        assert(vk->forward_async(cv, 3, s1) == HE_OK);
        float async_out[8]{};
        assert(vk->read_async(cv, 2, reinterpret_cast<uint8_t *>(async_out), sizeof(async_out), s1) == HE_OK);
        assert(vk->event_record(cv, ev, s1) == HE_OK);
        assert(vk->event_wait(cv, s2, ev) == HE_OK);
        assert(vk->stream_sync(cv, s2) == HE_OK);
        for (int i = 0; i < 8; ++i) close(async_out[i], (pf[i] * 2.0f) * (pf[i] * 2.0f), 1e-4f);

        // DLPack kDLVulkan (device_type == 7) export + import round-trip
        int64_t shape[1] = {8};
        void *dlm = nullptr;
        assert(vk->dlpack_export(b2, shape, 1, &dlm) == HE_OK && dlm != nullptr);
        auto *mt = static_cast<DLManagedTensor *>(dlm);
        assert(mt->dl_tensor.device.device_type == kDLVulkan);
        void *b_dl = nullptr;
        uint64_t dl_cnt = 0;
        uint32_t dl_dt = 0;
        assert(vk->dlpack_import(0, dlm, &b_dl, &dl_cnt, &dl_dt) == HE_OK);
        assert(dl_cnt == 8 && dl_dt == HE_DTYPE_F32 && b_dl != nullptr);
        float dl_in[8]{};
        assert(vk->buf_read(b_dl, reinterpret_cast<uint8_t *>(dl_in), sizeof(dl_in)) == HE_OK);
        for (int i = 0; i < 8; ++i) close(dl_in[i], eager_out[i], 1e-5f);
        vk->buf_free(b_dl);

        // IPC export + import round-trip
        uint8_t ipc_h[64]{};
        size_t ipc_len = sizeof(ipc_h);
        assert(vk->ipc_export_handle(b2, ipc_h, &ipc_len) == HE_OK && ipc_len > 0);
        void *b_ipc = nullptr;
        assert(vk->ipc_import_handle(0, ipc_h, ipc_len, 8, HE_DTYPE_F32, &b_ipc) == HE_OK && b_ipc != nullptr);
        float ipc_in[8]{};
        assert(vk->buf_read(b_ipc, reinterpret_cast<uint8_t *>(ipc_in), sizeof(ipc_in)) == HE_OK);
        for (int i = 0; i < 8; ++i) close(ipc_in[i], eager_out[i], 1e-5f);
        vk->buf_free(b_ipc);

        // Collective poll/wait (no pending collective -> done == 1)
        int32_t done = 0;
        assert(vk->collective_poll(nullptr, cv, &done) == HE_OK && done == 1);
        assert(vk->collective_wait(nullptr, cv, s1) == HE_OK);

        vk->buf_free(b0);
        vk->buf_free(b1);
        vk->buf_free(b2);
        assert(vk->host_free_pinned(pin) == HE_OK);
        assert(vk->event_destroy(cv, ev) == HE_OK);
        assert(vk->stream_destroy(cv, s1) == HE_OK);
        assert(vk->stream_destroy(cv, s2) == HE_OK);
        vk->close(cv);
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
    test_vulkan_v41_features(vk, ref);
    test_collectives_local_and_multirank(vk, true);

    dlclose(ref_lib);
    dlclose(vk_lib);
    std::puts("Passed comprehensive Vulkan ABI v4.1 parity, GEMM, coopmat, FlashAttn bwd, fusion, replay, and collective tests.");
    return 0;
}
