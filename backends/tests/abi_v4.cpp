// Comprehensive host C++17 conformance & parity test suite for C ABI v4 (`HEME_ABI == 4`)
// against `build/libheme_reference.so`: native low-precision storage, typed I/O, HE_CAST,
// HE_QMATMUL (W4A16 INT4/NF4, W8A8, Q4_0, Q8_0), HE_CONV3D, HE_GROUPED_GEMM, HE_PAGED_ATTN,
// HE_CUSTOM + register_custom_op, and both local and multi-threaded multi-rank collectives.
#include "test_v4_helpers.hpp"
#include "../common/dlpack.h"
#include "../common/math.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>

namespace {

using heme_test::close;
using heme_test::close_lib;
using heme_test::encode_nf4;
using heme_test::encode_q4_0;
using heme_test::encode_q8_0;
using heme_test::load_api;
using heme_test::test_collectives_local_and_multirank;
using heme_test::test_trailing_abi_extensions;

// Metal and WebGPU store F64 but compute it in 32-bit floats, so there it only matches to F32 precision.
void close_f64(double got, double expected, double tol, bool exact) {
    assert(std::fabs(got - expected) < (exact ? tol : 1e-5 * std::fabs(expected)));
}

// Frees objects after the library's own static objects are destroyed, as cuda/bridge.c does.
struct ExitGuard {
    void *lib = nullptr;
    const HemeApi *api = nullptr;
    void *buf = nullptr;
    void *comm = nullptr;
    ~ExitGuard() {
        if (comm) api->comm_destroy(comm);
        if (buf) api->buf_free(buf);
        close_lib(lib);
    }
} exit_guard;

void leave_objects_open(const HemeApi *api, void *lib, bool host_comm) {
    exit_guard.lib = lib;
    exit_guard.api = api;
    assert(api->buf_alloc(0, 4, HE_DTYPE_F32, &exit_guard.buf) == HE_OK);
    uint8_t handle[HEME_IPC_HANDLE_SIZE]{};
    size_t len = sizeof(handle);
    assert(api->ipc_export_handle(exit_guard.buf, handle, &len) == HE_OK);
    if (!host_comm) return;
    void *ctx = nullptr;
    len = sizeof(handle);
    assert(api->open(0, 1, &ctx) == HE_OK);
    assert(api->comm_unique_id(handle, &len) == HE_OK);
    assert(api->comm_init_rank(ctx, 1, 0, handle, len, &exit_guard.comm) == HE_OK);
    api->close(ctx);
}

void test_device_discovery_and_large_gemm(const HemeApi *api, bool exact_f64) {
    int32_t count = 0;
    assert(api->device_count(&count) == HE_OK && count >= 1);
    HemeDeviceInfo info{};
    assert(api->device_info(0, &info) == HE_OK);
    assert(info.ordinal == 0 && info.memory_bytes > 0 && info.name[0] != '\0');
    assert(api->device_info(-1, &info) == HE_DEVICE);
    assert(api->device_info(count, &info) == HE_DEVICE);

    // 67 x 73 @ 73 x 59 exercises SIMD unaligned tails, multi-threading, and optional CBLAS.
    constexpr uint64_t M = 67, K = 73, N = 59;
    std::vector<float> A(M * K), B(K * N), ref(M * N, 0.0f);
    for (size_t i = 0; i < A.size(); ++i) A[i] = std::sin(static_cast<float>(i) * 0.13f);
    for (size_t i = 0; i < B.size(); ++i) B[i] = std::cos(static_cast<float>(i) * 0.17f);
    for (uint64_t m = 0; m < M; ++m) {
        for (uint64_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (uint64_t k = 0; k < K; ++k) s += double(A[m * K + k]) * double(B[k * N + n]);
            ref[m * N + n] = static_cast<float>(s);
        }
    }
    void *ctx = nullptr;
    assert(api->open(0, 3, &ctx) == HE_OK);
    HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K;
    HemeSpec sb{}; sb.op = HE_LEAF; sb.count = K * N;
    HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 0; sm.b = 1;
    sm.rows = M; sm.cols = N; sm.inner = K; sm.count = M * N;
    assert(api->append(ctx, &sa, A.data(), A.size()) == HE_OK);
    assert(api->append(ctx, &sb, B.data(), B.size()) == HE_OK);
    assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 3) == HE_OK);
    std::vector<float> out(M * N);
    assert(api->read(ctx, 2, out.data(), out.size()) == HE_OK);
    for (size_t i = 0; i < out.size(); ++i) close(out[i], ref[i], 1e-3f);
    api->close(ctx);

    // Exact F64 DGEMM check (precision beyond float32).
    constexpr uint64_t DM = 17, DK = 19, DN = 15;
    std::vector<double> DA(DM * DK), DB(DK * DN), dref(DM * DN, 0.0);
    for (size_t i = 0; i < DA.size(); ++i) DA[i] = 1.0 + 1e-9 * static_cast<double>(i);
    for (size_t i = 0; i < DB.size(); ++i) DB[i] = -0.5 + 1e-9 * static_cast<double>((i * 3) % 29);
    for (uint64_t m = 0; m < DM; ++m)
        for (uint64_t n = 0; n < DN; ++n)
            for (uint64_t k = 0; k < DK; ++k) dref[m * DN + n] += DA[m * DK + k] * DB[k * DN + n];
    assert(api->open(0, 3, &ctx) == HE_OK);
    HemeSpec sda{}; sda.op = HE_LEAF; sda.count = DM * DK; sda.dtype = HE_DTYPE_F64;
    HemeSpec sdb{}; sdb.op = HE_LEAF; sdb.count = DK * DN; sdb.dtype = HE_DTYPE_F64;
    HemeSpec sdm{}; sdm.op = HE_MATMUL; sdm.a = 0; sdm.b = 1;
    sdm.rows = DM; sdm.cols = DN; sdm.inner = DK; sdm.count = DM * DN; sdm.dtype = HE_DTYPE_F64;
    assert(api->append_typed(ctx, &sda, reinterpret_cast<const uint8_t *>(DA.data()), DA.size() * sizeof(double)) == HE_OK);
    assert(api->append_typed(ctx, &sdb, reinterpret_cast<const uint8_t *>(DB.data()), DB.size() * sizeof(double)) == HE_OK);
    assert(api->append_typed(ctx, &sdm, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 3) == HE_OK);
    std::vector<double> dout(DM * DN);
    assert(api->read_bytes(ctx, 2, reinterpret_cast<uint8_t *>(dout.data()), dout.size() * sizeof(double)) == HE_OK);
    for (size_t i = 0; i < dout.size(); ++i) close_f64(dout[i], dref[i], 1e-11, exact_f64);
    api->close(ctx);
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

    // 2. Explicit HE_CAST across F32 -> F16 -> I32 -> I64 -> BOOL -> F32.
    {
        void *ctx = nullptr;
        assert(api->open(0, 6, &ctx) == HE_OK);
        const float src[4] = {-3.5f, 0.0f, 1.5f, 6.0f};
        HemeSpec s0{}; s0.op = HE_LEAF; s0.count = 4; s0.dtype = HE_DTYPE_F32;
        HemeSpec s1{}; s1.op = HE_CAST; s1.a = 0; s1.count = 4; s1.dtype = HE_DTYPE_F16;
        HemeSpec s2{}; s2.op = HE_CAST; s2.a = 1; s2.count = 4; s2.dtype = HE_DTYPE_I32;
        HemeSpec s3{}; s3.op = HE_CAST; s3.a = 2; s3.count = 4; s3.dtype = HE_DTYPE_I64;
        HemeSpec s4{}; s4.op = HE_CAST; s4.a = 3; s4.count = 4; s4.dtype = HE_DTYPE_BOOL;
        HemeSpec s5{}; s5.op = HE_CAST; s5.a = 4; s5.count = 4; s5.dtype = HE_DTYPE_F32;

        assert(api->append(ctx, &s0, src, 4) == HE_OK);
        assert(api->append_typed(ctx, &s1, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s2, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s3, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s4, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &s5, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 6) == HE_OK);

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

// Values that F32 cannot hold must survive every operation that only moves, adds or ranks them.
template <class T>
void check_moves(const HemeApi *api, uint32_t dtype, T base, T step, bool exact_sums) {
    constexpr uint64_t N = 6;
    T x[N];
    const int rank[N] = {3, 0, 5, 1, 4, 2};
    for (uint64_t i = 0; i < N; ++i) x[i] = static_cast<T>(base + step * static_cast<T>(rank[i]));
    const int32_t idx[2] = {5, 2};

    const auto leaf = [](uint64_t count, uint32_t dt) {
        HemeSpec s{}; s.op = HE_LEAF; s.count = count; s.dtype = dt;
        return s;
    };
    // Along one axis of length N: slots 0, 1 and 2 hold x, the indices, and the first two values of x.
    const auto along = [&](uint64_t op, uint64_t cols, uint64_t count) {
        HemeSpec s{}; s.op = op; s.a = 0; s.b = 1; s.c = 2; s.rows = s.inner = 1; s.cols = cols; s.count = count;
        s.left[0] = N; s.dtype = dtype;
        return s;
    };
    struct Case { HemeSpec spec; std::vector<T> want; bool sums; };
    std::vector<Case> cases;
    HemeSpec s = along(HE_SLICE, 3, 3); s.left[1] = 1; s.left[2] = 2;
    cases.push_back({s, {x[1], x[3], x[5]}, false});
    s = along(HE_CONCAT, N + 2, N + 2); s.b = 2; s.left[1] = 2;
    cases.push_back({s, {x[0], x[1], x[2], x[3], x[4], x[5], x[0], x[1]}, false});
    s = along(HE_PAD, N, N + 2); s.left[0] = s.left[1] = 1; s.left[2] = 2; // repeats the edges
    cases.push_back({s, {x[0], x[0], x[1], x[2], x[3], x[4], x[5], x[5]}, false});
    cases.push_back({along(HE_GATHER_AXIS, 2, 2), {x[5], x[2]}, false});
    cases.push_back({along(HE_INDEX_SELECT, 2, 2), {x[5], x[2]}, false});
    const std::vector<T> added = {x[0], x[1], static_cast<T>(x[2] + x[1]), x[3], x[4], static_cast<T>(x[5] + x[0])};
    cases.push_back({along(HE_SCATTER_ADD, 2, N), added, true});
    cases.push_back({along(HE_INDEX_ADD, 2, N), added, true});
    for (const uint64_t op : {HE_UNFOLD, HE_FOLD}) { // 1x1 windows over a 2x3 image
        s = HemeSpec{}; s.op = op; s.a = 0; s.count = N; s.dtype = dtype; s.rank = 4;
        s.dims[0] = s.dims[3] = 1; s.dims[1] = s.rows = 2; s.dims[2] = s.cols = 3;
        s.left[0] = s.left[1] = s.left[2] = 1;
        cases.push_back({s, std::vector<T>(x, x + N), op == HE_FOLD});
    }

    const uint64_t slots = 3 + cases.size() + 1;
    void *ctx = nullptr;
    assert(api->open(0, slots, &ctx) == HE_OK);
    HemeSpec l = leaf(N, dtype);
    assert(api->append_typed(ctx, &l, reinterpret_cast<const uint8_t *>(x), sizeof(x)) == HE_OK);
    l = leaf(2, HE_DTYPE_I32);
    assert(api->append_typed(ctx, &l, reinterpret_cast<const uint8_t *>(idx), sizeof(idx)) == HE_OK);
    l = leaf(2, dtype);
    assert(api->append_typed(ctx, &l, reinterpret_cast<const uint8_t *>(x), 2 * sizeof(T)) == HE_OK);
    for (const Case &c : cases) assert(api->append_typed(ctx, &c.spec, nullptr, 0) == HE_OK);
    HemeSpec top = along(HE_TOPK_INDICES, N, N); top.left[0] = N; top.flags = 1; top.dtype = HE_DTYPE_I32;
    assert(api->append_typed(ctx, &top, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, slots) == HE_OK);
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<T> got(cases[i].want.size());
        assert(api->read_bytes(ctx, 3 + i, reinterpret_cast<uint8_t *>(got.data()), got.size() * sizeof(T)) == HE_OK);
        for (size_t j = 0; j < got.size(); ++j) {
            if (cases[i].sums && !exact_sums) close_f64(static_cast<double>(got[j]), static_cast<double>(cases[i].want[j]), 0.0, false);
            else assert(got[j] == cases[i].want[j]);
        }
    }
    int32_t order[N]{};
    assert(api->read_bytes(ctx, slots - 1, reinterpret_cast<uint8_t *>(order), sizeof(order)) == HE_OK);
    for (uint64_t i = 0; i < N; ++i) assert(rank[order[i]] == static_cast<int>(N - 1 - i));
    api->close(ctx);
}

// Long rows, which GPUs split over many lanes: sum, argmax, top 3, and 5 sums over scattered elements.
template <class T>
void check_long_rows(const HemeApi *api, uint32_t dtype, T base, uint64_t N) {
    constexpr uint64_t BINS = 5;
    std::vector<T> x(N);
    std::vector<int32_t> bin(N);
    T zeros[BINS]{}, sums[BINS]{}, total = 0, got_sums[BINS]{}, got_total{};
    int32_t top[3]{}, best = -1;
    for (uint64_t i = 0; i < N; ++i) {
        const uint64_t rank = i * 7919 % N; // every number below N once
        x[i] = static_cast<T>(base + static_cast<T>(rank));
        bin[i] = static_cast<int32_t>(i * i % BINS);
        total = static_cast<T>(total + x[i]);
        sums[bin[i]] = static_cast<T>(sums[bin[i]] + x[i]);
        if (rank + 3 >= N) top[N - 1 - rank] = static_cast<int32_t>(i);
    }
    HemeSpec s[7]{};
    s[0].count = s[1].count = N; s[2].count = BINS;
    s[0].dtype = s[2].dtype = s[3].dtype = s[6].dtype = dtype;
    s[1].dtype = s[4].dtype = s[5].dtype = HE_DTYPE_I32;
    for (int i = 3; i < 7; ++i) { s[i].rows = s[i].inner = s[i].count = 1; s[i].cols = N; }
    s[3].op = HE_SUM; s[4].op = HE_ARGMAX; s[5].op = HE_TOPK_INDICES; s[6].op = HE_INDEX_ADD;
    s[5].count = s[5].left[0] = 3; s[5].flags = 1;
    s[6].a = 2; s[6].b = 1; s[6].c = 0; s[6].count = s[6].left[0] = BINS;
    void *ctx = nullptr;
    assert(api->open(0, 7, &ctx) == HE_OK);
    assert(api->append_typed(ctx, &s[0], reinterpret_cast<const uint8_t *>(x.data()), N * sizeof(T)) == HE_OK);
    assert(api->append_typed(ctx, &s[1], reinterpret_cast<const uint8_t *>(bin.data()), N * sizeof(int32_t)) == HE_OK);
    assert(api->append_typed(ctx, &s[2], reinterpret_cast<const uint8_t *>(zeros), sizeof(zeros)) == HE_OK);
    for (int i = 3; i < 7; ++i) assert(api->append_typed(ctx, &s[i], nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 7) == HE_OK);
    int32_t got_top[3]{};
    assert(api->read_bytes(ctx, 3, reinterpret_cast<uint8_t *>(&got_total), sizeof(T)) == HE_OK);
    assert(api->read_bytes(ctx, 4, reinterpret_cast<uint8_t *>(&best), sizeof(best)) == HE_OK);
    assert(api->read_bytes(ctx, 5, reinterpret_cast<uint8_t *>(got_top), sizeof(got_top)) == HE_OK);
    assert(api->read_bytes(ctx, 6, reinterpret_cast<uint8_t *>(got_sums), sizeof(got_sums)) == HE_OK);
    assert(got_total == total && best == top[0]);
    for (int i = 0; i < 3; ++i) assert(got_top[i] == top[i]);
    for (uint64_t i = 0; i < BINS; ++i) assert(got_sums[i] == sums[i]);
    api->close(ctx);
}

// Functions of integers, NaN, and indices that are not whole numbers.
void test_special_values(const HemeApi *api) {
    const float x[4] = {2.25f, NAN, 9.0f, -1.0f}, at[4] = {1.5f, 2.0f, 4.0f, 3.0f};
    const float power[4] = {0.0f, 0.0f, 0.0f, INFINITY};
    const int32_t n[4] = {0, 4, 9, 100}, three[4] = {3, 3, 3, 3};
    struct Case { uint64_t op, a, b, count; uint32_t dtype; double want[4]; };
    const Case cases[] = {
        {HE_RELU, 0, 0, 4, HE_DTYPE_F32, {2.25, NAN, 9, 0}},
        {HE_SIGN, 0, 0, 4, HE_DTYPE_F32, {1, NAN, 1, -1}},
        {HE_NE, 0, 0, 4, HE_DTYPE_F32, {0, 1, 0, 0}},
        {HE_CAST, 0, 0, 4, HE_DTYPE_BOOL, {1, 1, 1, 1}},
        {HE_ARGMAX, 0, 0, 1, HE_DTYPE_I32, {2}},
        {HE_REDUCE_MAX, 0, 0, 1, HE_DTYPE_F32, {NAN}},
        {HE_GATHER_AXIS, 0, 1, 4, HE_DTYPE_F32, {0, 9, 0, -1}},
        {HE_SQRT, 2, 0, 4, HE_DTYPE_I32, {0, 2, 3, 10}},
        {HE_POW, 2, 3, 4, HE_DTYPE_I32, {0, 64, 729, 1000000}},
        {HE_POW, 0, 4, 4, HE_DTYPE_F64, {1, 1, 1, 1}},
    };
    const uint64_t slots = 5 + sizeof(cases) / sizeof(cases[0]);
    void *ctx = nullptr;
    assert(api->open(0, slots, &ctx) == HE_OK);
    HemeSpec l{}; l.op = HE_LEAF; l.count = 4;
    assert(api->append(ctx, &l, x, 4) == HE_OK && api->append(ctx, &l, at, 4) == HE_OK);
    l.dtype = HE_DTYPE_I32;
    for (const int32_t *v : {n, three}) assert(api->append_typed(ctx, &l, reinterpret_cast<const uint8_t *>(v), sizeof(n)) == HE_OK);
    l.dtype = HE_DTYPE_F32;
    assert(api->append(ctx, &l, power, 4) == HE_OK);
    for (const Case &c : cases) {
        HemeSpec s{}; s.op = c.op; s.a = c.a; s.b = c.b; s.count = c.count; s.dtype = c.dtype;
        if (heme::is_reduce_op(c.op) || c.op == HE_GATHER_AXIS) { s.rows = s.inner = 1; s.cols = 4; }
        if (c.op == HE_GATHER_AXIS) s.left[0] = 4;
        if (heme::is_binary_op(c.op)) { s.rank = 1; s.dims[0] = 4; s.left[0] = s.right[0] = 1; }
        assert(api->append_typed(ctx, &s, nullptr, 0) == HE_OK);
    }
    assert(api->forward(ctx, slots) == HE_OK);
    for (uint64_t i = 5; i < slots; ++i) {
        const Case &c = cases[i - 5];
        uint8_t raw[32]{};
        assert(api->read_bytes(ctx, i, raw, c.count * (c.dtype == HE_DTYPE_BOOL ? 1 : c.dtype == HE_DTYPE_F64 ? 8 : 4)) == HE_OK);
        for (uint64_t j = 0; j < c.count; ++j) {
            const double got = heme::load_scalar_as_f64(raw, c.dtype, j);
            assert(std::isnan(c.want[j]) ? std::isnan(got) : got == c.want[j]);
        }
    }
    api->close(ctx);

    // A NaN early in a long row does not hide the best element.
    std::vector<double> row(3000, 1.0);
    row[5] = NAN; row[261] = 2.0;
    HemeSpec lr{}; lr.op = HE_LEAF; lr.count = row.size(); lr.dtype = HE_DTYPE_F64;
    HemeSpec am{}; am.op = HE_ARGMAX; am.rows = am.inner = am.count = 1; am.cols = row.size(); am.dtype = HE_DTYPE_I32;
    int32_t best = -1;
    assert(api->open(0, 2, &ctx) == HE_OK);
    assert(api->append_typed(ctx, &lr, reinterpret_cast<const uint8_t *>(row.data()), row.size() * sizeof(double)) == HE_OK);
    assert(api->append_typed(ctx, &am, nullptr, 0) == HE_OK && api->forward(ctx, 2) == HE_OK);
    assert(api->read_bytes(ctx, 1, reinterpret_cast<uint8_t *>(&best), sizeof(best)) == HE_OK && best == 261);
    api->close(ctx);
}

// A negative float becomes 0 in an unsigned type. Integers wrap around.
void test_negative_to_unsigned(const HemeApi *api) {
    const float x[4] = {-1.5f, -0.5f, -200.0f, 3.75f};
    std::vector<HemeSpec> specs(1);
    specs[0].op = HE_LEAF; specs[0].count = 4;
    for (const uint32_t from : {HE_DTYPE_F32, HE_DTYPE_F16, HE_DTYPE_BF16, HE_DTYPE_F64, HE_DTYPE_I32}) {
        HemeSpec s{}; s.op = HE_CAST; s.count = 4; s.dtype = from;
        specs.push_back(s);
        const uint64_t src = specs.size() - 1;
        for (const uint32_t to : {HE_DTYPE_U8, HE_DTYPE_U16, HE_DTYPE_U32, HE_DTYPE_U64}) {
            s.a = src; s.dtype = to;
            specs.push_back(s);
            HemeSpec p{}; p.op = HE_PAD; p.a = specs.size() - 1; p.dtype = to; p.count = 5; p.cols = 4;
            p.rows = p.inner = p.left[0] = 1; p.left[2] = HE_PAD_CONSTANT; p.flags = heme::float_to_bits(-1.0f);
            specs.push_back(p);
        }
    }
    void *ctx = nullptr;
    assert(api->open(0, specs.size(), &ctx) == HE_OK && api->append(ctx, &specs[0], x, 4) == HE_OK);
    for (size_t i = 1; i < specs.size(); ++i) assert(api->append_typed(ctx, &specs[i], nullptr, 0) == HE_OK);
    assert(api->forward(ctx, specs.size()) == HE_OK);
    for (size_t i = 1; i < specs.size(); ++i) {
        if (specs[i].op != HE_PAD) continue;
        const uint32_t dt = static_cast<uint32_t>(specs[i].dtype);
        const bool wraps = specs[specs[specs[i].a].a].dtype == HE_DTYPE_I32;
        uint64_t bytes = 0;
        uint8_t raw[40]{};
        assert(heme::dtype_byte_size(dt, 5, bytes) && api->read_bytes(ctx, i, raw, bytes) == HE_OK);
        const uint64_t top = ~uint64_t(0) >> (64 - 8 * bytes / 5);
        const uint64_t want[5] = {0, wraps ? top : 0, 0, wraps ? top - 199 : 0, 3};
        for (uint64_t j = 0; j < 5; ++j) assert(heme::load_scalar_as_u64(raw, dt, j) == want[j]);
    }
    api->close(ctx);
}

// 0.9f + 0.1f is just below 1 in F64. The sum is rounded to F32 first, so an integer result is 1.
void test_f32_sum_into_integer(const HemeApi *api) {
    const float x[2] = {0.9f, 0.1f};
    HemeSpec l{}; l.op = HE_LEAF; l.count = 2;
    HemeSpec s{}; s.op = HE_SUM; s.cols = 2; s.inner = s.count = 1; s.dtype = HE_DTYPE_I32;
    void *ctx = nullptr;
    int32_t sum = 0;
    assert(api->open(0, 2, &ctx) == HE_OK && api->append(ctx, &l, x, 2) == HE_OK);
    assert(api->append_typed(ctx, &s, nullptr, 0) == HE_OK && api->forward(ctx, 2) == HE_OK);
    assert(api->read_bytes(ctx, 1, reinterpret_cast<uint8_t *>(&sum), sizeof(sum)) == HE_OK && sum == 1);
    api->close(ctx);
}

// A long chain of ops whose operands all need a conversion.
void test_many_mixed_index_adds(const HemeApi *api) {
    constexpr uint64_t OPS = 96;
    const float a[2] = {0.5f, 2.0f};
    const int32_t at[3] = {1, 0, 1}, add[3] = {1, 2, 3};
    HemeSpec l{}; l.op = HE_LEAF; l.count = 2;
    void *ctx = nullptr;
    assert(api->open(0, OPS + 3, &ctx) == HE_OK && api->append(ctx, &l, a, 2) == HE_OK);
    l.count = 3; l.dtype = HE_DTYPE_I32;
    for (const int32_t *v : {at, add}) assert(api->append_typed(ctx, &l, reinterpret_cast<const uint8_t *>(v), sizeof(at)) == HE_OK);
    HemeSpec s{}; s.op = HE_INDEX_ADD; s.b = 1; s.c = 2; s.rows = s.inner = 1; s.cols = 3; s.count = s.left[0] = 2;
    for (uint64_t i = 0; i < OPS; ++i) {
        s.a = i ? i + 2 : 0;
        assert(api->append_typed(ctx, &s, nullptr, 0) == HE_OK);
    }
    float got[2]{};
    assert(api->forward(ctx, OPS + 3) == HE_OK && api->read(ctx, OPS + 2, got, 2) == HE_OK);
    assert(got[0] == 0.5f + 2 * OPS && got[1] == 2.0f + 4 * OPS);
    api->close(ctx);
}

// An F64 index that is not a whole number is skipped, also if it would be one as an F32.
void test_index_adds_with_f64_indices(const HemeApi *api) {
    const float a[2] = {0.5f, 2.0f}, add[3] = {1.0f, 2.0f, 4.0f};
    const double at[3] = {1.0, 1.0 + 0x1p-40, 0.0};
    HemeSpec l{}; l.op = HE_LEAF; l.count = 2;
    HemeSpec s{}; s.a = 0; s.b = 1; s.c = 2; s.rows = s.inner = 1; s.cols = 3; s.count = s.left[0] = 2;
    void *ctx = nullptr;
    assert(api->open(0, 5, &ctx) == HE_OK && api->append(ctx, &l, a, 2) == HE_OK);
    l.count = 3; l.dtype = HE_DTYPE_F64;
    assert(api->append_typed(ctx, &l, reinterpret_cast<const uint8_t *>(at), sizeof(at)) == HE_OK);
    l.dtype = HE_DTYPE_F32;
    assert(api->append(ctx, &l, add, 3) == HE_OK);
    for (const uint64_t op : {HE_INDEX_ADD, HE_SCATTER_ADD}) {
        s.op = op;
        assert(api->append(ctx, &s, nullptr, 0) == HE_OK);
    }
    assert(api->forward(ctx, 5) == HE_OK);
    for (const uint64_t slot : {3, 4}) {
        float got[2]{};
        assert(api->read(ctx, slot, got, 2) == HE_OK && got[0] == 4.5f && got[1] == 3.0f);
    }
    api->close(ctx);
}

// Sessions on several threads, each with its own kind of operation.
void test_parallel_sessions(const HemeApi *api) {
    static constexpr uint64_t N = 1 << 16; // static: MSVC wants a capture otherwise
    std::vector<std::thread> threads;
    for (const uint64_t op : {HE_SQRT, HE_MATMUL, HE_SUM, HE_LOG_SOFTMAX}) {
        threads.emplace_back([api, op] {
            std::vector<float> x(N);
            for (uint64_t i = 0; i < N; ++i) x[i] = static_cast<float>(i % 13);
            HemeSpec l{}; l.op = HE_LEAF; l.count = N;
            HemeSpec s{}; s.op = op; s.count = op == HE_SUM ? N / 64 : N;
            if (op != HE_SQRT) { s.cols = 64; s.inner = 1; }
            if (op == HE_MATMUL) { s.rows = s.inner = 64; s.rank = 1; s.dims[0] = 16; s.left[0] = s.right[0] = 1; }
            void *ctx = nullptr;
            assert(api->open(0, 2, &ctx) == HE_OK);
            assert(api->append(ctx, &l, x.data(), N) == HE_OK && api->append(ctx, &s, nullptr, 0) == HE_OK);
            std::vector<float> first(s.count), got(s.count);
            for (int i = 0; i < 20; ++i) {
                assert(api->write(ctx, 0, x.data(), N) == HE_OK && api->forward(ctx, 2) == HE_OK);
                assert(api->read(ctx, 1, got.data(), got.size()) == HE_OK);
                if (i == 0) first = got;
                assert(got == first);
            }
            api->close(ctx);
        });
    }
    for (std::thread &t : threads) t.join();
}

// While a session works on its stream, a second thread waits for the stream, runs another session on it, and records an
// event for which the first thread waits.
void test_stream_on_two_threads(const HemeApi *api) {
    static constexpr uint64_t N = 1 << 16;
    static constexpr int kSteps = 40;
    void *ctx[2] = {}, *stream = nullptr, *shared = nullptr;
    HemeSpec l{}; l.op = HE_LEAF; l.count = N;
    HemeSpec s{}; s.op = HE_NEG; s.count = N;
    const std::vector<float> zero(N);
    for (void *&c : ctx) {
        assert(api->open(0, 9, &c) == HE_OK && api->append(c, &l, zero.data(), N) == HE_OK);
        for (s.a = 0; s.a < 8; ++s.a) assert(api->append(c, &s, nullptr, 0) == HE_OK);
    }
    assert(api->stream_create(ctx[0], &stream) == HE_OK && api->event_create(ctx[0], &shared) == HE_OK);
    const auto run = [&](void *c) {
        void *event = nullptr;
        std::vector<float> x(N), got(N);
        assert(api->event_create(c, &event) == HE_OK);
        for (int i = 0; i < kSteps; ++i) {
            std::fill(x.begin(), x.end(), static_cast<float>(i));
            assert(api->write(c, 0, x.data(), N) == HE_OK);
            assert(api->forward_async(c, 9, stream) == HE_OK);
            std::this_thread::sleep_for(std::chrono::microseconds(50)); // the other thread now waits for this work
            assert(api->event_record(c, event, stream) == HE_OK);
            assert(api->event_wait(c, stream, event) == HE_OK && api->stream_sync(c, stream) == HE_OK);
            assert(api->read(c, 8, got.data(), N) == HE_OK && got == x);
            for (int k = 0; k < 20; ++k) {
                assert((c == ctx[1] ? api->event_record(c, shared, stream) : api->event_wait(c, stream, shared)) == HE_OK);
            }
            for (int k = 0; c == ctx[1] && k < 50; ++k) assert(api->stream_sync(c, stream) == HE_OK);
        }
        assert(api->event_destroy(c, event) == HE_OK);
    };
    std::thread other(run, ctx[1]);
    run(ctx[0]);
    other.join();
    assert(api->event_destroy(ctx[0], shared) == HE_OK && api->stream_destroy(ctx[0], stream) == HE_OK);
    for (void *c : ctx) api->close(c);
}

// A training step returns its own error even if another thread syncs its stream first. Otherwise it would keep the bad weights.
void test_training_error_on_two_threads(const HemeApi *api) {
    void *ctx = nullptr, *stream = nullptr;
    HemeSpec l{}; l.op = HE_LEAF; l.count = 1;
    HemeSpec s{}; s.op = HE_NEG; s.count = 1;
    assert(api->open(0, 4, &ctx) == HE_OK);
    for (const float x : {std::numeric_limits<float>::quiet_NaN(), 1.0f}) { // the weight, and the input of the loss
        assert(api->append(ctx, &l, &x, 1) == HE_OK && api->append(ctx, &s, nullptr, 0) == HE_OK);
        s.a = 2;
    }
    assert(api->update(ctx, 0, 1) == HE_OK);
    assert(api->stream_create(ctx, &stream) == HE_OK);
    std::atomic<bool> done{false};
    std::thread other([&] { while (!done) api->stream_sync(ctx, stream); });
    for (int i = 0; i < 100; ++i) {
        float loss = 0.0f;
        assert(api->train_async(ctx, 3, stream, &loss) == HE_NONFINITE);
    }
    done = true;
    other.join();
    assert(api->stream_destroy(ctx, stream) == HE_OK);
    api->close(ctx);
}

// More elements than one WebGPU dispatch can cover.
void test_large_op(const HemeApi *api) {
    constexpr uint64_t N = (1 << 24) + 300;
    std::vector<float> x(N), y(N);
    for (uint64_t i = 0; i < N; ++i) x[i] = static_cast<float>(i % 251);
    HemeSpec leaf{}; leaf.op = HE_LEAF; leaf.count = N;
    HemeSpec neg{}; neg.op = HE_NEG; neg.count = N;
    void *ctx = nullptr;
    assert(api->open(0, 2, &ctx) == HE_OK);
    assert(api->append(ctx, &leaf, x.data(), N) == HE_OK && api->append(ctx, &neg, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 2) == HE_OK && api->read(ctx, 1, y.data(), N) == HE_OK);
    for (uint64_t i = 0; i < N; ++i) assert(y[i] == -x[i]);
    api->close(ctx);
}

// Backends run some groups of ops in one step. The results must be those of one op at a time.
void test_fused_steps(const HemeApi *api) {
    static constexpr uint64_t N = 64;
    std::vector<float> x(N), w(N);
    uint64_t shift = 0;
    HemeSpec leaf{}; leaf.op = HE_LEAF; leaf.count = N;
    const auto op = [](uint64_t code, uint64_t a, uint64_t b) {
        HemeSpec s{}; s.op = code; s.a = a; s.b = b; s.count = N; s.cols = 8; s.inner = 1;
        return s;
    };
    const auto check = [&](const std::vector<HemeSpec> &ops, bool nan = false) { // slots 0 and 1 are x and w
        const uint64_t slots = ops.size() + 2;
        ++shift; // new values each time: memory may still hold the previous ones
        for (uint64_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((i * 7 + shift) % N) / 16.0f - 2.0f;
            w[i] = static_cast<float>((i * 5 + shift) % N) / 32.0f - 1.0f;
        }
        if (nan) x[3] = NAN;
        void *ctx = nullptr;
        std::vector<void *> bufs(slots);
        for (uint64_t i = 0; i < slots; ++i) {
            assert(api->buf_alloc(0, i < 2 ? N : ops[i - 2].count, HE_DTYPE_F32, &bufs[i]) == HE_OK);
        }
        assert(api->buf_write(bufs[0], reinterpret_cast<const uint8_t *>(x.data()), N * sizeof(float)) == HE_OK);
        assert(api->buf_write(bufs[1], reinterpret_cast<const uint8_t *>(w.data()), N * sizeof(float)) == HE_OK);
        assert(api->open(0, slots, &ctx) == HE_OK);
        assert(api->append(ctx, &leaf, x.data(), N) == HE_OK && api->append(ctx, &leaf, w.data(), N) == HE_OK);
        for (uint64_t i = 2; i < slots; ++i) {
            assert(api->append(ctx, &ops[i - 2], nullptr, 0) == HE_OK);
            HemeSpec s = ops[i - 2];
            void *const in[2] = {bufs[s.a], bufs[s.b]};
            s.a = 0; s.b = 1;
            assert(api->exec_eager_op(0, &s, in, 2, bufs[i], 0) == HE_OK);
        }
        assert(api->forward(ctx, slots) == HE_OK);
        for (uint64_t i = slots; i-- > 2;) { // the last one first: a read may run a skipped op
            std::vector<float> want(ops[i - 2].count), got(want.size());
            assert(api->buf_read(bufs[i], reinterpret_cast<uint8_t *>(want.data()), want.size() * sizeof(float)) == HE_OK);
            assert(api->read(ctx, i, got.data(), got.size()) == HE_OK);
            for (uint64_t k = 0; k < want.size(); ++k) {
                if (std::isnan(want[k])) assert(std::isnan(got[k]));
                else close(got[k], want[k]);
            }
            assert(!nan || i != slots - 1 || std::isnan(want[0]));
        }
        api->close(ctx);
        for (void *b : bufs) api->buf_free(b);
    };
    for (const uint64_t f : {HE_RELU, HE_POSITIVE, HE_TANH, HE_SIGMOID, HE_SILU, HE_GELU, HE_EXP, HE_LOG_SOFTMAX}) {
        for (const uint64_t g : {HE_MUL, HE_ADD, HE_SUB}) {
            HemeSpec sum = op(HE_SUM, 3, 0), neg = op(HE_NEG, 4, 0);
            sum.count = neg.count = N / 8;
            check({op(f, 0, 0), op(g, 2, 2), sum, neg});                   // f(x) with itself
            check({op(f, 0, 0), op(HE_POSITIVE, 1, 0), op(g, 2, 3)});      // another step may take the last two
            check({op(f, 0, 0), op(HE_MUL, 2, 1), op(g, 3, 2)});           // f(x) * w, then f(x) again
        }
    }
    HemeSpec t = op(HE_GATHER, 0, 0), m = op(HE_MATMUL, 2, 1);             // (f(x)^T w), then f(x) again
    t.rank = 2; t.dims[0] = t.dims[1] = 8; t.left[0] = 1; t.left[1] = 8;
    m.rows = m.inner = 8;
    for (const uint64_t f : {HE_RELU, HE_TANH, HE_POSITIVE}) {
        t.a = 2; m.a = 3;
        check({op(f, 0, 0), t, op(HE_MUL, 2, 1), m});
        check({op(HE_MUL, 0, 1), t, op(f, 2, 0), op(HE_MUL, 4, 1), m});
    }
    HemeSpec bias = op(HE_SUM, 1, 0), biased = op(HE_ADD, 3, 2);           // m = x w, then (m + bias) + m
    bias.count = 8;
    biased.rank = 2; biased.dims[0] = biased.dims[1] = 8;
    biased.left[0] = 8; biased.left[1] = biased.right[1] = 1;
    m.a = 0;
    check({bias, m, biased, op(HE_ADD, 4, 3)});
    for (const uint64_t f : {HE_RELU, HE_GELU, HE_SILU}) {                 // f(m + bias) and f(m) keep a NaN
        check({bias, m, biased, op(f, 4, 0)}, true);
        check({m, op(f, 2, 0)}, true);
    }
    t.a = 0; m.a = 3; biased.a = 4;                                        // the same with x^T w
    check({bias, t, m, biased, op(HE_ADD, 5, 4)});
    HemeSpec scale = op(HE_MEAN, 1, 0), scaled = op(HE_MUL, 0, 2);         // m = x * scale, then softmax(m + m)
    scale.count = 1; scale.cols = N;
    scaled.rank = 1; scaled.dims[0] = N; scaled.left[0] = 1;
    check({scale, scaled, op(HE_ADD, 3, 3), op(HE_LOG_SOFTMAX, 4, 0), op(HE_EXP, 5, 0)});
    HemeSpec mean = op(HE_MEAN, 3, 0), eps = op(HE_ADD, 4, 2), root = op(HE_RSQRT, 5, 0);
    HemeSpec norm = op(HE_MUL, 0, 6), rescaled = op(HE_MUL, 7, 6);         // RMSNorm scaled by its own 1 / rms
    mean.count = eps.count = root.count = 8;
    eps.rank = 1; eps.dims[0] = 8; eps.left[0] = 1;
    norm.rank = 2; norm.dims[0] = norm.dims[1] = 8;
    norm.left[0] = 8; norm.left[1] = norm.right[0] = 1;
    rescaled.rank = 2; rescaled.dims[0] = rescaled.dims[1] = 8;
    rescaled.left[0] = 8; rescaled.left[1] = rescaled.right[1] = 1;
    check({scale, op(HE_SQUARE, 0, 0), mean, eps, root, norm, rescaled});
}

// A fused norm or attention skips slots, but its result must be that of the separate ops.
void test_fused_norms_and_attention(const HemeApi *api) {
    uint64_t R = 40;
    uint64_t C = 32;
    std::vector<HemeSpec> ops;
    std::vector<std::vector<float>> data;
    const auto leaf = [&](uint64_t count, float scale, float offset = 0.0f) -> uint64_t {
        HemeSpec s{}; s.op = HE_LEAF; s.count = count;
        ops.push_back(s);
        data.emplace_back(count);
        for (uint64_t i = 0; i < count; ++i) {
            data.back()[i] = (static_cast<float>((i * 7 + i / C + ops.size()) % 13) / 6.0f - 1.0f) * scale + offset;
        }
        return ops.size() - 1;
    };
    const auto put = [&](HemeSpec s) -> uint64_t { ops.push_back(s); data.emplace_back(); return ops.size() - 1; };
    const auto add = [&](uint64_t op, uint64_t a, uint64_t b = 0) { // b: as large as a, one per row, one per column or one
        HemeSpec s{}; s.op = op; s.a = a; s.b = b; s.count = ops[a].count;
        const uint64_t n = ops[b].count;
        if (heme::is_binary_op(op) && n != s.count) {
            s.rank = n == 1 ? 1 : 2;
            s.dims[0] = n == 1 ? s.count : s.count / C; s.dims[1] = n == 1 ? 0 : C;
            s.left[0] = n == 1 ? 1 : C; s.left[1] = n == 1 ? 0 : 1;
            s.right[0] = n == R; s.right[1] = n == C;
        }
        if (op == HE_LOG_SOFTMAX) { s.cols = R; s.inner = 1; }
        return put(s);
    };
    const auto reduce = [&](uint64_t op, uint64_t a, uint64_t count, uint64_t inner = 1) {
        HemeSpec s{}; s.op = op; s.a = a; s.count = count; s.cols = ops[a].count / count; s.inner = inner;
        return put(s);
    };
    const auto gather = [&](uint64_t a, uint64_t rows, uint64_t cols, uint64_t step, uint64_t stride) {
        HemeSpec s{}; s.op = HE_GATHER; s.a = a; s.count = rows * cols; s.rank = 2;
        s.dims[0] = rows; s.dims[1] = cols; s.left[0] = step; s.left[1] = stride;
        return put(s);
    };
    const auto matmul = [&](uint64_t a, uint64_t b, uint64_t rows, uint64_t inner, uint64_t cols) {
        HemeSpec s{}; s.op = HE_MATMUL; s.a = a; s.b = b; s.rows = rows; s.inner = inner; s.cols = cols; s.count = rows * cols;
        return put(s);
    };
    // Runs the graph and, one by one, its ops. `sources` replace leaves of their size in a training step.
    const auto check = [&](uint64_t loss, const std::vector<uint64_t> &sources, int steps = 1, float tol = 1e-4f) {
        const uint64_t n = ops.size();
        std::vector<void *> bufs(n);
        void *ctx = nullptr;
        assert(api->open(0, n + sources.size(), &ctx) == HE_OK);
        const auto want = [&](uint64_t i) {
            uint64_t bytes = 0;
            const uint32_t dt = static_cast<uint32_t>(ops[i].dtype);
            assert(heme::dtype_byte_size(dt, ops[i].count, bytes));
            std::vector<uint8_t> raw(bytes);
            assert(api->buf_read(bufs[i], raw.data(), bytes) == HE_OK);
            std::vector<float> v(ops[i].count);
            for (uint64_t k = 0; k < v.size(); ++k) v[k] = heme::load_scalar_as_f32(raw.data(), dt, k);
            return v;
        };
        for (uint64_t i = 0; i < n; ++i) {
            assert(api->buf_alloc(0, ops[i].count, static_cast<uint32_t>(ops[i].dtype), &bufs[i]) == HE_OK);
            assert(api->append(ctx, &ops[i], data[i].empty() ? nullptr : data[i].data(), data[i].size()) == HE_OK);
            if (ops[i].op == HE_LEAF) {
                assert(api->buf_write(bufs[i], reinterpret_cast<const uint8_t *>(data[i].data()), data[i].size() * sizeof(float)) == HE_OK);
                continue;
            }
            HemeSpec s = ops[i];
            void *const in[2] = {bufs[s.a], bufs[s.b]};
            s.a = 0; s.b = 1;
            assert(api->exec_eager_op(0, &s, in, heme::is_binary_op(s.op) || s.op == HE_MATMUL ? 2 : 1, bufs[i], 0) == HE_OK);
        }
        std::vector<float> got;
        if (sources.empty()) {
            const std::vector<float> w = want(n - 1);
            got.resize(w.size());
            assert(api->forward(ctx, n) == HE_OK && api->read(ctx, n - 1, got.data(), got.size()) == HE_OK);
            for (uint64_t k = 0; k < w.size(); ++k) {
                if (std::isnan(w[k])) assert(std::isnan(got[k]));
                else close(got[k], w[k], tol);
            }
        } else {
            for (uint64_t u = 0; u < sources.size(); ++u) { // the targets are new leaves
                HemeSpec s{}; s.op = HE_LEAF; s.count = ops[sources[u]].count; s.dtype = ops[sources[u]].dtype;
                const std::vector<uint8_t> zeros(s.count * sizeof(float));
                uint64_t bytes = 0;
                assert(heme::dtype_byte_size(static_cast<uint32_t>(s.dtype), s.count, bytes));
                assert(api->append_typed(ctx, &s, zeros.data(), bytes) == HE_OK);
                assert(api->update(ctx, n + u, sources[u]) == HE_OK);
            }
            std::vector<std::vector<float>> wants;
            bool finite = true;
            for (const uint64_t source : sources) {
                wants.push_back(want(source));
                for (const float w : wants.back()) finite = finite && std::isfinite(w);
            }
            for (int step = 0; step < steps; ++step) { // all steps are the same
                float out = 0.0f;
                assert(api->train(ctx, loss, &out) == (finite ? HE_OK : HE_NONFINITE));
                if (!finite) break;
                for (uint64_t u = 0; u < sources.size(); ++u) {
                    got.resize(wants[u].size());
                    assert(api->read(ctx, n + u, got.data(), got.size()) == HE_OK);
                    for (uint64_t k = 0; k < got.size(); ++k) close(got[k], wants[u][k], tol);
                }
            }
        }
        api->close(ctx);
        for (void *b : bufs) api->buf_free(b);
        ops.clear();
        data.clear();
    };
    // LayerNorm of x and its gradient; `centre` HE_RELU does not centre x, and slot `odd` of the nine is I32.
    const auto layer_norm = [&](uint64_t centre, uint64_t odd, bool train) {
        const uint64_t x = leaf(R * C, 2.0f, 1.8f), eps = leaf(1, 0.0f, 1e-5f), gamma = leaf(C, 0.5f, 1.0f), beta = leaf(C, 1.0f);
        const uint64_t dy = leaf(R * C, 1.0f), inv = leaf(1, 0.0f, 1.0f / C), first = ops.size();
        const uint64_t mean = reduce(HE_MEAN, x, R), c = centre == HE_SUB ? add(HE_SUB, x, mean) : add(centre, x);
        const uint64_t dev = add(HE_SQRT, add(HE_ADD, reduce(HE_MEAN, add(HE_SQUARE, c), R), eps));
        const uint64_t norm = add(HE_DIV, c, dev), y = add(HE_ADD, add(HE_MUL, norm, gamma), beta);
        if (odd < 8) for (uint64_t i = first; i < ops.size(); ++i) if (i - first == odd) ops[i].dtype = HE_DTYPE_I32;
        if (!train) return check(0, {});
        const uint64_t loss = reduce(HE_SUM, y, 1), db = reduce(HE_SUM, dy, C, C), dn = add(HE_MUL, dy, gamma);
        const uint64_t dg = reduce(HE_SUM, add(HE_MUL, dy, norm), C, C), k0 = add(HE_DIV, dn, dev);
        const uint64_t k4 = reduce(HE_SUM, add(HE_NEG, add(HE_MUL, dn, add(HE_DIV, norm, dev))), R);
        const uint64_t k8 = gather(add(HE_MUL, add(HE_DIV, k4, add(HE_ADD, dev, dev)), inv), R, C, 1, 0);
        const uint64_t k11 = add(HE_ADD, k0, add(HE_MUL, k8, add(HE_ADD, c, c)));
        const uint64_t k15 = gather(add(HE_MUL, reduce(HE_SUM, add(HE_NEG, k11), R), inv), R, C, 1, 0);
        check(loss, {add(HE_ADD, k11, k15), dg, db});
    };
    const auto rms_norm = [&](uint64_t odd, bool train) {
        const uint64_t x = leaf(R * C, 2.0f), eps = leaf(1, 0.0f, 1e-5f), scale = leaf(C, 0.5f, 1.0f), dy = leaf(R * C, 1.0f);
        const uint64_t half = leaf(1, 0.0f, -0.5f), inv = leaf(1, 0.0f, 1.0f / C), first = ops.size();
        const uint64_t rms = add(HE_RSQRT, add(HE_ADD, reduce(HE_MEAN, add(HE_SQUARE, x), R), eps));
        const uint64_t norm = add(HE_MUL, x, rms), y = add(HE_MUL, norm, scale);
        if (odd < 5) ops[first + odd].dtype = HE_DTYPE_I32;
        if (!train) return check(0, {});
        const uint64_t loss = reduce(HE_SUM, y, 1), dn = add(HE_MUL, dy, scale), dg = reduce(HE_SUM, add(HE_MUL, dy, norm), C, C);
        const uint64_t k0 = add(HE_MUL, dn, rms), k2 = reduce(HE_SUM, add(HE_MUL, dn, x), R);
        const uint64_t k5 = add(HE_MUL, add(HE_MUL, add(HE_SQUARE, rms), rms), half);
        const uint64_t k8 = gather(add(HE_MUL, add(HE_MUL, k2, k5), inv), R, C, 1, 0);
        check(loss, {add(HE_ADD, k0, add(HE_MUL, k8, add(HE_ADD, x, x))), dg});
    };
    const auto attention = [&](uint64_t odd, bool masked = false) {
        const uint64_t q = leaf(R * C, 1.0f), k = leaf(R * C, 1.0f), v = leaf(R * C, 1.0f), scale = leaf(1, 0.0f, 0.25f);
        const uint64_t kt = gather(k, C, R, 1, C);
        uint64_t scaled = add(HE_MUL, matmul(q, kt, R, C, R), scale);
        if (masked) { // row 3 has only scores of -inf, and row 5 masks a score of +inf
            const uint64_t mask = leaf(R * R, 0.0f);
            std::fill_n(data[mask].begin() + 3 * R, R, -INFINITY);
            data[mask][5 * R + 7] = -INFINITY;
            data[k][7 * C] = INFINITY;
            scaled = add(HE_ADD, scaled, mask);
        }
        const uint64_t ls = add(HE_LOG_SOFTMAX, scaled);
        if (odd) ops[odd == 1 ? scaled : ls].dtype = HE_DTYPE_I32;
        matmul(add(HE_EXP, ls), v, R, R, C);
        check(0, {});
    };
    // The mask hides the second half of the keys from every query. A key there with a score of NaN or +inf still
    // gives NaN, and so does a value that is not finite: 0 * inf is NaN.
    const auto attention_hidden = [&](uint64_t dtype, float query, float key, float value, uint64_t T) {
        uint64_t x[3] = {leaf(R * C, 1.0f), leaf(T * C, 1.0f), leaf(T * C, 1.0f)};
        const uint64_t scale = leaf(1, 0.0f, 0.25f), mask = leaf(R * T, 0.0f);
        for (uint64_t r = 0; r < R; ++r) std::fill_n(data[mask].begin() + r * T + T / 2, T / 2, -INFINITY);
        for (uint64_t r = 0; r < T; ++r) {
            data[x[1]][r * C + 3] = 0.0f;
            data[x[2]][r * C + 1] = static_cast<float>(r / 32); // no block of keys may be lost
        }
        if (query != 0.0f) data[x[0]][9 * C + 3] = query;
        if (key != 0.0f) data[x[1]][(T - 5) * C + 3] = key;
        if (value != 0.0f) data[x[2]][(T - 5) * C + 3] = value;
        const uint64_t first = ops.size();
        if (dtype != HE_DTYPE_F32) for (uint64_t &slot : x) slot = add(HE_CAST, slot);
        const uint64_t scores = add(HE_MUL, matmul(x[0], gather(x[1], C, T, 1, C), R, C, T), scale);
        const uint64_t ls = add(HE_LOG_SOFTMAX, add(HE_ADD, scores, mask));
        ops[ls].cols = T;
        matmul(add(HE_EXP, ls), x[2], R, T, C);
        for (uint64_t i = first; i < ops.size(); ++i) ops[i].dtype = dtype;
        check(0, {}, 1, dtype == HE_DTYPE_F32 ? 1e-4f : 0.1f);
    };
    // Attention and its gradient. Keys r and r + R / 2 are equal: with size 8192 only those two count, and dQ is 0.
    // `hidden` is the first number of a key that the mask hides from every query. If it is infinite, dQ is NaN.
    HemeDeviceInfo info{};
    assert(api->device_info(0, &info) == HE_OK);
    const int repeats = info.kind == HE_KIND_REFERENCE || info.kind == HE_KIND_CPU ? 1 : 12; // a race shows only now and then
    const auto attention_step = [&](float size, bool causal = false, float hidden = 0.0f, uint64_t dtype = HE_DTYPE_F32, uint64_t T = 0) {
        T = std::max(T, R); // more keys than queries repeat the first ones
        uint64_t q = leaf(R * C, 0.0f), k = leaf(T * C, 0.0f), v = leaf(T * C, 0.0f), dy = leaf(R * C, 0.0f);
        const uint64_t scale = leaf(1, 0.0f, 0.17677669f);
        uint32_t x = 1;
        for (uint64_t i = 0; i < R * C; ++i) {
            if (i == R * C / 2) x = 1;
            x = x * 1664525u + 1013904223u;
            data[q][i] = data[k][(i + C) % (R * C)] = (x >> 20 & 1) != 0 ? size : -size;
            data[v][i] = static_cast<float>(i * 7 % 13) - 6.0f;
            data[dy][i] = (static_cast<float>(i * 5 % 11) - 5.0f) / 64.0f;
        }
        for (uint64_t i = R * C; i < T * C; ++i) { data[k][i] = data[k][i - R * C]; data[v][i] = data[v][i - R * C]; }
        const uint64_t mask = causal ? leaf(R * T, 0.0f) : 0;
        if (causal) for (uint64_t i = 0; i < R; ++i) std::fill_n(data[mask].begin() + i * T + i + 1, T - i - 1, -INFINITY);
        if (hidden != 0.0f) for (uint64_t i = 0; i < R; ++i) {
            data[q][i * C] = -size;
            data[mask][i * T + T - 1] = -INFINITY;
            data[k][(T - 1) * C] = hidden;
        }
        const uint64_t first = ops.size();
        if (dtype != HE_DTYPE_F32) for (uint64_t *slot : {&q, &k, &v, &dy}) *slot = add(HE_CAST, *slot);
        uint64_t scores = add(HE_MUL, matmul(q, gather(k, C, T, 1, C), R, C, T), scale);
        if (causal) scores = add(HE_ADD, scores, mask);
        const uint64_t ls = add(HE_LOG_SOFTMAX, scores), p = add(HE_EXP, ls);
        ops[ls].cols = T;
        const uint64_t loss = reduce(HE_SUM, matmul(p, v, R, T, C), 1);
        const uint64_t dp = matmul(dy, gather(v, C, T, 1, C), R, C, T), dv = matmul(gather(p, T, R, 1, T), dy, T, R, C);
        const uint64_t d = add(HE_MUL, dp, p), total = reduce(HE_SUM, d, R), part = add(HE_MUL, p, p);
        HemeSpec &s = ops[part]; // one total per row
        s.b = total; s.rank = 2; s.dims[0] = R; s.dims[1] = s.left[0] = T; s.left[1] = s.right[0] = 1;
        const uint64_t ds = add(HE_MUL, add(HE_SUB, d, part), scale), dq = matmul(ds, k, R, T, C);
        const uint64_t dk = gather(matmul(gather(q, C, R, 1, C), ds, C, R, T), T, C, 1, T);
        for (uint64_t i = first; i < ops.size(); ++i) if (i != loss) ops[i].dtype = dtype;
        check(loss, {dv, dq, dk}, causal ? repeats : 1, dtype == HE_DTYPE_F32 ? 1e-4f : 0.02f);
    };
    for (uint64_t odd = 0; odd <= 8; ++odd) layer_norm(HE_SUB, odd, false); // 8: all F32
    for (uint64_t odd = 0; odd <= 5; ++odd) rms_norm(odd, false);           // 5: all F32
    for (const uint64_t rows : {80, 40}) { // CUDA fuses attention from 64 keys on
        R = rows;
        for (uint64_t odd = 0; odd <= 2; ++odd) attention(odd);
        attention(0, true);
    }
    const uint64_t a = leaf(4 * C, 1.0f), w = leaf(C * C, 1.0f), bias = add(HE_CAST, leaf(C, 2.0f)); // an F8 matmul rounds
    const uint64_t product = matmul(a, w, 4, C, C), biased = add(HE_ADD, product, bias);
    for (const uint64_t slot : {bias, product, biased}) ops[slot].dtype = HE_DTYPE_F8_E4M3;
    check(0, {});
    for (const uint64_t columns : {32, 15, 512}) {
        C = columns;
        layer_norm(HE_SUB, 8, true);
        layer_norm(HE_RELU, 8, true);
        rms_norm(5, true);
    }
    for (const uint64_t columns : {32, 128, 256}) {
        C = columns;
        for (const uint64_t rows : {80, 40}) {
            R = rows;
            for (const float size : {0.5f, 8192.0f}) attention_step(size);
        }
    }
    for (const uint64_t columns : {32, 64, 128, 256}) {
        C = columns;
        R = 16;
        constexpr uint64_t many = heme::kAttnSkipMinKeysMetal + 64; // enough keys for every backend to skip some
        for (const float bad : {NAN, INFINITY}) {
            for (const uint64_t keys : {uint64_t{96}, many}) {
                attention_hidden(HE_DTYPE_F32, 0.0f, bad, 0.0f, keys);
                attention_hidden(HE_DTYPE_F32, 0.0f, 0.0f, bad, keys);
            }
            attention_hidden(HE_DTYPE_F16, 0.0f, bad, 0.0f, many);
            attention_hidden(HE_DTYPE_BF16, 0.0f, 0.0f, bad, many);
        }
        attention_hidden(HE_DTYPE_F32, 1e20f, 1e20f, 0.0f, many);  // a product too large for F32
        attention_hidden(HE_DTYPE_F32, 3e37f, 100.0f, 0.0f, many); // also, but only the query is large
        for (const uint64_t dtype : {HE_DTYPE_F32, HE_DTYPE_F16}) attention_hidden(dtype, 0.0f, 0.0f, 0.0f, many); // keys are skipped
        attention_hidden(HE_DTYPE_F32, 0.0f, 0.0f, NAN, 1024);     // the check takes longer than the start of the attention
        R = heme::kAttnSkipMinKeys + 32;
        attention_step(0.5f, true, INFINITY);
        R = 64;
        for (const uint64_t keys : {heme::kAttnSkipMinKeys + 32, heme::kAttnSkipMinKeysTensor + 32}) {
            for (const float hidden : {0.0f, INFINITY}) attention_step(0.5f, true, hidden, HE_DTYPE_F16, keys);
        }
    }
    R = 512; // enough masked blocks of keys for threads that skip them to get out of step
    attention_step(0.5f, true);
}

// With the buffer pool on, a slot's memory is reused after its last reader, also if the backend moves that read.
void test_pooled_late_reads(const HemeApi *api) {
    constexpr uint64_t N = 32, NN = N * N;
    std::vector<float> x(NN), got[2][4];
    for (uint64_t i = 0; i < NN; ++i) x[i] = static_cast<float>(i * 7 % 13) / 8 - 0.5f;
    const float scale = 0.125f;
    std::vector<HemeSpec> specs(2);
    specs[0].op = specs[1].op = HE_LEAF; specs[0].count = NN; specs[1].count = 1;
    auto add = [&](uint64_t op, uint64_t a, uint64_t b = 0) -> uint64_t {
        HemeSpec s{}; s.op = op; s.a = a; s.b = b; s.count = NN;
        if (op == HE_GATHER) { s.rank = 2; s.dims[0] = s.dims[1] = s.left[1] = N; s.left[0] = 1; }
        if (op == HE_MATMUL) s.rows = s.inner = s.cols = N;
        if (op == HE_LOG_SOFTMAX) { s.cols = N; s.inner = 1; }
        if (b == 1) { s.rank = 1; s.dims[0] = NN; s.left[0] = 1; }
        specs.push_back(s);
        return specs.size() - 1;
    };
    const uint64_t once = add(HE_GATHER, add(HE_NEG, 0)), other = add(HE_ABS, 0);
    const uint64_t twice = add(HE_ADD, add(HE_GATHER, once), other);
    const uint64_t left = add(HE_GATHER, add(HE_SQUARE, 0)), right = add(HE_TANH, 0);
    const uint64_t product = add(HE_MATMUL, left, right);
    const uint64_t v = add(HE_ABS, 0), kt = add(HE_GATHER, add(HE_NEG, 0)), q = add(HE_TANH, 0);
    const uint64_t logits = add(HE_MUL, add(HE_MATMUL, q, kt), 1);
    const uint64_t attention = add(HE_MATMUL, add(HE_EXP, add(HE_LOG_SOFTMAX, logits)), v);
    const uint64_t batched = add(HE_MATMUL, add(HE_ABS, 0), add(HE_NEG, 0)); // 4 products
    specs[batched].rows = specs[batched].cols = specs[batched].inner = 16;
    specs[batched].rank = 1; specs[batched].dims[0] = 4; specs[batched].left[0] = specs[batched].right[0] = 1;
    for (const uint32_t pool : {0u, 1u}) {
        const HemeSessionOptions opts{HE_MATH_PEDANTIC_F32, pool, HE_DTYPE_F32};
        void *ctx = nullptr;
        assert(api->open(0, specs.size(), &ctx) == HE_OK && api->set_options(ctx, &opts) == HE_OK);
        assert(api->append(ctx, &specs[0], x.data(), NN) == HE_OK && api->append(ctx, &specs[1], &scale, 1) == HE_OK);
        for (size_t i = 2; i < specs.size(); ++i) assert(api->append(ctx, &specs[i], nullptr, 0) == HE_OK);
        assert(api->forward(ctx, specs.size()) == HE_OK);
        std::vector<float> *out = got[pool];
        for (const uint64_t slot : {twice, product, attention, batched}) {
            out->resize(NN);
            assert(api->read(ctx, slot, out++->data(), NN) == HE_OK);
        }
        api->close(ctx);
    }
    for (int i = 0; i < 4; ++i) {
        for (uint64_t j = 0; j < NN; ++j) close(got[1][i][j], got[0][i][j], 1e-4f);
    }
}

// BF16 rows that do and do not fill multiples of 16 bytes, which a backend may multiply in different ways, and F8 with
// numbers that do not fit in F16.
void test_bf16_and_f8_matmul(const HemeApi *api) {
    const uint32_t types[][2] = {{HE_DTYPE_BF16, HE_DTYPE_BF16}, {HE_DTYPE_F8_E4M3, HE_DTYPE_BF16},
                                 {HE_DTYPE_F32, HE_DTYPE_F8_E5M2}};
    for (const uint64_t n : {7, 8, 64}) {
        for (const uint32_t mode : {HE_MATH_PEDANTIC_F32, HE_MATH_BF16}) {
            const HemeSessionOptions opts{mode, 0, HE_DTYPE_F32};
            std::vector<float> x(n * n), got(n * n);
            for (uint64_t i = 0; i < n * n; ++i) x[i] = static_cast<float>(i % 7) - 3.0f;
            const float scale = 65536.0f;
            void *ctx = nullptr;
            assert(api->open(0, 12, &ctx) == HE_OK && api->set_options(ctx, &opts) == HE_OK);
            uint64_t slot = 0;
            auto add = [&](uint64_t op, uint64_t a, uint64_t b, uint32_t dtype, const float *data = nullptr) {
                HemeSpec s{}; s.op = op; s.a = a; s.b = b; s.dtype = dtype; s.count = data == &scale ? 1 : n * n;
                if (op == HE_MATMUL) s.rows = s.cols = s.inner = n;
                if (op == HE_MUL) { s.rank = 1; s.dims[0] = n * n; s.left[0] = 1; }
                assert(api->append_typed(ctx, &s, reinterpret_cast<const uint8_t *>(data), data ? s.count * 4 : 0) == HE_OK);
                return slot++;
            };
            const uint64_t small = add(HE_LEAF, 0, 0, HE_DTYPE_F32, x.data());
            const uint64_t large = add(HE_MUL, small, add(HE_LEAF, 0, 0, HE_DTYPE_F32, &scale), HE_DTYPE_F32);
            uint64_t products[3];
            for (int i = 0; i < 3; ++i) {
                const uint64_t a = add(HE_CAST, types[i][0] == HE_DTYPE_F32 ? large : small, 0, types[i][0]);
                const uint64_t b = add(HE_CAST, i == 1 ? large : small, 0, types[i][1]);
                products[i] = add(HE_MATMUL, a, b, i == 0 ? HE_DTYPE_BF16 : HE_DTYPE_F32);
            }
            assert(api->forward(ctx, slot) == HE_OK);
            for (int p = 0; p < 3; ++p) {
                assert(api->read(ctx, products[p], got.data(), n * n) == HE_OK);
                for (uint64_t i = 0; i < n * n; ++i) {
                    float want = 0.0f;
                    for (uint64_t k = 0; k < n; ++k) want += x[i / n * n + k] * x[k * n + i % n];
                    assert(got[i] == (p == 0 ? heme::bf16_to_f32(heme::f32_to_bf16_rne(want)) : want * scale));
                }
            }
            api->close(ctx);
        }
    }
}

// A product that only a transpose reads, which a backend may compute as B^T @ A^T. B is larger than A.
void test_transposed_matmul(const HemeApi *api) {
    constexpr uint64_t N = 32, W = 128;
    const HemeSessionOptions opts{HE_MATH_FP16, 0, HE_DTYPE_F32};
    std::vector<float> x(N * W), got(N * W);
    for (uint64_t i = 0; i < N * W; ++i) x[i] = static_cast<float>(i % 7) - 3.0f;
    for (const uint32_t dtype : {HE_DTYPE_F32, HE_DTYPE_BF16}) {
        HemeSpec a{}; a.op = HE_LEAF; a.count = N * N;
        HemeSpec b = a; b.count = N * W;
        HemeSpec ca{}; ca.op = HE_CAST; ca.count = N * N; ca.dtype = dtype;
        HemeSpec cb = ca; cb.a = 1; cb.count = N * W;
        HemeSpec m{}; m.op = HE_MATMUL; m.a = 2; m.b = 3; m.rows = m.inner = N; m.cols = W; m.count = N * W;
        HemeSpec t{}; t.op = HE_GATHER; t.a = 4; t.count = N * W; t.rank = 2;
        t.dims[0] = t.left[1] = W; t.dims[1] = N; t.left[0] = 1;
        void *ctx = nullptr;
        assert(api->open(0, 6, &ctx) == HE_OK && api->set_options(ctx, &opts) == HE_OK);
        assert(api->append(ctx, &a, x.data(), N * N) == HE_OK && api->append(ctx, &b, x.data(), N * W) == HE_OK);
        for (const HemeSpec &s : {ca, cb, m, t}) assert(api->append_typed(ctx, &s, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 6) == HE_OK && api->read(ctx, 5, got.data(), N * W) == HE_OK);
        for (uint64_t i = 0; i < N * W; ++i) {
            float want = 0.0f;
            for (uint64_t k = 0; k < N; ++k) want += x[i % N * N + k] * x[k * W + i / N];
            assert(got[i] == want);
        }
        api->close(ctx);
    }
}

// An eager op may write to one of its inputs: the result is that of a separate output buffer.
void test_eager_in_place(const HemeApi *api) {
    const auto check = [&](uint64_t N, uint32_t dtype) {
        const uint64_t NN = N * N;
        HemeSpec product{}; product.op = HE_MATMUL; product.b = 1; product.rows = product.cols = product.inner = N;
        HemeSpec transpose{}; transpose.op = HE_GATHER; transpose.rank = 2;
        transpose.dims[0] = transpose.dims[1] = transpose.left[1] = N; transpose.left[0] = 1;
        HemeSpec heads{}; heads.op = HE_GATHER; heads.rank = 4; // [N/16, 16, N/8, 8] to [N/16, N/8, 16, 8]
        heads.dims[0] = N / 16; heads.dims[1] = N / 8; heads.dims[2] = 16; heads.dims[3] = 8;
        heads.left[0] = 16 * N; heads.left[1] = 8; heads.left[2] = N; heads.left[3] = 1;
        uint64_t bytes = 0;
        assert(heme::dtype_byte_size(dtype, NN, bytes));
        std::vector<uint8_t> x(bytes), y(bytes), want(bytes), got(bytes);
        for (uint64_t i = 0; i < NN; ++i) {
            heme::store_f64_as_scalar(x.data(), dtype, i, static_cast<double>(i % 13)); // not a symmetric matrix
            heme::store_f64_as_scalar(y.data(), dtype, i, static_cast<double>(i % 5));
        }
        void *in[2] = {}, *out = nullptr;
        for (void **b : {&in[0], &in[1], &out}) assert(api->buf_alloc(0, NN, dtype, b) == HE_OK);
        void *target[4] = {in[0], in[1]}; // the other two are second handles to the same memory, if the backend has them
        for (int t = 0; t < 4; ++t) {
            if (t >= 2) {
                uint8_t handle[HEME_IPC_HANDLE_SIZE]{};
                size_t len = sizeof(handle);
                if (api->ipc_export_handle(in[t - 2], handle, &len) != HE_OK ||
                    api->ipc_import_handle(0, handle, len, NN, dtype, &target[t]) != HE_OK) break;
            }
            for (HemeSpec s : {product, transpose, heads}) {
                if (N > 64 && s.op == HE_MATMUL) continue; // slow on the reference
                s.count = NN;
                assert(api->buf_write(in[0], x.data(), bytes) == HE_OK && api->buf_write(in[1], y.data(), bytes) == HE_OK);
                assert(api->exec_eager_op(0, &s, in, 2, out, 0) == HE_OK);
                assert(api->buf_read(out, want.data(), bytes) == HE_OK);
                assert(api->exec_eager_op(0, &s, in, 2, target[t], 0) == HE_OK);
                assert(api->buf_read(target[t], got.data(), bytes) == HE_OK && got == want);
            }
        }
        for (void *b : {target[3], target[2], in[0], in[1], out}) api->buf_free(b);
    };
    for (const uint32_t dtype : {HE_DTYPE_F32, HE_DTYPE_F16, HE_DTYPE_BF16, HE_DTYPE_I32, HE_DTYPE_I64, HE_DTYPE_U8}) check(64, dtype);
    check(1024, HE_DTYPE_F32); // a GPU may read all of a small input before it writes
}

// An operation that directly follows the upload of its input, a copy and the allocation of its output. Then the same for
// an upload by a session that shares the buffer.
void test_eager_after_writes(const HemeApi *api) {
    constexpr uint64_t N = uint64_t(1) << 21, bytes = N * sizeof(float);
    std::vector<float> x(N), got(N);
    HemeSpec s{}; s.op = HE_NEG; s.count = N;
    for (int round = 1; round <= 3; ++round) {
        for (uint64_t i = 0; i < N; ++i) x[i] = static_cast<float>(i % 1000 + round);
        void *in = nullptr, *copy = nullptr, *out = nullptr;
        assert(api->buf_alloc(0, N, HE_DTYPE_F32, &in) == HE_OK);
        assert(api->buf_write(in, reinterpret_cast<const uint8_t *>(x.data()), bytes) == HE_OK);
        assert(api->buf_alloc(0, N, HE_DTYPE_F32, &copy) == HE_OK && api->buf_copy_d2d(copy, 0, in, 0, bytes) == HE_OK);
        assert(api->buf_alloc(0, N, HE_DTYPE_F32, &out) == HE_OK && api->exec_eager_op(0, &s, &copy, 1, out, 0) == HE_OK);
        assert(api->buf_read(out, reinterpret_cast<uint8_t *>(got.data()), bytes) == HE_OK);
        for (uint64_t i = 0; i < N; ++i) assert(got[i] == -x[i]);
        HemeSpec leaf{}; leaf.op = HE_LEAF; leaf.count = N;
        void *ctx = nullptr;
        assert(api->open(0, 1, &ctx) == HE_OK && api->append(ctx, &leaf, x.data(), N) == HE_OK);
        assert(api->slot_alias_buf(ctx, 0, in) == HE_OK);
        for (float &v : x) v += 0.5f;
        assert(api->write(ctx, 0, x.data(), N) == HE_OK && api->exec_eager_op(0, &s, &in, 1, out, 0) == HE_OK);
        assert(api->buf_read(out, reinterpret_cast<uint8_t *>(got.data()), bytes) == HE_OK);
        for (uint64_t i = 0; i < N; ++i) assert(got[i] == -x[i]);
        api->close(ctx);
        for (void *b : {in, copy, out}) api->buf_free(b);
    }
}

void test_exact_moves_casts_and_round(const HemeApi *api, bool exact_f64) {
    check_moves<int32_t>(api, HE_DTYPE_I32, 1 << 29, 1, true);
    check_moves<int64_t>(api, HE_DTYPE_I64, -(int64_t(1) << 61), 1, true);
    check_moves<uint64_t>(api, HE_DTYPE_U64, uint64_t(1) << 62, 1, true);
    check_moves<double>(api, HE_DTYPE_F64, 1.0, 0x1p-50, exact_f64);
    for (const uint64_t n : {3000u, 20000u}) {
        check_long_rows<int32_t>(api, HE_DTYPE_I32, 0, n);
        check_long_rows<int64_t>(api, HE_DTYPE_I64, int64_t(1) << 40, n);
        if (exact_f64 || n == 3000) check_long_rows<double>(api, HE_DTYPE_F64, 0.0, n); // the sum fits in F32
    }
    test_special_values(api);
    test_negative_to_unsigned(api);
    test_f32_sum_into_integer(api);
    test_many_mixed_index_adds(api);
    test_index_adds_with_f64_indices(api);

    const double big[4] = {16777217.0, -2147483647.0, 3.9999999999, -5.0};
    const int32_t whole[4] = {16777217, -2147483647, 3, -5};
    const float halves[4] = {0.5f, 2.5f, -0.5f, -2.5f}, away[4] = {1.0f, 3.0f, -1.0f, -3.0f};
    HemeSpec sd{}; sd.op = HE_LEAF; sd.count = 4; sd.dtype = HE_DTYPE_F64;
    HemeSpec sf{}; sf.op = HE_LEAF; sf.count = 4;
    HemeSpec to_int{}; to_int.op = HE_CAST; to_int.a = 0; to_int.count = 4; to_int.dtype = HE_DTYPE_I32;
    HemeSpec to_f64{}; to_f64.op = HE_CAST; to_f64.a = 2; to_f64.count = 4; to_f64.dtype = HE_DTYPE_F64;
    HemeSpec sr{}; sr.op = HE_ROUND; sr.a = 1; sr.count = 4;
    void *ctx = nullptr;
    assert(api->open(0, 5, &ctx) == HE_OK);
    assert(api->append_typed(ctx, &sd, reinterpret_cast<const uint8_t *>(big), sizeof(big)) == HE_OK);
    assert(api->append(ctx, &sf, halves, 4) == HE_OK);
    for (const HemeSpec *s : {&to_int, &to_f64, &sr}) assert(api->append_typed(ctx, s, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 5) == HE_OK);
    int32_t ints[4]{};
    double doubles[4]{};
    float rounded[4]{};
    assert(api->read_bytes(ctx, 2, reinterpret_cast<uint8_t *>(ints), sizeof(ints)) == HE_OK);
    assert(api->read_bytes(ctx, 3, reinterpret_cast<uint8_t *>(doubles), sizeof(doubles)) == HE_OK);
    assert(api->read(ctx, 4, rounded, 4) == HE_OK);
    for (int i = 0; i < 4; ++i) assert(ints[i] == whole[i] && doubles[i] == whole[i] && rounded[i] == away[i]);
    api->close(ctx);
}

void test_exact_f64_and_integer_dtypes(const HemeApi *api, bool exact_f64) {
    // 1. Exact I64 arithmetic beyond 2^53 (would lose low bits if truncated through f32/f64).
    {
        void *ctx = nullptr;
        assert(api->open(0, 6, &ctx) == HE_OK);
        const int64_t a[4] = {(1LL << 58) + 3, (1LL << 58) + 11, -1000000000003LL, 7LL};
        const int64_t b[4] = {5LL, -4LL, 1000000000000LL, 9LL};
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = 4; sa.dtype = HE_DTYPE_I64;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = 4; sb.dtype = HE_DTYPE_I64;
        HemeSpec sadd{}; sadd.op = HE_ADD; sadd.a = 0; sadd.b = 1; sadd.count = 4; sadd.dtype = HE_DTYPE_I64;
        HemeSpec smul{}; smul.op = HE_MUL; smul.a = 0; smul.b = 1; smul.count = 4; smul.dtype = HE_DTYPE_I64;
        HemeSpec ssum{}; ssum.op = HE_SUM; ssum.a = 2; ssum.cols = 4; ssum.inner = 1; ssum.count = 1; ssum.dtype = HE_DTYPE_I64;
        HemeSpec smm{}; smm.op = HE_MATMUL; smm.a = 0; smm.b = 1; smm.rows = 2; smm.cols = 2; smm.inner = 2; smm.count = 4; smm.dtype = HE_DTYPE_I64;
        assert(api->append_typed(ctx, &sa, reinterpret_cast<const uint8_t *>(a), sizeof(a)) == HE_OK);
        assert(api->append_typed(ctx, &sb, reinterpret_cast<const uint8_t *>(b), sizeof(b)) == HE_OK);
        assert(api->append_typed(ctx, &sadd, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &smul, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &ssum, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &smm, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 6) == HE_OK);

        int64_t out_add[4]{}, out_mul[4]{}, out_sum = 0, out_mm[4]{};
        assert(api->read_bytes(ctx, 2, reinterpret_cast<uint8_t *>(out_add), sizeof(out_add)) == HE_OK);
        assert(api->read_bytes(ctx, 3, reinterpret_cast<uint8_t *>(out_mul), sizeof(out_mul)) == HE_OK);
        assert(api->read_bytes(ctx, 4, reinterpret_cast<uint8_t *>(&out_sum), sizeof(out_sum)) == HE_OK);
        assert(api->read_bytes(ctx, 5, reinterpret_cast<uint8_t *>(out_mm), sizeof(out_mm)) == HE_OK);
        int64_t expect_sum = 0;
        for (int i = 0; i < 4; ++i) {
            assert(out_add[i] == a[i] + b[i]);
            assert(out_mul[i] == a[i] * b[i]);
            expect_sum += a[i] + b[i];
        }
        assert(out_sum == expect_sum);
        assert(out_mm[0] == a[0] * b[0] + a[1] * b[2]);
        assert(out_mm[3] == a[2] * b[1] + a[3] * b[3]);
        api->close(ctx);
    }

    // 2. Exact U64 / U32 / U16 / I16 arithmetic + exact F64 precision beyond float32.
    {
        void *ctx = nullptr;
        assert(api->open(0, 6, &ctx) == HE_OK);
        const uint64_t ua[2] = {(1ULL << 62) + 17ULL, 100ULL};
        const uint64_t ub[2] = {25ULL, 200ULL};
        const double da[2] = {1.0, 1e-12};
        const double db[2] = {1e-12, 2e-12};
        HemeSpec sua{}; sua.op = HE_LEAF; sua.count = 2; sua.dtype = HE_DTYPE_U64;
        HemeSpec sub{}; sub.op = HE_LEAF; sub.count = 2; sub.dtype = HE_DTYPE_U64;
        HemeSpec suadd{}; suadd.op = HE_ADD; suadd.a = 0; suadd.b = 1; suadd.count = 2; suadd.dtype = HE_DTYPE_U64;
        HemeSpec sda{}; sda.op = HE_LEAF; sda.count = 2; sda.dtype = HE_DTYPE_F64;
        HemeSpec sdb{}; sdb.op = HE_LEAF; sdb.count = 2; sdb.dtype = HE_DTYPE_F64;
        HemeSpec sdadd{}; sdadd.op = HE_ADD; sdadd.a = 3; sdadd.b = 4; sdadd.count = 2; sdadd.dtype = HE_DTYPE_F64;
        assert(api->append_typed(ctx, &sua, reinterpret_cast<const uint8_t *>(ua), sizeof(ua)) == HE_OK);
        assert(api->append_typed(ctx, &sub, reinterpret_cast<const uint8_t *>(ub), sizeof(ub)) == HE_OK);
        assert(api->append_typed(ctx, &suadd, nullptr, 0) == HE_OK);
        assert(api->append_typed(ctx, &sda, reinterpret_cast<const uint8_t *>(da), sizeof(da)) == HE_OK);
        assert(api->append_typed(ctx, &sdb, reinterpret_cast<const uint8_t *>(db), sizeof(db)) == HE_OK);
        assert(api->append_typed(ctx, &sdadd, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 6) == HE_OK);
        uint64_t uout[2]{};
        double dout[2]{};
        assert(api->read_bytes(ctx, 2, reinterpret_cast<uint8_t *>(uout), sizeof(uout)) == HE_OK);
        assert(api->read_bytes(ctx, 5, reinterpret_cast<uint8_t *>(dout), sizeof(dout)) == HE_OK);
        assert(uout[0] == ua[0] + ub[0] && uout[1] == 300ULL);
        close_f64(dout[0], 1.0 + 1e-12, 1e-15, exact_f64);
        close_f64(dout[1], 3e-12, 1e-15, exact_f64);
        api->close(ctx);
    }

    // 3. Batched F64 matmul through transposes, and F64 mixed with F32, both beyond F16 range.
    {
        constexpr uint64_t B = 2, M = 2, N = 2, K = 3;
        double a_t[B * K * M], b_t[B * N * K], ref[B * M * N]{};
        float bf[B * K * N];
        for (size_t i = 0; i < B * K * M; ++i) a_t[i] = 1e6 + 1e-3 * static_cast<double>(i);
        for (size_t i = 0; i < B * N * K; ++i) b_t[i] = 0.125 * static_cast<double>(i) + 0.5;
        for (uint64_t b = 0; b < B; ++b) {
            for (uint64_t n = 0; n < N; ++n) {
                for (uint64_t k = 0; k < K; ++k) {
                    const double bv = b_t[(b * N + n) * K + k];
                    bf[(b * K + k) * N + n] = static_cast<float>(bv);
                    for (uint64_t m = 0; m < M; ++m)
                        ref[(b * M + m) * N + n] += a_t[(b * K + k) * M + m] * bv;
                }
            }
        }
        auto transpose = [&](uint64_t src, uint64_t rows, uint64_t cols) {
            HemeSpec s{}; s.op = HE_GATHER; s.a = src; s.count = B * rows * cols; s.rank = 3;
            s.dims[0] = B; s.dims[1] = rows; s.dims[2] = cols;
            s.left[0] = rows * cols; s.left[1] = 1; s.left[2] = rows; s.dtype = HE_DTYPE_F64;
            return s;
        };
        auto matmul = [&](uint64_t a, uint64_t b) {
            HemeSpec s{}; s.op = HE_MATMUL; s.a = a; s.b = b; s.rows = M; s.cols = N; s.inner = K;
            s.count = B * M * N; s.rank = 1; s.dims[0] = B; s.left[0] = s.right[0] = 1;
            s.dtype = HE_DTYPE_F64;
            return s;
        };
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = B * K * M; sa.dtype = HE_DTYPE_F64;
        HemeSpec sb{}; sb.op = HE_LEAF; sb.count = B * N * K; sb.dtype = HE_DTYPE_F64;
        HemeSpec sf{}; sf.op = HE_LEAF; sf.count = B * K * N; sf.dtype = HE_DTYPE_F32;
        const HemeSpec sat = transpose(0, M, K), sbt = transpose(1, K, N);
        const HemeSpec both = matmul(3, 4), mixed = matmul(3, 2);
        void *ctx = nullptr;
        assert(api->open(0, 7, &ctx) == HE_OK);
        assert(api->append_typed(ctx, &sa, reinterpret_cast<const uint8_t *>(a_t), sizeof(a_t)) == HE_OK);
        assert(api->append_typed(ctx, &sb, reinterpret_cast<const uint8_t *>(b_t), sizeof(b_t)) == HE_OK);
        assert(api->append_typed(ctx, &sf, reinterpret_cast<const uint8_t *>(bf), sizeof(bf)) == HE_OK);
        for (const HemeSpec *s : {&sat, &sbt, &both, &mixed}) {
            assert(api->append_typed(ctx, s, nullptr, 0) == HE_OK);
        }
        for (int pass = 0; pass < 2; ++pass) { // the second run replays the cached schedule
            assert(api->forward(ctx, 7) == HE_OK);
            for (uint64_t slot : {5, 6}) {
                double got[B * M * N]{};
                assert(api->read_bytes(ctx, slot, reinterpret_cast<uint8_t *>(got), sizeof(got)) == HE_OK);
                for (size_t i = 0; i < B * M * N; ++i) close_f64(got[i], ref[i], 1e-8, exact_f64);
            }
        }
        api->close(ctx);
    }

    // 4. F32 matmul plus an F64 bias, which a backend may fuse into one operation.
    {
        const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f}, b[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        const double bias[2] = {10.0, 20.0};
        HemeSpec sa{}; sa.op = HE_LEAF; sa.count = 4;
        HemeSpec sc{}; sc.op = HE_LEAF; sc.count = 2; sc.dtype = HE_DTYPE_F64;
        HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 0; sm.b = 1; sm.rows = sm.cols = sm.inner = 2; sm.count = 4;
        HemeSpec sp{}; sp.op = HE_ADD; sp.a = 3; sp.b = 2; sp.count = 4; sp.rank = 2;
        sp.dims[0] = sp.dims[1] = 2; sp.left[0] = 2; sp.left[1] = sp.right[1] = 1;
        void *ctx = nullptr;
        assert(api->open(0, 5, &ctx) == HE_OK);
        assert(api->append(ctx, &sa, a, 4) == HE_OK);
        assert(api->append(ctx, &sa, b, 4) == HE_OK);
        assert(api->append_typed(ctx, &sc, reinterpret_cast<const uint8_t *>(bias), sizeof(bias)) == HE_OK);
        assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
        assert(api->append(ctx, &sp, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 5) == HE_OK);
        float got[4]{};
        assert(api->read(ctx, 4, got, 4) == HE_OK);
        for (int i = 0; i < 4; ++i) close(got[i], a[i] + static_cast<float>(bias[i % 2]));
        api->close(ctx);
    }

    // 5. Relaxed train objective (F16 and F64) + allreduce_mean on F16.
    {
        void *c0 = nullptr, *c1 = nullptr;
        assert(api->open(0, 4, &c0) == HE_OK);
        int32_t devices = 0;
        assert(api->device_count(&devices) == HE_OK);
        assert(api->open(devices > 1 ? 1 : 0, 4, &c1) == HE_OK);
        auto setup = [&](void *c, double w_init) {
            HemeSpec sw{}; sw.op = HE_LEAF; sw.count = 1; sw.dtype = HE_DTYPE_F64;
            HemeSpec slr{}; slr.op = HE_LEAF; slr.count = 1; slr.dtype = HE_DTYPE_F64;
            HemeSpec sloss{}; sloss.op = HE_SQUARE; sloss.a = 0; sloss.count = 1; sloss.dtype = HE_DTYPE_F64;
            HemeSpec snext{}; snext.op = HE_SUB; snext.a = 0; snext.b = 1; snext.count = 1; snext.dtype = HE_DTYPE_F64;
            const double lr = 0.5;
            assert(api->append_typed(c, &sw, reinterpret_cast<const uint8_t *>(&w_init), sizeof(double)) == HE_OK);
            assert(api->append_typed(c, &slr, reinterpret_cast<const uint8_t *>(&lr), sizeof(double)) == HE_OK);
            assert(api->append_typed(c, &sloss, nullptr, 0) == HE_OK);
            assert(api->append_typed(c, &snext, nullptr, 0) == HE_OK);
            assert(api->update(c, 0, 3) == HE_OK);
        };
        setup(c0, 2.0);
        setup(c1, 4.0);
        float loss0 = 0.0f;
        assert(api->train(c0, 2, &loss0) == HE_OK);
        close(loss0, 4.0f, 1e-4f);
        void *ctxs[2] = {c0, c1};
        assert(api->allreduce_mean(ctxs, 2, 0) == HE_OK);
        double w0 = 0.0, w1 = 0.0;
        assert(api->read_bytes(c0, 0, reinterpret_cast<uint8_t *>(&w0), sizeof(double)) == HE_OK);
        assert(api->read_bytes(c1, 0, reinterpret_cast<uint8_t *>(&w1), sizeof(double)) == HE_OK);
        // c0 had w=1.5 after train, c1 had w=4.0 -> mean = 2.75.
        assert(std::fabs(w0 - 2.75) < 1e-12 && std::fabs(w1 - 2.75) < 1e-12);
        api->close(c0);
        api->close(c1);
    }
}

void test_flash_attn_varlen(const HemeApi *api) {
    // 2 packed sequences: seq 0 has Tq=Tk=2, seq 1 has Tq=Tk=3; Hq=2, Hkv=1 (GQA), Dh=4, causal.
    const uint64_t num_seqs = 2, max_sq = 3, Hq = 2, Hkv = 1, Dh = 4;
    const uint64_t total_q = 5, total_k = 5;
    std::vector<float> q(total_q * Hq * Dh);
    std::vector<float> kv(2 * total_k * Hkv * Dh);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.37f);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = std::cos(static_cast<float>(i) * 0.23f);
    const int32_t cu[6] = {0, 2, 5, 0, 2, 5};

    void *ctx = nullptr;
    assert(api->open(0, 4, &ctx) == HE_OK);
    HemeSpec sq{}; sq.op = HE_LEAF; sq.count = q.size();
    HemeSpec skv{}; skv.op = HE_LEAF; skv.count = kv.size();
    HemeSpec scu{}; scu.op = HE_LEAF; scu.count = 6; scu.dtype = HE_DTYPE_I32;
    HemeSpec sv{};
    sv.op = HE_OP_FLASH_ATTN_VARLEN;
    sv.a = 0; sv.b = 1; sv.c = 2;
    sv.rank = 8;
    sv.dims[0] = num_seqs; sv.dims[1] = max_sq; sv.dims[2] = Hq; sv.dims[3] = Hkv;
    sv.dims[4] = Dh; sv.dims[5] = total_q; sv.dims[6] = total_k; sv.dims[7] = 0;
    sv.rows = total_q; sv.cols = Hq; sv.inner = Dh; sv.count = total_q * Hq * Dh;
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    sv.flags = static_cast<uint64_t>(heme::float_to_bits(scale)) | (1ULL << 32); // causal=1
    assert(api->append(ctx, &sq, q.data(), q.size()) == HE_OK);
    assert(api->append(ctx, &skv, kv.data(), kv.size()) == HE_OK);
    assert(api->append_typed(ctx, &scu, reinterpret_cast<const uint8_t *>(cu), sizeof(cu)) == HE_OK);
    assert(api->append(ctx, &sv, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 4) == HE_OK);

    std::vector<float> out(q.size(), 0.0f);
    assert(api->read(ctx, 3, out.data(), out.size()) == HE_OK);

    // Explicit CPU verification for seq 0 token 0 (causal -> attends only to key 0).
    const size_t kv_plane = total_k * Hkv * Dh;
    for (uint64_t h = 0; h < Hq; ++h) {
        for (uint64_t d = 0; d < Dh; ++d) {
            close(out[h * Dh + d], kv[kv_plane + d], 1e-4f);
        }
    }
    // Verify seq 1 token 0 (q_idx=2) attends ONLY to key_idx=2 (isolated from seq 0!).
    for (uint64_t h = 0; h < Hq; ++h) {
        for (uint64_t d = 0; d < Dh; ++d) {
            close(out[(2 * Hq + h) * Dh + d], kv[kv_plane + 2 * Hkv * Dh + d], 1e-4f);
        }
    }
    api->close(ctx);
}

} // namespace

// Paged and varlen attention of one query to 64 equal keys, of which the first has a score of -inf.
void test_attention_with_infinite_score(const HemeApi *api) {
    constexpr uint64_t T = 64;
    for (const uint64_t dh : {8, 32}) {
        std::vector<float> q(dh, 1.0f), kv(2 * T * dh), pages(2 * T * dh), paged(dh), varlen(dh);
        kv[0] = pages[T * dh] = -INFINITY; // pages: two blocks of 32 keys, then their values, in reverse order
        for (uint64_t d = 0; d < dh; ++d) kv[(T + 32) * dh + d] = pages[32 * dh + d] = 63.0f; // of key 32, one of 63 that count
        const int32_t meta[3] = {T, 1, 0}, ends[4] = {0, 1, 0, T};
        HemeSpec lq{}; lq.op = HE_LEAF; lq.count = dh;
        HemeSpec lkv{}; lkv.op = HE_LEAF; lkv.count = kv.size();
        HemeSpec lm{}; lm.op = HE_LEAF; lm.count = 3; lm.dtype = HE_DTYPE_I32;
        HemeSpec le = lm; le.count = 4;
        HemeSpec sp{}; sp.op = HE_PAGED_ATTN; sp.b = 4; sp.c = 2; sp.rows = sp.cols = 1; sp.inner = sp.count = dh; sp.rank = 8;
        sp.dims[0] = sp.dims[1] = sp.dims[2] = 1; sp.dims[3] = dh; sp.dims[4] = sp.dims[6] = 2; sp.dims[5] = 32;
        HemeSpec sv{}; sv.op = HE_OP_FLASH_ATTN_VARLEN; sv.b = 1; sv.c = 3; sv.rows = sv.cols = 1; sv.inner = sv.count = dh; sv.rank = 8;
        sv.dims[0] = sv.dims[1] = sv.dims[2] = sv.dims[3] = sv.dims[5] = 1; sv.dims[4] = dh; sv.dims[6] = T;
        void *ctx = nullptr;
        assert(api->open(0, 7, &ctx) == HE_OK);
        assert(api->append(ctx, &lq, q.data(), dh) == HE_OK && api->append(ctx, &lkv, kv.data(), kv.size()) == HE_OK);
        assert(api->append_typed(ctx, &lm, reinterpret_cast<const uint8_t *>(meta), sizeof(meta)) == HE_OK);
        assert(api->append_typed(ctx, &le, reinterpret_cast<const uint8_t *>(ends), sizeof(ends)) == HE_OK);
        assert(api->append(ctx, &lkv, pages.data(), pages.size()) == HE_OK);
        assert(api->append(ctx, &sp, nullptr, 0) == HE_OK && api->append(ctx, &sv, nullptr, 0) == HE_OK);
        assert(api->forward(ctx, 7) == HE_OK);
        assert(api->read(ctx, 5, paged.data(), dh) == HE_OK && api->read(ctx, 6, varlen.data(), dh) == HE_OK);
        for (uint64_t d = 0; d < dh; ++d) {
            close(paged[d], 1.0f);
            close(varlen[d], 1.0f);
        }
        api->close(ctx);
    }
}

int main(int argc, char **argv) {
    const char *path = (argc > 1 && argv[1]) ? argv[1] : "./build/libheme_reference.so";
    void *lib = nullptr;
    const HemeApi *api = load_api(path, lib);
    HemeDeviceInfo info{};
    assert(api->device_info(0, &info) == HE_OK);
    if (std::strstr(path, "heme_cpu")) assert(info.kind == HE_KIND_CPU);
    if (std::strstr(path, "heme_reference")) assert(info.kind == HE_KIND_REFERENCE);
    const bool exact_f64 = info.kind != HE_KIND_METAL && info.kind != HE_KIND_WEBGPU;
    test_device_discovery_and_large_gemm(api, exact_f64);
    test_native_storage_and_cast(api);
    test_exact_f64_and_integer_dtypes(api, exact_f64);
    test_exact_moves_casts_and_round(api, exact_f64);
    test_qmatmul(api);
    test_conv3d_moe_paged_attn_custom(api);
    test_large_op(api);
    test_fused_steps(api);
    test_fused_norms_and_attention(api);
    test_parallel_sessions(api);
    test_pooled_late_reads(api);
    test_bf16_and_f8_matmul(api);
    test_transposed_matmul(api);
    if (info.kind == HE_KIND_CUDA || info.kind == HE_KIND_ROCM) { // the next operation must not return this error
        void *huge = nullptr;
        assert(api->buf_alloc(0, 1ull << 44, HE_DTYPE_F32, &huge) != HE_OK);
    }
    test_eager_in_place(api);
    test_eager_after_writes(api);
    test_stream_on_two_threads(api);
    test_training_error_on_two_threads(api);
    test_collectives_local_and_multirank(api, info.kind != HE_KIND_REFERENCE);
    test_dtype_validation_rejections(api);
    test_flash_attn_varlen(api);
    test_attention_with_infinite_score(api);
    int32_t dl_device_type = -1;
    if (info.kind == HE_KIND_CPU || info.kind == HE_KIND_REFERENCE) dl_device_type = kDLCPU;
    if (info.kind == HE_KIND_METAL) dl_device_type = kDLMetal;
    test_trailing_abi_extensions(api, dl_device_type);
    leave_objects_open(api, lib, info.kind != HE_KIND_CUDA && info.kind != HE_KIND_ROCM);
    std::puts("Passed ABI v4 backend parity, GEMM, typed storage, custom op, collectives, exact dtypes, varlen attn, and trailing extension tests.");
    return 0;
}
