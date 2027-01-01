// Shared C++17 helpers for ABI v4 native conformance and parity test suites
// (`backends/tests/abi_v4.cpp` and `backends/tests/vulkan_v4.cpp`).
#pragma once

// These suites make their API calls inside assert(), so Release builds must keep it.
#undef NDEBUG

#include "../../cuda/api.h"
#include "../common/dlpack.h"
#include "../common/math.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <thread>
#include <vector>

namespace heme_test {

inline void close(float a, float b, float tol = 1e-4f) {
    if (!(std::fabs(a - b) <= tol + tol * std::fabs(b))) {
        std::fprintf(stderr, "MISMATCH: got %.7g expected %.7g (tol=%.3g)\n", a, b, tol);
        assert(false);
    }
}

inline const HemeApi *load_api(const char *path, void *&lib_out) {
#ifdef _WIN32
    HMODULE mod = LoadLibraryA(path);
    assert(mod != nullptr);
    lib_out = static_cast<void *>(mod);
    auto entry = reinterpret_cast<HemeEntry>(GetProcAddress(mod, "heme_backend_v1"));
#else
    lib_out = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    assert(lib_out != nullptr);
    auto entry = reinterpret_cast<HemeEntry>(dlsym(lib_out, "heme_backend_v1"));
#endif
    assert(entry != nullptr);
    const HemeApi *api = entry();
    assert(api != nullptr);
    assert(api->abi == HEME_ABI);
    assert(api->spec_size == sizeof(HemeSpec));
    return api;
}

inline void close_lib(void *lib) {
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(lib));
#else
    dlclose(lib);
#endif
}

// Quantization encoders matching GGML Q4_0 / Q8_0 and QLoRA NF4 specs in cuda/api.h.
inline std::vector<uint8_t> encode_q4_0(const std::vector<float> &vals) {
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

inline std::vector<uint8_t> encode_q8_0(const std::vector<float> &vals) {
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

inline std::vector<uint8_t> encode_nf4(const std::vector<float> &vals) {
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

inline void test_collectives_local_and_multirank(const HemeApi *api,
                                                 bool test_legacy_allreduce_mean = false) {
    int32_t dev_count = 0;
    assert(api->device_count(&dev_count) == HE_OK && dev_count > 0);
    constexpr int W = 4;

    // 1. Local in-process multi-context collectives (comm == NULL): bucketed allreduce
    //    (MEAN/MAX/MIN), optional legacy allreduce_mean, broadcast, allgather, reduce_scatter, alltoall.
    {
        void *ctxs[W]{};
        for (int r = 0; r < W; ++r) {
            assert(api->open(r % dev_count, 5, &ctxs[r]) == HE_OK);
            const float s0[4] = {float(r + 1), float(r + 2), float(r + 3), float(r + 4)};
            const float s1[2] = {float(10 * (r + 1)), float(-r)};
            const float s2[8] = {
                float(r * 10 + 0), float(r * 10 + 1), float(r * 10 + 2), float(r * 10 + 3),
                float(r * 10 + 4), float(r * 10 + 5), float(r * 10 + 6), float(r * 10 + 7)
            };
            const float zeros8[8]{}, zeros2[2]{};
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

        const uint64_t bucket[2] = {0, 1};
        assert(api->collective_allreduce(nullptr, ctxs, W, bucket, 2, HE_REDUCE_OP_MEAN) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float o0[4]{}, o1[2]{};
            assert(api->read(ctxs[r], 0, o0, 4) == HE_OK);
            assert(api->read(ctxs[r], 1, o1, 2) == HE_OK);
            close(o0[0], 2.5f); close(o0[3], 5.5f);
            close(o1[0], 25.0f); close(o1[1], -1.5f);
        }
        if (test_legacy_allreduce_mean) {
            for (int r = 0; r < W; ++r) {
                const float v[4] = {float(r + 1), float(r + 2), float(r + 3), float(r + 4)};
                assert(api->write(ctxs[r], 0, v, 4) == HE_OK);
            }
            assert(api->allreduce_mean(ctxs, W, 0) == HE_OK);
            float o0[4]{};
            assert(api->read(ctxs[0], 0, o0, 4) == HE_OK);
            close(o0[0], 2.5f); close(o0[3], 5.5f);
        }

        const uint64_t s1_only[1] = {1};
        for (int r = 0; r < W; ++r) {
            const float vals[2] = {float(r * 3 - 2), float(10 - r * 4)};
            assert(api->write(ctxs[r], 1, vals, 2) == HE_OK);
        }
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

        const float root2_vals[4] = {9.0f, 8.0f, 7.0f, 6.0f};
        assert(api->write(ctxs[2], 0, root2_vals, 4) == HE_OK);
        assert(api->collective_broadcast(nullptr, ctxs, W, 0, 2) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float o0[4]{};
            assert(api->read(ctxs[r], 0, o0, 4) == HE_OK);
            close(o0[0], 9.0f); close(o0[3], 6.0f);
        }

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

        assert(api->collective_reduce_scatter(nullptr, ctxs, W, 2, 4, HE_REDUCE_OP_SUM) == HE_OK);
        for (int r = 0; r < W; ++r) {
            float rs[2]{};
            assert(api->read(ctxs[r], 4, rs, 2) == HE_OK);
            close(rs[0], float(60 + 4 * (r * 2)));
            close(rs[1], float(60 + 4 * (r * 2 + 1)));
        }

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
    //    allreduce, broadcast, allgather, reduce_scatter, alltoall, P2P ring).
    {
        uint8_t uid[HEME_COMM_ID_MAX]{};
        size_t uid_len = sizeof(uid);
        assert(api->comm_unique_id(uid, &uid_len) == HE_OK);
        assert(uid_len > 0 && uid_len <= HEME_COMM_ID_MAX);

        std::vector<std::thread> workers;
        for (int r = 0; r < W; ++r) {
            workers.emplace_back([&, r] {
                void *ctx = nullptr;
                assert(api->open(r % dev_count, 4, &ctx) == HE_OK);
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
                assert(api->append(ctx, &sp0, init_s, 2) == HE_OK);
                assert(api->append(ctx, &sp1, init_l, 8) == HE_OK);
                assert(api->append(ctx, &sp2, z8, 8) == HE_OK);
                assert(api->append(ctx, &sp3, z2, 2) == HE_OK);

                void *comm = nullptr;
                assert(api->comm_init_rank(ctx, W, r, uid, uid_len, &comm) == HE_OK);
                void *one_ctx[1] = {ctx};

                const uint64_t slot0[1] = {0};
                assert(api->collective_allreduce(comm, one_ctx, 1, slot0, 1, HE_REDUCE_OP_SUM) == HE_OK);
                float ar[2]{};
                assert(api->read(ctx, 0, ar, 2) == HE_OK);
                close(ar[0], 10.0f); close(ar[1], 20.0f);

                if (r == 1) {
                    const float bcast[2] = {42.0f, -7.5f};
                    assert(api->write(ctx, 0, bcast, 2) == HE_OK);
                }
                assert(api->collective_broadcast(comm, one_ctx, 1, 0, 1) == HE_OK);
                assert(api->read(ctx, 0, ar, 2) == HE_OK);
                close(ar[0], 42.0f); close(ar[1], -7.5f);

                const float sh[2] = {float(r + 100), float(r + 200)};
                assert(api->write(ctx, 0, sh, 2) == HE_OK);
                assert(api->collective_allgather(comm, one_ctx, 1, 0, 2) == HE_OK);
                float ag[8]{};
                assert(api->read(ctx, 2, ag, 8) == HE_OK);
                for (int k = 0; k < W; ++k) {
                    close(ag[k * 2 + 0], float(k + 100));
                    close(ag[k * 2 + 1], float(k + 200));
                }

                assert(api->collective_reduce_scatter(comm, one_ctx, 1, 1, 3, HE_REDUCE_OP_MEAN) == HE_OK);
                float rs[2]{};
                assert(api->read(ctx, 3, rs, 2) == HE_OK);
                close(rs[0], float(15 + r * 2));
                close(rs[1], float(15 + r * 2 + 1));

                assert(api->collective_alltoall(comm, one_ctx, 1, 1, 2) == HE_OK);
                assert(api->read(ctx, 2, ag, 8) == HE_OK);
                for (int src = 0; src < W; ++src) {
                    close(ag[src * 2 + 0], float(src * 10 + r * 2 + 0));
                    close(ag[src * 2 + 1], float(src * 10 + r * 2 + 1));
                }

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

inline void test_trailing_abi_extensions(const HemeApi *api, int32_t expected_dl_device_type = -1) {
    assert(api->stream_create && api->stream_destroy && api->stream_sync);
    assert(api->event_create && api->event_destroy && api->event_record && api->event_wait);
    assert(api->forward_async && api->train_async && api->write_async && api->read_async);
    assert(api->collective_wait && api->collective_poll);
    assert(api->buf_alloc && api->buf_free && api->buf_write && api->buf_read &&
           api->buf_copy_d2d && api->exec_eager_op);
    assert(api->slot_copy_d2d && api->slot_alias_buf);
    assert(api->host_alloc_pinned && api->host_free_pinned);
    assert(api->dlpack_export && api->dlpack_import);
    assert(api->ipc_export_handle && api->ipc_import_handle);

    // 1. Streams, cross-stream events, async forward/train/write/read, collective_wait/poll.
    {
        void *ctx = nullptr;
        assert(api->open(0, 4, &ctx) == HE_OK);
        void *s1 = nullptr, *s2 = nullptr, *ev = nullptr;
        assert(api->stream_create(ctx, &s1) == HE_OK && s1 != nullptr);
        assert(api->stream_create(ctx, &s2) == HE_OK && s2 != nullptr);
        assert(api->event_create(ctx, &ev) == HE_OK && ev != nullptr);

        const float w0 = 3.0f, lr = 0.25f;
        HemeSpec sw{}; sw.op = HE_LEAF; sw.count = 1;
        HemeSpec slr{}; slr.op = HE_LEAF; slr.count = 1;
        HemeSpec sloss{}; sloss.op = HE_SQUARE; sloss.a = 0; sloss.count = 1;
        HemeSpec snext{}; snext.op = HE_SUB; snext.a = 0; snext.b = 1; snext.count = 1;
        assert(api->append(ctx, &sw, &w0, 1) == HE_OK);
        assert(api->append(ctx, &slr, &lr, 1) == HE_OK);
        assert(api->append(ctx, &sloss, nullptr, 0) == HE_OK);
        assert(api->append(ctx, &snext, nullptr, 0) == HE_OK);
        assert(api->update(ctx, 0, 3) == HE_OK);

        const float w1 = 4.0f;
        assert(api->write_async(ctx, 0, reinterpret_cast<const uint8_t *>(&w1), sizeof(w1), s1) == HE_OK);
        assert(api->forward_async(ctx, 3, s1) == HE_OK);
        float sq_out = 0.0f;
        assert(api->read_async(ctx, 2, reinterpret_cast<uint8_t *>(&sq_out), sizeof(sq_out), s1) == HE_OK);
        assert(api->event_record(ctx, ev, s1) == HE_OK);
        assert(api->event_wait(ctx, s2, ev) == HE_OK);
        float loss = 0.0f;
        assert(api->train_async(ctx, 2, s2, &loss) == HE_OK);
        assert(api->stream_sync(ctx, s1) == HE_OK);
        assert(api->stream_sync(ctx, s2) == HE_OK);
        close(sq_out, 16.0f, 1e-5f);
        close(loss, 16.0f, 1e-5f);
        float w_after = 0.0f;
        assert(api->read(ctx, 0, &w_after, 1) == HE_OK);
        close(w_after, 3.75f, 1e-5f);

        int32_t done = 0;
        assert(api->collective_wait(nullptr, ctx, s1) == HE_OK);
        assert(api->collective_poll(nullptr, ctx, &done) == HE_OK && done == 1);

        assert(api->event_destroy(ctx, ev) == HE_OK);
        assert(api->stream_destroy(ctx, s2) == HE_OK);
        assert(api->stream_destroy(ctx, s1) == HE_OK);
        api->close(ctx);
    }

    // 1b. Two ordered streams of one session, where the second plan needs larger scratch buffers than the first.
    {
        constexpr uint64_t n = 1u << 16, depth = 64;
        const std::vector<double> x(n, 3.0), y(4 * n, 5.0);
        void *ctx = nullptr, *s1 = nullptr, *s2 = nullptr, *ev = nullptr;
        assert(api->open(0, depth + 3, &ctx) == HE_OK);
        HemeSpec leaf{}, neg{};
        leaf.op = HE_LEAF; leaf.count = n; leaf.dtype = HE_DTYPE_F64;
        neg.op = HE_NEG; neg.count = n; neg.dtype = HE_DTYPE_F64;
        assert(api->append_typed(ctx, &leaf, reinterpret_cast<const uint8_t *>(x.data()), n * 8) == HE_OK);
        for (neg.a = 0; neg.a < depth; ++neg.a) assert(api->append(ctx, &neg, nullptr, 0) == HE_OK);
        leaf.count = neg.count = 4 * n;
        neg.a = depth + 1;
        assert(api->append_typed(ctx, &leaf, reinterpret_cast<const uint8_t *>(y.data()), 4 * n * 8) == HE_OK);
        assert(api->append(ctx, &neg, nullptr, 0) == HE_OK);
        assert(api->stream_create(ctx, &s1) == HE_OK && api->stream_create(ctx, &s2) == HE_OK);
        assert(api->event_create(ctx, &ev) == HE_OK);
        assert(api->forward_async(ctx, depth + 1, s1) == HE_OK);
        assert(api->event_record(ctx, ev, s1) == HE_OK);
        assert(api->event_wait(ctx, s2, ev) == HE_OK);
        assert(api->forward_async(ctx, depth + 3, s2) == HE_OK);
        // Metal streams are the session's own queue, so reads and close wait for them by themselves.
        const bool metal = expected_dl_device_type == kDLMetal;
        if (!metal) assert(api->stream_sync(ctx, s1) == HE_OK && api->stream_sync(ctx, s2) == HE_OK);
        std::vector<double> a(n), b(4 * n);
        assert(api->read_bytes(ctx, depth, reinterpret_cast<uint8_t *>(a.data()), n * 8) == HE_OK);
        assert(api->read_bytes(ctx, depth + 2, reinterpret_cast<uint8_t *>(b.data()), 4 * n * 8) == HE_OK);
        for (double v : a) assert(v == 3.0);
        for (double v : b) assert(v == -5.0);
        assert(api->event_destroy(ctx, ev) == HE_OK);
        if (metal) assert(api->forward_async(ctx, depth + 3, s1) == HE_OK);
        else assert(api->stream_destroy(ctx, s2) == HE_OK && api->stream_destroy(ctx, s1) == HE_OK);
        api->close(ctx);
    }

    // 2. Persistent device buffers, buf_copy_d2d, exec_eager_op, slot_copy_d2d, slot_alias_buf.
    {
        void *ba = nullptr, *bb = nullptr, *bc = nullptr;
        assert(api->buf_alloc(0, 4, HE_DTYPE_F32, &ba) == HE_OK);
        assert(api->buf_alloc(0, 4, HE_DTYPE_F32, &bb) == HE_OK);
        assert(api->buf_alloc(0, 4, HE_DTYPE_F32, &bc) == HE_OK);
        const float va[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        assert(api->buf_write(ba, reinterpret_cast<const uint8_t *>(va), sizeof(va)) == HE_OK);
        assert(api->buf_copy_d2d(bb, 0, ba, 0, sizeof(va)) == HE_OK);

        HemeSpec add_spec{};
        add_spec.op = HE_ADD; add_spec.a = 0; add_spec.b = 1; add_spec.count = 4;
        void *ins[2] = {ba, bb};
        assert(api->exec_eager_op(0, &add_spec, ins, 2, bc, HE_MATH_PEDANTIC_F32) == HE_OK);
        float vc[4]{};
        assert(api->buf_read(bc, reinterpret_cast<uint8_t *>(vc), sizeof(vc)) == HE_OK);
        for (int i = 0; i < 4; ++i) close(vc[i], va[i] * 2.0f);

        // The output buffer sets the result dtype; the last argument is only the math mode.
        void *half = nullptr;
        assert(api->buf_alloc(0, 4, HE_DTYPE_F16, &half) == HE_OK);
        HemeSpec cast_spec{};
        cast_spec.op = HE_CAST; cast_spec.a = 0; cast_spec.count = 4;
        const uint16_t half_bits[4] = {0x3C00, 0x4000, 0x4200, 0x4400}; // 1, 2, 3, 4
        for (const uint32_t mode : {HE_MATH_PEDANTIC_F32, HE_MATH_FP16}) {
            const uint16_t zeros16[4] = {0, 0, 0, 0};
            assert(api->buf_write(half, reinterpret_cast<const uint8_t *>(zeros16), sizeof(zeros16)) == HE_OK);
            assert(api->exec_eager_op(0, &cast_spec, &ba, 1, half, mode) == HE_OK);
            uint16_t bits[4]{};
            assert(api->buf_read(half, reinterpret_cast<uint8_t *>(bits), sizeof(bits)) == HE_OK);
            for (int i = 0; i < 4; ++i) assert(bits[i] == half_bits[i]);
        }
        assert(api->exec_eager_op(0, &cast_spec, &half, 1, bb, HE_MATH_PEDANTIC_F32) == HE_OK);
        float back[4]{};
        assert(api->buf_read(bb, reinterpret_cast<uint8_t *>(back), sizeof(back)) == HE_OK);
        for (int i = 0; i < 4; ++i) close(back[i], va[i]);
        api->buf_free(half);

        // Operand slots come from the spec, and specs that do not fit the buffers are rejected.
        HemeSpec sub_spec{};
        sub_spec.op = HE_SUB; sub_spec.a = 1; sub_spec.b = 0; sub_spec.count = 4;
        void *swapped[2] = {ba, bc};
        void *diff = nullptr;
        assert(api->buf_alloc(0, 4, HE_DTYPE_F32, &diff) == HE_OK);
        assert(api->exec_eager_op(0, &sub_spec, swapped, 2, diff, HE_MATH_PEDANTIC_F32) == HE_OK);
        float vd[4]{};
        assert(api->buf_read(diff, reinterpret_cast<uint8_t *>(vd), sizeof(vd)) == HE_OK);
        for (int i = 0; i < 4; ++i) close(vd[i], va[i]);
        HemeSpec bad_spec = sub_spec;
        bad_spec.a = 2; // only two inputs
        assert(api->exec_eager_op(0, &bad_spec, swapped, 2, diff, HE_MATH_PEDANTIC_F32) == HE_INVALID);
        void *too_many[4] = {ba, bb, ba, bb};
        assert(api->exec_eager_op(0, &add_spec, too_many, 4, diff, HE_MATH_PEDANTIC_F32) == HE_INVALID);
        void *small = nullptr;
        assert(api->buf_alloc(0, 2, HE_DTYPE_F32, &small) == HE_OK);
        assert(api->exec_eager_op(0, &add_spec, ins, 2, small, HE_MATH_PEDANTIC_F32) == HE_INVALID);
        api->buf_free(small);
        api->buf_free(diff);

        void *s1 = nullptr, *s2 = nullptr;
        assert(api->open(0, 2, &s1) == HE_OK);
        assert(api->open(0, 2, &s2) == HE_OK);
        HemeSpec sl{}; sl.op = HE_LEAF; sl.count = 4;
        HemeSpec sneg{}; sneg.op = HE_NEG; sneg.a = 0; sneg.count = 4;
        const float zeros[4] = {0, 0, 0, 0};
        assert(api->append(s1, &sl, zeros, 4) == HE_OK);
        assert(api->append(s1, &sneg, nullptr, 0) == HE_OK);
        assert(api->append(s2, &sl, zeros, 4) == HE_OK);
        assert(api->append(s2, &sneg, nullptr, 0) == HE_OK);
        assert(api->slot_alias_buf(s1, 0, bc) == HE_OK);
        assert(api->slot_alias_buf(s2, 0, bc) == HE_OK);
        assert(api->forward(s1, 2) == HE_OK);
        assert(api->forward(s2, 2) == HE_OK);
        float r1[4]{}, r2[4]{};
        assert(api->read(s1, 1, r1, 4) == HE_OK);
        assert(api->read(s2, 1, r2, 4) == HE_OK);
        for (int i = 0; i < 4; ++i) {
            close(r1[i], -va[i] * 2.0f);
            close(r2[i], -va[i] * 2.0f);
        }
        assert(api->slot_copy_d2d(s2, 0, s1, 1) == HE_OK);
        float bc_after[4]{};
        assert(api->buf_read(bc, reinterpret_cast<uint8_t *>(bc_after), sizeof(bc_after)) == HE_OK);
        for (int i = 0; i < 4; ++i) close(bc_after[i], -va[i] * 2.0f);

        api->close(s1);
        api->close(s2);
        api->buf_free(ba);
        api->buf_free(bb);
        api->buf_free(bc);
    }

    // 3. Pinned host memory, DLPack v1.0 round-trip (owner lifetime), and live IPC aliasing.
    {
        void *pinned = nullptr;
        assert(api->host_alloc_pinned(0, 128, &pinned) == HE_OK && pinned != nullptr);
        std::memset(pinned, 0x5A, 128);
        assert(api->host_free_pinned(pinned) == HE_OK);

        void *buf = nullptr;
        assert(api->buf_alloc(0, 4, HE_DTYPE_I64, &buf) == HE_OK);
        const int64_t vals[4] = {(1LL << 55) + 1, -42, 999999999999LL, 0};
        assert(api->buf_write(buf, reinterpret_cast<const uint8_t *>(vals), sizeof(vals)) == HE_OK);

        uint8_t ipc_h[HEME_IPC_HANDLE_SIZE]{};
        size_t ipc_len = sizeof(ipc_h);
        assert(api->ipc_export_handle(buf, ipc_h, &ipc_len) == HE_OK && ipc_len == HEME_IPC_HANDLE_SIZE);
        void *ipc_alias = nullptr;
        assert(api->ipc_import_handle(0, ipc_h, ipc_len, 4, HE_DTYPE_I64, &ipc_alias) == HE_OK);
        const int64_t vals2[4] = {(1LL << 55) + 9, -99, 1234567890123LL, 7};
        assert(api->buf_write(ipc_alias, reinterpret_cast<const uint8_t *>(vals2), sizeof(vals2)) == HE_OK);
        int64_t vals_read[4]{};
        assert(api->buf_read(buf, reinterpret_cast<uint8_t *>(vals_read), sizeof(vals_read)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(vals_read[i] == vals2[i]);

        const int64_t shape[2] = {2, 2};
        const int64_t wrong_shape[2] = {2, 3};
        void *capsule = nullptr;
        assert(api->dlpack_export(buf, wrong_shape, 2, &capsule) == HE_INVALID && capsule == nullptr);
        assert(api->dlpack_export(buf, shape, 2, &capsule) == HE_OK && capsule != nullptr);
        auto *mt = static_cast<DLManagedTensor *>(capsule);
        assert(mt->dl_tensor.ndim == 2 && mt->dl_tensor.shape[0] == 2 && mt->dl_tensor.shape[1] == 2);
        assert(mt->dl_tensor.dtype.code == kDLInt && mt->dl_tensor.dtype.bits == 64 && mt->dl_tensor.dtype.lanes == 1);
        if (expected_dl_device_type >= 0) {
            assert(mt->dl_tensor.device.device_type == expected_dl_device_type);
        }
        api->buf_free(buf);
        api->buf_free(ipc_alias);

        void *imported = nullptr;
        uint64_t imp_count = 0;
        uint32_t imp_dtype = 0;
        assert(api->dlpack_import(0, capsule, &imported, &imp_count, &imp_dtype) == HE_OK);
        assert(imp_count == 4 && imp_dtype == HE_DTYPE_I64);
        int64_t imp_vals[4]{};
        assert(api->buf_read(imported, reinterpret_cast<uint8_t *>(imp_vals), sizeof(imp_vals)) == HE_OK);
        for (int i = 0; i < 4; ++i) assert(imp_vals[i] == vals2[i]);
        api->buf_free(imported);

        // An imported capsule is released exactly once, by the time its buffer is freed.
        float host[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        int64_t host_shape[1] = {4};
        int released = 0;
        DLManagedTensor cpu_capsule{};
        cpu_capsule.dl_tensor.data = host;
        cpu_capsule.dl_tensor.device = DLDevice{kDLCPU, 0};
        cpu_capsule.dl_tensor.ndim = 1;
        cpu_capsule.dl_tensor.dtype = DLDataType{kDLFloat, 32, 1};
        cpu_capsule.dl_tensor.shape = host_shape;
        cpu_capsule.manager_ctx = &released;
        cpu_capsule.deleter = [](DLManagedTensor *self) { ++*static_cast<int *>(self->manager_ctx); };
        // Backends without host import refuse it and leave the capsule with the caller.
        const int rc = api->dlpack_import(0, &cpu_capsule, &imported, &imp_count, &imp_dtype);
        assert(rc == HE_OK || rc == HE_UNSUPPORTED);
        if (rc == HE_OK) {
            float got[4]{};
            assert(api->buf_read(imported, reinterpret_cast<uint8_t *>(got), sizeof(got)) == HE_OK);
            for (int i = 0; i < 4; ++i) close(got[i], host[i]);
            api->buf_free(imported);
        }
        assert(released == (rc == HE_OK ? 1 : 0));
    }
}

} // namespace heme_test
