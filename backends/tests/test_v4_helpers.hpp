// Shared C++17 helpers for ABI v4 native conformance and parity test suites
// (`backends/tests/abi_v4.cpp` and `backends/tests/vulkan_v4.cpp`).
#pragma once

#include "../../cuda/api.h"
#include "../common/math.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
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

} // namespace heme_test
