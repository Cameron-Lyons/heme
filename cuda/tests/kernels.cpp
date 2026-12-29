// Run the actual CUDA kernel bodies on the host with synchronized C++20
// threads so block reductions, vector paths, tiled transposes, fused kernels,
// spatial kernels and boundary checks are verified without a GPU.
#include <atomic>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
struct Index { unsigned x = 0, y = 0, z = 0; };
struct alignas(16) float4 { float x, y, z, w; };
thread_local Index threadIdx{}, blockIdx{}, blockDim{1, 1, 1}, gridDim{1, 1, 1};
thread_local std::barrier<> *barrier;
void atomicExch(int *p, int value) { std::atomic_ref<int>(*p).exchange(value); }
int atomicAdd(int *p, int value) { return std::atomic_ref<int>(*p).fetch_add(value); }
float atomicAdd(float *p, float value) {
    std::atomic_ref<float> ref(*p);
    float old = ref.load(std::memory_order_relaxed);
    while (!ref.compare_exchange_weak(old, old + value, std::memory_order_relaxed)) {}
    return old;
}
} // namespace

#define __global__
#define __device__
#define __shared__ static
#define __syncthreads() barrier->arrive_and_wait()
#define CUDART_INF_F INFINITY
#include "../native/kernels.cuh"
#include "../native/pool.hpp"
#undef CUDART_INF_F
#undef __syncthreads
#undef __shared__
#undef __device__
#undef __global__

namespace {

// --- Host grid launcher and assertions ---

template <class Fn>
void launch(Index grid, Index block, Fn &&fn) {
    const unsigned total = block.x * block.y * block.z;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                std::barrier sync(total);
                std::vector<std::thread> lanes;
                lanes.reserve(total);
                for (unsigned tz = 0; tz < block.z; ++tz)
                    for (unsigned ty = 0; ty < block.y; ++ty)
                        for (unsigned tx = 0; tx < block.x; ++tx) {
                            lanes.emplace_back([&, bx, by, bz, tx, ty, tz] {
                                gridDim = grid;
                                blockDim = block;
                                blockIdx = {bx, by, bz};
                                threadIdx = {tx, ty, tz};
                                barrier = &sync;
                                fn();
                            });
                        }
                for (auto &lane : lanes) lane.join();
            }
}

void close(float a, float b, float tol = 1e-5f) {
    assert(std::fabs(a - b) <= tol + tol * std::fabs(b));
}

// --- Reductions, log-softmax and finiteness ---

void exercise_rows(uint64_t width, unsigned threads, bool check_misc) {
    constexpr uint64_t rows = 6, inner = 3;
    const uint64_t n = rows * width;
    std::vector<float> input(n), squares(n), sums(rows), means(rows), logs(n), logs_reg(n), exps_reg(n);
    for (uint64_t i = 0; i < n; ++i) input[i] = float(int(i % 19) - 9) * 0.25f;
    std::vector<float> bad = input;
    bad.back() = -INFINITY;
    int valid_flag = 0, invalid_flag = 0;

    launch({1, 1, 1}, {threads, 1, 1}, [&] {
        HemeSpec s{};
        if (check_misc) {
            s.op = HE_SQUARE;
            s.count = n;
            heme::map_kernel(s, input.data(), nullptr, squares.data());
            heme::finite_kernel(input.data(), n, &valid_flag);
            heme::finite_kernel(bad.data(), n, &invalid_flag);
        }
        s.op = HE_SUM;
        s.count = rows;
        s.cols = width;
        s.inner = inner;
        heme::reduce_kernel(s, input.data(), sums.data());
        s.op = HE_MEAN;
        heme::reduce_kernel(s, input.data(), means.data());
        s.op = HE_LOG_SOFTMAX;
        s.count = n;
        heme::log_softmax_kernel(s, input.data(), logs.data());
        if (width <= 4ULL * threads) {
            s.inner = 1;
            heme::log_softmax_reg_kernel<4>(s, input.data(), logs_reg.data(), exps_reg.data());
        } else if (width <= 8ULL * threads) {
            s.inner = 1;
            heme::log_softmax_reg_kernel<8>(s, input.data(), logs_reg.data(), exps_reg.data());
        }
    });

    if (check_misc) {
        assert(valid_flag == 0 && invalid_flag == 1);
        for (uint64_t i = 0; i < n; ++i) assert(squares[i] == input[i] * input[i]);
    }
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t start = (r / inner) * width * inner + r % inner;
        double total = 0, peak = -INFINITY, exp_sum = 0;
        for (uint64_t j = 0; j < width; ++j) {
            const double v = input[start + j * inner];
            total += v;
            peak = std::fmax(peak, v);
        }
        for (uint64_t j = 0; j < width; ++j) exp_sum += std::exp(input[start + j * inner] - peak);
        close(sums[r], static_cast<float>(total));
        close(means[r], static_cast<float>(total / width));
        for (uint64_t j = 0; j < width; ++j) {
            const uint64_t i = start + j * inner;
            close(logs[i], static_cast<float>((input[i] - peak) - std::log(exp_sum)));
        }
        if (width <= 8ULL * threads) {
            double cpeak = -INFINITY, csum = 0;
            for (uint64_t j = 0; j < width; ++j) cpeak = std::fmax(cpeak, double(input[r * width + j]));
            for (uint64_t j = 0; j < width; ++j) csum += std::exp(input[r * width + j] - cpeak);
            for (uint64_t j = 0; j < width; ++j) {
                const float lv = static_cast<float>((input[r * width + j] - cpeak) - std::log(csum));
                close(logs_reg[r * width + j], lv);
                close(exps_reg[r * width + j], std::exp(lv));
            }
        }
    }
}

void exercise_two_stage_and_strided() {
    // Two-stage reduction across multiple parts and multiple rows (with cancellation & overflow).
    constexpr uint64_t rows = 2, cols = 520, parts = 4;
    std::vector<float> x(rows * cols);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = float(int(i % 23) - 11) * 0.125f + (i % 3 == 0 ? 1000.0f : -1000.0f);
    std::vector<double> partial(rows * parts, 0.0);
    std::vector<float> out(rows, 0.0f);
    launch({parts, rows, 1}, {32, 1, 1}, [&] {
        heme::reduce_part_kernel(x.data(), partial.data(), cols, parts);
    });
    launch({rows, 1, 1}, {32, 1, 1}, [&] {
        heme::reduce_finish_kernel(partial.data(), out.data(), parts, cols, true);
    });
    for (uint64_t r = 0; r < rows; ++r) {
        double sum = 0;
        for (uint64_t j = 0; j < cols; ++j) sum += x[r * cols + j];
        close(out[r], static_cast<float>(sum / cols));
    }

    // Zero-barrier warp vec4 reduction (including overflow fallback to double).
    constexpr uint64_t wrows = 5, wcols = 132, wquads = wcols / 4;
    alignas(16) float wx[wrows * wcols];
    float wout[wrows]{};
    for (uint64_t r = 0; r < wrows; ++r)
        for (uint64_t c = 0; c < wcols; ++c)
            wx[r * wcols + c] = r == 4 ? 2.0e38f : float(int((r * 13 + c) % 17) - 8) * 0.25f;
    launch({2, 1, 1}, {32, 4, 1}, [&] {
        heme::reduce_warp_vec4_kernel(wrows, wquads, true, wx, wout);
    });
    for (uint64_t r = 0; r < wrows; ++r) {
        double sum = 0;
        for (uint64_t c = 0; c < wcols; ++c) sum += wx[r * wcols + c];
        close(wout[r], static_cast<float>(sum / wcols));
    }

    // Coalesced strided 1D, 2D and vectorized float4 reductions.
    constexpr uint64_t outer = 2, cols_s = 19, inner = 37;
    std::vector<float> sx(outer * cols_s * inner);
    for (uint64_t i = 0; i < sx.size(); ++i) sx[i] = float(int(i % 31) - 15) * 0.5f;
    std::vector<float> out1(outer * inner), out2(outer * inner);
    HemeSpec s{};
    s.op = HE_SUM;
    s.count = outer * inner;
    s.cols = cols_s;
    s.inner = inner;
    launch({2, outer, 1}, {32, 1, 1}, [&] { heme::reduce_strided_1d_kernel(s, sx.data(), out1.data()); });
    s.op = HE_MEAN;
    launch({2, outer, 1}, {32, 8, 1}, [&] { heme::reduce_strided_2d_kernel(s, sx.data(), out2.data()); });
    for (uint64_t o = 0; o < outer; ++o)
        for (uint64_t c = 0; c < inner; ++c) {
            double sum = 0;
            for (uint64_t j = 0; j < cols_s; ++j) sum += sx[(o * cols_s + j) * inner + c];
            close(out1[o * inner + c], static_cast<float>(sum));
            close(out2[o * inner + c], static_cast<float>(sum / cols_s));
        }

    constexpr uint64_t vinner = 16, vquads = vinner / 4;
    alignas(16) float vx[outer * cols_s * vinner], vout[outer * vinner], vfast[vinner];
    for (uint64_t i = 0; i < outer * cols_s * vinner; ++i)
        vx[i] = float(int(i % 29) - 14) * 0.25f;
    launch({1, outer, 1}, {4, 8, 1}, [&] {
        heme::reduce_strided_vec4_kernel(outer, cols_s, vquads, false, vx, vout);
    });
    launch({2, 1, 1}, {2, 8, 1}, [&] {
        heme::reduce_strided_fast_vec4_kernel(cols_s, vquads, true, vx, vfast);
    });
    for (uint64_t o = 0; o < outer; ++o)
        for (uint64_t c = 0; c < vinner; ++c) {
            double sum = 0;
            for (uint64_t j = 0; j < cols_s; ++j) sum += vx[(o * cols_s + j) * vinner + c];
            close(vout[o * vinner + c], static_cast<float>(sum));
            if (o == 0) close(vfast[c], static_cast<float>(sum / cols_s));
        }
}

void exercise_softmax_vec4() {
    // Sub-warp (16-lane) fused scale + 2D causal mask + softmax.
    constexpr uint64_t rows = 6, cols = 16, quads = cols / 4, mask_rows = 3;
    alignas(16) float x[rows * cols], mask[mask_rows * cols];
    alignas(16) float os[rows * cols], om[rows * cols], ol[rows * cols], oe[rows * cols];
    for (uint64_t i = 0; i < rows * cols; ++i) x[i] = float(int(i % 13) - 6) * 0.2f;
    for (uint64_t r = 0; r < mask_rows; ++r)
        for (uint64_t c = 0; c < cols; ++c)
            mask[r * cols + c] = c > r + 4 ? -INFINITY : 0.0f;
    float sc = 0.5f;
    launch({1, 1, 1}, {16, 8, 1}, [&] {
        heme::softmax_vec4_warp_kernel<1, 16>(rows, quads, x, &sc, mask, mask_rows, os, om, ol, oe);
    });
    for (uint64_t r = 0; r < rows; ++r) {
        double peak = -INFINITY, sum = 0;
        for (uint64_t c = 0; c < cols; ++c) {
            const float sv = x[r * cols + c] * sc;
            const float mv = sv + mask[(r % mask_rows) * cols + c];
            close(os[r * cols + c], sv);
            if (std::isfinite(mv)) close(om[r * cols + c], mv);
            peak = std::fmax(peak, double(mv));
        }
        for (uint64_t c = 0; c < cols; ++c)
            sum += std::exp(double(x[r * cols + c] * sc + mask[(r % mask_rows) * cols + c]) - peak);
        for (uint64_t c = 0; c < cols; ++c) {
            const double mv = double(x[r * cols + c] * sc + mask[(r % mask_rows) * cols + c]);
            const double lv = (mv - peak) - std::log(sum);
            if (std::isfinite(mv)) close(ol[r * cols + c], static_cast<float>(lv));
            close(oe[r * cols + c], static_cast<float>(std::exp(lv)));
        }
    }

    // Block-wide plain & fused vec4 softmax + softmax backward.
    constexpr uint64_t bcols = 64, bquads = bcols / 4;
    alignas(16) float bx[2 * bcols], bol[2 * bcols], boe[2 * bcols], bdp[2 * bcols], bdx[2 * bcols];
    for (uint64_t i = 0; i < 2 * bcols; ++i) {
        bx[i] = float(int(i % 19) - 9) * 0.15f;
        bdp[i] = float(int(i % 11) - 5) * 0.1f;
    }
    launch({2, 1, 1}, {32, 1, 1}, [&] {
        heme::softmax_vec4_block_kernel<1, false>(
            2, bquads, bx, nullptr, nullptr, 1, nullptr, nullptr, bol, boe);
    });
    for (uint64_t r = 0; r < 2; ++r) {
        double peak = -INFINITY, sum = 0;
        for (uint64_t c = 0; c < bcols; ++c) peak = std::fmax(peak, double(bx[r * bcols + c]));
        for (uint64_t c = 0; c < bcols; ++c) sum += std::exp(double(bx[r * bcols + c]) - peak);
        for (uint64_t c = 0; c < bcols; ++c) {
            const double lv = (double(bx[r * bcols + c]) - peak) - std::log(sum);
            close(bol[r * bcols + c], static_cast<float>(lv));
            close(boe[r * bcols + c], static_cast<float>(std::exp(lv)));
        }
    }
    launch({1, 1, 1}, {16, 8, 1}, [&] {
        heme::softmax_bwd_vec4_warp_kernel<1, 16>(2, bquads, bdp, boe, &sc, bdx);
    });
    for (uint64_t r = 0; r < 2; ++r) {
        double dot = 0;
        for (uint64_t c = 0; c < bcols; ++c) dot += double(bdp[r * bcols + c]) * double(boe[r * bcols + c]);
        for (uint64_t c = 0; c < bcols; ++c)
            close(bdx[r * bcols + c], static_cast<float>((bdp[r * bcols + c] * boe[r * bcols + c] - boe[r * bcols + c] * dot) * sc));
    }

    // FlashAttention forward (<32, false> and <32, true>) with causal mask.
    for (bool interleaved : {false, true}) {
        const uint32_t B = 1, H = 2, T = 20, Dh = 32;
        const size_t n = size_t(B) * H * T * Dh;
        std::vector<float> Q(n), K(n), V(n), O(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            Q[i] = float(int(i % 13) - 6) * 0.15f;
            K[i] = float(int((i * 3) % 11) - 5) * 0.15f;
            V[i] = float(int((i * 7) % 17) - 8) * 0.1f;
        }
        std::vector<float> fmask(T * T, 0.0f);
        for (uint32_t r = 0; r < T; ++r)
            for (uint32_t c = r + 1; c < T; ++c) fmask[r * T + c] = -std::numeric_limits<float>::infinity();
        const float fsc = 1.0f / std::sqrt(float(Dh));
        launch({(T + 15) / 16, H, B}, {32, 4, 1}, [&] {
            if (interleaved)
                heme::flash_attn_fwd_kernel<32, true>(B, H, H, T, T, Q.data(), K.data(), V.data(), &fsc, fmask.data(), T, O.data());
            else
                heme::flash_attn_fwd_kernel<32, false>(B, H, H, T, T, Q.data(), K.data(), V.data(), &fsc, fmask.data(), T, O.data());
        });
        auto idx = [&](uint32_t b, uint32_t h, uint32_t t, uint32_t d) {
            return interleaved ? ((size_t(b) * T + t) * H + h) * Dh + d
                               : ((size_t(b) * H + h) * T + t) * Dh + d;
        };
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t tq = 0; tq < T; ++tq) {
                std::vector<double> scores(T);
                double mx = -1e30;
                for (uint32_t tk = 0; tk <= tq; ++tk) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < Dh; ++d) dot += Q[idx(0, h, tq, d)] * K[idx(0, h, tk, d)];
                    scores[tk] = dot * fsc;
                    if (scores[tk] > mx) mx = scores[tk];
                }
                double sum = 0.0;
                for (uint32_t tk = 0; tk <= tq; ++tk) { scores[tk] = std::exp(scores[tk] - mx); sum += scores[tk]; }
                for (uint32_t d = 0; d < Dh; ++d) {
                    double ref = 0.0;
                    for (uint32_t tk = 0; tk <= tq; ++tk) ref += (scores[tk] / sum) * V[idx(0, h, tk, d)];
                    close(O[idx(0, h, tq, d)], static_cast<float>(ref), 1e-4f);
                }
            }
        }
    }
}

// --- Flat elementwise, 2D broadcast, transpose, permute and windows ---

void exercise_flat_and_broadcast() {
    constexpr uint64_t n = 39;
    alignas(16) float a[40], b[40], out[40];
    for (uint64_t i = 0; i < n; ++i) {
        a[i] = float(i) * 0.25f - 2.0f;
        b[i] = float(i % 7) + 1.0f;
    }
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::flat_map_kernel(HE_RELU, n, heme::FLAT_UNARY, a, nullptr, out);
    });
    for (uint64_t i = 0; i < n; ++i) assert(out[i] == (a[i] < 0 ? 0.0f : a[i]));
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::flat_map_kernel(HE_ADD, n, heme::FLAT_BINARY, a, b, out);
    });
    for (uint64_t i = 0; i < n; ++i) assert(out[i] == a[i] + b[i]);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::flat_map_kernel(HE_MUL, n, heme::FLAT_RIGHT_SCALAR, a, b, out);
    });
    for (uint64_t i = 0; i < n; ++i) assert(out[i] == a[i] * b[0]);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::flat_map_kernel(HE_SUB, n, heme::FLAT_LEFT_SCALAR, a, b, out);
    });
    for (uint64_t i = 0; i < n; ++i) assert(out[i] == a[0] - b[i]);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::flat_map_kernel(HE_GATHER, n, heme::FLAT_FILL, a, nullptr, out);
    });
    for (uint64_t i = 0; i < n; ++i) assert(out[i] == a[0]);

    constexpr uint64_t rows = 5, cols = 12, quads = cols / 4;
    alignas(16) float ma[rows * cols], rb[cols], cb[rows], mout[rows * cols];
    for (uint64_t i = 0; i < rows * cols; ++i) ma[i] = float(i) * 0.5f;
    for (uint64_t c = 0; c < cols; ++c) rb[c] = float(c + 1);
    for (uint64_t r = 0; r < rows; ++r) cb[r] = float(r + 2);
    launch({1, 1, 1}, {8, 2, 1}, [&] {
        heme::broadcast2d_vec4_kernel(HE_ADD, rows, quads, false, ma, rb, mout);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c) assert(mout[r * cols + c] == ma[r * cols + c] + rb[c]);
    launch({1, 1, 1}, {8, 8, 1}, [&] {
        heme::broadcast2d_vec4_kernel(HE_DIV, rows, quads, true, ma, cb, mout);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c) close(mout[r * cols + c], ma[r * cols + c] / cb[r]);

    // Fused scalar binary op + fill and dead-intermediate flat elementwise pair.
    const float sa = 2.5f, sb = 0.5f;
    float sout = 0.0f;
    launch({1, 1, 1}, {32, 1, 1}, [&] {
        heme::scalar_op_fill_kernel(HE_MUL, 21, &sa, &sb, &sout, out);
    });
    close(sout, 1.25f);
    for (uint64_t i = 0; i < 21; ++i) close(out[i], 1.25f);
    alignas(16) float pc[20];
    for (uint64_t i = 0; i < 20; ++i) pc[i] = -0.3f;
    launch({1, 1, 1}, {32, 1, 1}, [&] {
        heme::flat_pair_kernel(3, HE_ADD, HE_MUL, 20, a, b, pc, out);
    });
    for (uint64_t i = 0; i < 20; ++i) close(out[i], (a[i] + b[i]) * pc[i]);
}

void exercise_transpose_permute_windows() {
    // Tiled batched 2D transpose with non-multiple-of-32 dimensions.
    constexpr uint64_t batches = 2, dst_rows = 35, dst_cols = 37;
    std::vector<float> tin(batches * dst_cols * dst_rows), tout(batches * dst_rows * dst_cols, -1.0f);
    for (uint64_t i = 0; i < tin.size(); ++i) tin[i] = float(i);
    launch({2, 2, batches}, {32, 8, 1}, [&] {
        heme::transpose_kernel(batches, dst_rows, dst_cols, tin.data(), tout.data());
    });
    for (uint64_t k = 0; k < batches; ++k)
        for (uint64_t r = 0; r < dst_rows; ++r)
            for (uint64_t c = 0; c < dst_cols; ++c)
                assert(tout[(k * dst_rows + r) * dst_cols + c] == tin[(k * dst_cols + c) * dst_rows + r]);

    // [0, 2, 1, 3] permute (vec4) + fused bias_permute_0213.
    constexpr uint64_t d0 = 2, d1 = 3, d2 = 5, d3 = 8;
    alignas(16) float pin[d0 * d2 * d1 * d3], pbias[d1 * d3], pout[d0 * d1 * d2 * d3],
        bout[d0 * d2 * d1 * d3], bpout[d0 * d1 * d2 * d3];
    for (uint64_t i = 0; i < d0 * d2 * d1 * d3; ++i) pin[i] = float(i) * 0.25f;
    for (uint64_t i = 0; i < d1 * d3; ++i) pbias[i] = float(i) * 0.1f - 1.0f;
    launch({2, d1, d0}, {2, 4, 1}, [&] {
        heme::permute_0213_kernel(d0, d1, d2, d3, pin, pout);
        heme::bias_permute_0213_vec4_kernel(d0, d1, d2, d3 / 4, pin, pbias, bout, bpout);
    });
    for (uint64_t i0 = 0; i0 < d0; ++i0)
        for (uint64_t i1 = 0; i1 < d1; ++i1)
            for (uint64_t i2 = 0; i2 < d2; ++i2)
                for (uint64_t i3 = 0; i3 < d3; ++i3) {
                    const uint64_t src_idx = ((i0 * d2 + i2) * d1 + i1) * d3 + i3;
                    const uint64_t dst_idx = ((i0 * d1 + i1) * d2 + i2) * d3 + i3;
                    assert(pout[dst_idx] == pin[src_idx]);
                    close(bout[src_idx], pin[src_idx] + pbias[i1 * d3 + i3]);
                    close(bpout[dst_idx], pin[src_idx] + pbias[i1 * d3 + i3]);
                }

    // NHWC unfold and fold (stride 1 and stride 2 with padding, vec4 and scalar).
    for (uint64_t stride : {1ULL, 2ULL}) {
        for (uint64_t C : {4ULL, 3ULL}) {
            const uint64_t B = 2, H = 5, W = 6, kh = 3, kw = 2, pad = 1;
            const uint64_t out_r = (H + 2 * pad - kh) / stride + 1;
            const uint64_t out_c = (W + 2 * pad - kw) / stride + 1;
            std::vector<float> img(B * H * W * C);
            for (size_t i = 0; i < img.size(); ++i) img[i] = float(int(i % 19) - 9) * 0.5f;
            std::vector<float> patches(B * out_r * out_c * kh * kw * C, -99.0f);
            std::vector<float> folded(B * H * W * C, -99.0f);

            HemeSpec su{};
            su.op = HE_UNFOLD;
            su.count = patches.size();
            su.rows = out_r;
            su.cols = out_c;
            su.rank = 4;
            su.dims[0] = B; su.dims[1] = H; su.dims[2] = W; su.dims[3] = C;
            su.left[0] = kh; su.left[1] = kw; su.left[2] = stride; su.left[3] = pad;
            launch({2, static_cast<unsigned>(out_r), static_cast<unsigned>(B)}, {4, 4, 1}, [&] {
                heme::unfold_kernel(B, H, W, C, out_r, out_c, kh, kw, stride, pad,
                                    img.data(), patches.data());
            });
            for (size_t i = 0; i < patches.size(); ++i)
                close(patches[i], heme::window_value(su, i, img.data()));

            HemeSpec sf = su;
            sf.op = HE_FOLD;
            sf.count = folded.size();
            launch({2, static_cast<unsigned>(H), static_cast<unsigned>(B)}, {4, 4, 1}, [&] {
                heme::fold_kernel(B, H, W, C, out_r, out_c, kh, kw, stride, pad,
                                  patches.data(), folded.data());
            });
            for (size_t i = 0; i < folded.size(); ++i)
                close(folded[i], heme::window_value(sf, i, patches.data()));
        }
    }
}

// --- Fused layer, LayerNorm, MSE, ReLU backward and optimizer kernels ---

void exercise_fused_layers() {
    constexpr uint64_t rows = 5, cols = 12, quads = cols / 4;
    alignas(16) float ma[rows * cols], rb[cols], cb[rows];
    alignas(16) float mid[rows * cols], f2out[rows * cols], norm_o[rows * cols], sc_o[rows * cols];
    for (uint64_t i = 0; i < rows * cols; ++i) ma[i] = float(i) * 0.5f - 10.0f;
    for (uint64_t c = 0; c < cols; ++c) rb[c] = float(c + 1) * 0.25f;
    for (uint64_t r = 0; r < rows; ++r) cb[r] = float(r + 2);

    launch({1, 1, 1}, {8, 2, 1}, [&] {
        heme::broadcast2d_unary_vec4_kernel(HE_ADD, HE_RELU, rows, quads, false, ma, rb, mid, f2out);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c) {
            const float v = ma[r * cols + c] + rb[c];
            assert(mid[r * cols + c] == v && f2out[r * cols + c] == (v < 0 ? 0.0f : v));
        }

    launch({1, 1, 1}, {8, 8, 1}, [&] {
        heme::norm_affine_vec4_kernel(rows, quads, ma, cb, rb, rb, norm_o, sc_o, f2out);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c) {
            const float n0 = ma[r * cols + c] / cb[r];
            close(norm_o[r * cols + c], n0);
            close(sc_o[r * cols + c], n0 * rb[c]);
            close(f2out[r * cols + c], n0 * rb[c] + rb[c]);
        }

    // Full fused LayerNorm (warp & block forward + backward d_x, d_gamma, d_beta).
    float eps = 1e-5f;
    alignas(16) float mean_o[rows], cent_o[rows * cols], sq_o[rows * cols];
    alignas(16) float var_o[rows], stab_o[rows], dev_o[rows], ln_out[rows * cols], ln_blk[rows * cols];
    alignas(16) float dy_in[rows * cols], dx_w[rows * cols], dx_b[rows * cols], dg[cols], db[cols];
    for (uint64_t i = 0; i < rows * cols; ++i) dy_in[i] = float(int(i % 7) - 3) * 0.5f;
    launch({2, 1, 1}, {32, 4, 1}, [&] {
        heme::layernorm_full_vec4_warp_kernel<1>(
            rows, quads, ma, &eps, rb, rb,
            mean_o, cent_o, sq_o, var_o, stab_o, dev_o, norm_o, sc_o, ln_out);
        heme::layernorm_bwd_dx_warp_kernel<1>(rows, quads, dy_in, norm_o, dev_o, rb, dx_w);
    });
    launch({rows, 1, 1}, {32, 1, 1}, [&] {
        heme::layernorm_full_vec4_block_kernel<1>(
            rows, quads, ma, &eps, rb, rb,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ln_blk);
        heme::layernorm_bwd_dx_block_kernel<1>(rows, quads, dy_in, norm_o, dev_o, rb, dx_b);
    });
    launch({1, 1, 1}, {4, 4, 1}, [&] {
        heme::layernorm_bwd_dgb_kernel(rows, quads, dy_in, norm_o, dg, db);
    });
    for (uint64_t r = 0; r < rows; ++r) {
        double m = 0, v = 0;
        for (uint64_t c = 0; c < cols; ++c) m += ma[r * cols + c];
        m /= cols;
        for (uint64_t c = 0; c < cols; ++c) v += (ma[r * cols + c] - m) * (ma[r * cols + c] - m);
        v /= cols;
        const float sd = std::sqrt(static_cast<float>(v) + eps);
        close(mean_o[r], static_cast<float>(m));
        close(var_o[r], static_cast<float>(v));
        close(dev_o[r], sd);
        double s1 = 0, s2 = 0;
        for (uint64_t c = 0; c < cols; ++c) {
            const float cn = ma[r * cols + c] - static_cast<float>(m);
            const float ref = (cn / sd) * rb[c] + rb[c];
            close(cent_o[r * cols + c], cn);
            close(ln_out[r * cols + c], ref);
            close(ln_blk[r * cols + c], ref);
            const double dn = dy_in[r * cols + c] * rb[c];
            s1 += dn;
            s2 += dn * norm_o[r * cols + c];
        }
        for (uint64_t c = 0; c < cols; ++c) {
            const double dn = dy_in[r * cols + c] * rb[c];
            const float ref = static_cast<float>((dn - (s1 + norm_o[r * cols + c] * s2) / double(cols)) / sd);
            close(dx_w[r * cols + c], ref);
            close(dx_b[r * cols + c], ref);
        }
    }
    for (uint64_t c = 0; c < cols; ++c) {
        double rbeta = 0, rgamma = 0;
        for (uint64_t r = 0; r < rows; ++r) {
            rbeta += dy_in[r * cols + c];
            rgamma += dy_in[r * cols + c] * norm_o[r * cols + c];
        }
        close(db[c], static_cast<float>(rbeta));
        close(dg[c], static_cast<float>(rgamma));
    }

    float scv = 0.5f;
    launch({1, 1, 1}, {8, 8, 1}, [&] {
        heme::scale_add_row_vec4_kernel(rows, quads, ma, &scv, rb, sc_o, f2out);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c)
            close(f2out[r * cols + c], ma[r * cols + c] * scv + rb[c]);

    // Fused ReLU backward & fused MSE fwd+bwd.
    alignas(16) float mask_o[rows * cols], dx_o[rows * cols];
    launch({1, 1, 1}, {32, 1, 1}, [&] {
        heme::relu_bwd_kernel(rows * cols, dy_in, ma, mask_o, dx_o);
    });
    for (uint64_t i = 0; i < rows * cols; ++i) {
        const float m = ma[i] > 0.0f ? 1.0f : 0.0f;
        assert(mask_o[i] == m && dx_o[i] == dy_in[i] * m);
    }

    float seed = 1.0f, inv_n = 1.0f / float(rows * cols), loss_o = 0.0f;
    launch({1, 1, 1}, {32, 1, 1}, [&] {
        heme::mse_fwd_bwd_kernel(rows * cols, ma, dy_in, &seed, &inv_n, &loss_o, dx_o);
    });
    double ref_loss = 0;
    for (uint64_t i = 0; i < rows * cols; ++i) {
        const float r = ma[i] - dy_in[i];
        ref_loss += double(r * r);
        close(dx_o[i], 2.0f * seed * inv_n * r);
    }
    close(loss_o, static_cast<float>(ref_loss / double(rows * cols)));
}

void exercise_mlp2_train() {
    // Verify fused single-block and two-stage 2-layer MLP + MSE + AdamW kernels against exact CPU math.
    for (uint32_t B : {6u, 36u}) {
        constexpr uint32_t In = 5, Hid = 7, Out = 3;
        std::vector<float> x(B * In), tgt(B * Out);
        std::vector<float> W1(In * Hid), b1(Hid), W2(Hid * Out), b2(Out);
        std::vector<float> mW1(In * Hid, 0.0f), vW1(In * Hid, 0.0f);
        std::vector<float> mb1(Hid, 0.0f), vb1(Hid, 0.0f);
        std::vector<float> mW2(Hid * Out, 0.0f), vW2(Hid * Out, 0.0f);
        std::vector<float> mb2(Out, 0.0f), vb2(Out, 0.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) * 0.2f;
        for (size_t i = 0; i < tgt.size(); ++i) tgt[i] = float(int(i % 7) - 3) * 0.25f;
        for (size_t i = 0; i < W1.size(); ++i) W1[i] = float(int(i % 11) - 5) * 0.1f;
        for (size_t i = 0; i < b1.size(); ++i) b1[i] = float(i) * 0.05f - 0.1f;
        for (size_t i = 0; i < W2.size(); ++i) W2[i] = float(int(i % 9) - 4) * 0.12f;
        for (size_t i = 0; i < b2.size(); ++i) b2[i] = float(i) * 0.03f;

        std::vector<float> W1_o(In * Hid), b1_o(Hid), W2_o(Hid * Out), b2_o(Out);
        std::vector<float> mW1_o(In * Hid), vW1_o(In * Hid), mb1_o(Hid), vb1_o(Hid);
        std::vector<float> mW2_o(Hid * Out), vW2_o(Hid * Out), mb2_o(Out), vb2_o(Out);
        float p1 = 1.0f, p2 = 1.0f, b1c = 0.9f, b2c = 0.999f, one = 1.0f;
        float p1_o = 0, c1_o = 0, p2_o = 0, c2_o = 0;
        float a1 = 0.1f, a2 = 0.001f, eps = 1e-8f, lr = 0.01f, wd = 0.02f;
        float seed = 1.0f, inv_n = 1.0f / float(B * Out), loss_o = 0;
        int inv_flag = 1;
        heme::HostValidation hv{1, 0.0f};

        heme::Mlp2TrainParams mp{};
        mp.B = B; mp.In = In; mp.Hid = Hid; mp.Out = Out;
        mp.x = x.data(); mp.target = tgt.data();
        mp.W1 = W1.data(); mp.b1 = b1.data(); mp.W2 = W2.data(); mp.b2 = b2.data();
        mp.mW1 = mW1.data(); mp.vW1 = vW1.data(); mp.mb1 = mb1.data(); mp.vb1 = vb1.data();
        mp.mW2 = mW2.data(); mp.vW2 = vW2.data(); mp.mb2 = mb2.data(); mp.vb2 = vb2.data();
        mp.W1_out = W1_o.data(); mp.b1_out = b1_o.data();
        mp.W2_out = W2_o.data(); mp.b2_out = b2_o.data();
        mp.mW1_out = mW1_o.data(); mp.vW1_out = vW1_o.data();
        mp.mb1_out = mb1_o.data(); mp.vb1_out = vb1_o.data();
        mp.mW2_out = mW2_o.data(); mp.vW2_out = vW2_o.data();
        mp.mb2_out = mb2_o.data(); mp.vb2_out = vb2_o.data();
        mp.p1 = &p1; mp.b1c = &b1c; mp.one = &one; mp.p2 = &p2; mp.b2c = &b2c;
        mp.p1_out = &p1_o; mp.c1_out = &c1_o; mp.p2_out = &p2_o; mp.c2_out = &c2_o;
        mp.a1 = &a1; mp.a2 = &a2; mp.eps = &eps; mp.lr = &lr; mp.wd = &wd;
        mp.seed = &seed; mp.inv_n = &inv_n; mp.loss_out = &loss_o; mp.check_flags = 0x3FFFu;

        if (B <= 16) {
            launch({1, 1, 1}, {32, 1, 1}, [&] {
                heme::mlp2_train_small_kernel(mp, &inv_flag, &hv);
            });
        } else {
            constexpr uint32_t parts = 2;
            constexpr uint32_t chunk = 18;
            const uint32_t total = In * Hid + Hid + Hid * Out + Out;
            const uint32_t gstride = (total + 31u) & ~31u;
            std::vector<double> lpart(parts, 0.0);
            std::vector<float> gpart(size_t(parts) * gstride, 0.0f);
            int done_cnt = 0;
            launch({parts, 1, 1}, {32, 1, 1}, [&] {
                heme::mlp2_train_part_kernel(mp, chunk, parts, gstride, lpart.data(), gpart.data(), &inv_flag);
            });
            launch({static_cast<unsigned>((total + 31) / 32), 1, 1}, {32, 1, 1}, [&] {
                heme::mlp2_train_finish_kernel(mp, parts, gstride, lpart.data(), gpart.data(), &inv_flag, &done_cnt, &hv);
            });
            assert(done_cnt == 0);
        }
        assert(inv_flag == 0 && hv.failed == 0 && hv.loss == loss_o);

        // Independent CPU reference
        std::vector<float> h1(B * Hid), dy(B * Out), dh0(B * Hid);
        double ref_loss = 0;
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t h = 0; h < Hid; ++h) {
                float acc = b1[h];
                for (uint32_t k = 0; k < In; ++k) acc += x[r * In + k] * W1[k * Hid + h];
                h1[r * Hid + h] = acc < 0.0f ? 0.0f : acc;
            }
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t o = 0; o < Out; ++o) {
                float acc = b2[o];
                for (uint32_t h = 0; h < Hid; ++h) acc += h1[r * Hid + h] * W2[h * Out + o];
                const float res = acc - tgt[r * Out + o];
                ref_loss += double(res * res);
                dy[r * Out + o] = res * (2.0f * seed * inv_n);
            }
        close(loss_o, static_cast<float>(ref_loss / double(B * Out)));
        for (uint32_t r = 0; r < B; ++r)
            for (uint32_t h = 0; h < Hid; ++h) {
                float g = 0;
                for (uint32_t o = 0; o < Out; ++o) g += dy[r * Out + o] * W2[h * Out + o];
                dh0[r * Hid + h] = h1[r * Hid + h] > 0.0f ? g : 0.0f;
            }
        const float c1 = 1.0f - p1 * b1c, c2 = 1.0f - p2 * b2c;
        auto adamw_ref = [&](float w, float m, float v, float g) {
            const float mn = m * b1c + g * a1;
            const float vn = v * b2c + g * g * a2;
            return w - ((mn / c1) / (std::sqrt(vn / c2) + eps) + w * wd) * lr;
        };
        for (uint32_t k = 0; k < In; ++k)
            for (uint32_t h = 0; h < Hid; ++h) {
                float g = 0;
                for (uint32_t r = 0; r < B; ++r) g += x[r * In + k] * dh0[r * Hid + h];
                const size_t idx = k * Hid + h;
                close(W1_o[idx], adamw_ref(W1[idx], mW1[idx], vW1[idx], g), 2e-5f);
            }
        for (uint32_t h = 0; h < Hid; ++h)
            for (uint32_t o = 0; o < Out; ++o) {
                float g = 0;
                for (uint32_t r = 0; r < B; ++r) g += h1[r * Hid + h] * dy[r * Out + o];
                const size_t idx = h * Out + o;
                close(W2_o[idx], adamw_ref(W2[idx], mW2[idx], vW2[idx], g), 2e-5f);
            }
    }
}

void exercise_fused_optimizers() {
    constexpr uint64_t an = 13;
    alignas(16) float ag[16], am[16], av[16], aw[16], am_out[16], av_out[16], aw_out[16];
    alignas(16) float am2[16], av2[16], aw2[16];
    for (uint64_t i = 0; i < an; ++i) {
        ag[i] = float(int(i) - 6) * 0.1f;
        am[i] = float(i) * 0.01f;
        av[i] = float(i + 1) * 0.02f;
        aw[i] = float(i) * 0.25f - 1.0f;
    }
    float a1 = 0.1f, a2 = 0.001f, b1 = 0.9f, b2 = 0.999f;
    float eps = 1e-8f, lr = 0.01f, wd = 0.05f;
    float p1 = 0.9f, p2 = 0.999f, one = 1.0f, p1_out = 0, c1_out = 0, p2_out = 0, c2_out = 0;

    // Multi-tensor AdamW + inline powers across 2 tensors in one launch (including tail elements).
    heme::AdamMultiBatch batch{};
    batch.count = 2;
    batch.has_powers = 1;
    batch.pow_flags = 3;
    batch.p1 = &p1; batch.b1 = &b1; batch.one = &one; batch.p1_out = &p1_out; batch.c1_out = &c1_out;
    batch.p2 = &p2; batch.b2 = &b2; batch.p2_out = &p2_out; batch.c2_out = &c2_out;
    batch.a1 = &a1; batch.a2 = &a2; batch.eps = &eps; batch.lr = &lr; batch.wd = &wd;
    batch.t[0] = {an, ag, am, av, aw, am_out, av_out, aw_out, 0, 1, 7};
    batch.t[1] = {8, ag, am, av, aw, am2, av2, aw2, 1, 1, 7};
    int flag = 0;
    launch({2, 1, 1}, {16, 1, 1}, [&] {
        heme::adam_multi_step_kernel(batch, &flag);
    });
    assert(flag == 0);
    close(p1_out, p1 * b1);
    close(c1_out, 1.0f - p1 * b1);
    close(p2_out, p2 * b2);
    close(c2_out, 1.0f - p2 * b2);
    for (uint64_t i = 0; i < an; ++i) {
        const float mn = am[i] * b1 + ag[i] * a1;
        const float vn = av[i] * b2 + (ag[i] * ag[i]) * a2;
        const float wn = aw[i] - ((mn / c1_out) / (std::sqrt(vn / c2_out) + eps) + aw[i] * wd) * lr;
        close(am_out[i], mn);
        close(av_out[i], vn);
        close(aw_out[i], wn);
        if (i < 8) {
            close(am2[i], mn);
            close(av2[i], vn);
            close(aw2[i], wn);
        }
    }

    // Powers-only mode (count == 0) and non-finite rejection (has_powers == 0, plain Adam).
    heme::AdamMultiBatch pow_only{};
    pow_only.count = 0;
    pow_only.has_powers = 1;
    pow_only.pow_flags = 3;
    pow_only.p1 = &p1; pow_only.b1 = &b1; pow_only.one = &one;
    pow_only.p1_out = &p1_out; pow_only.c1_out = &c1_out;
    pow_only.p2 = &p2; pow_only.b2 = &b2;
    pow_only.p2_out = &p2_out; pow_only.c2_out = &c2_out;
    launch({1, 1, 1}, {1, 1, 1}, [&] {
        heme::adam_multi_step_kernel(pow_only, &flag);
    });
    assert(flag == 0);

    ag[5] = NAN;
    batch.count = 1;
    batch.has_powers = 0;
    batch.c1_in = &c1_out;
    batch.c2_in = &c2_out;
    batch.wd = nullptr;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::adam_multi_step_kernel(batch, &flag);
    });
    assert(flag == 1);

    // Pack validation kernel.
    float obj = 1.25f;
    heme::HostValidation hv{};
    launch({1, 1, 1}, {1, 1, 1}, [&] {
        heme::pack_validation_kernel(&flag, &obj, &hv);
    });
    assert(hv.failed == 1 && hv.loss == 1.25f);

    // SGD + momentum.
    flag = 0;
    ag[5] = 0.25f;
    float beta = 0.8f;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::sgd_step_kernel(an, ag, am, aw, am_out, aw_out, &beta, &lr, true, true, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < an; ++i) {
        const float mn = am[i] * beta + ag[i];
        close(am_out[i], mn);
        close(aw_out[i], aw[i] - mn * lr);
    }
}

void exercise_extended_elementwise_and_casts() {
    constexpr uint64_t n = 12;
    const float xs[n] = {-3.5f, -1.7f, -0.5f, -0.0f, 0.0f, 0.25f, 0.5f, 1.0f, 1.7f, 2.5f, 4.0f, 9.0f};
    std::vector<float> out(n);

    const uint64_t simple_ops[] = {
        HE_ABS, HE_SIGN, HE_FLOOR, HE_CEIL, HE_ROUND, HE_SILU
    };
    for (uint64_t op : simple_ops) {
        launch({1, 1, 1}, {16, 1, 1}, [&] {
            heme::ext_unary_simple_kernel(op, n, xs, out.data());
        });
        for (uint64_t i = 0; i < n; ++i) close(out[i], heme::apply_unary(op, xs[i]));
    }
    const float pos_xs[4] = {1.0f, 4.0f, 9.0f, 16.0f};
    std::vector<float> rsqrt_out(4);
    launch({1, 1, 1}, {8, 1, 1}, [&] {
        heme::ext_unary_simple_kernel(HE_RSQRT, 4, pos_xs, rsqrt_out.data());
    });
    for (uint64_t i = 0; i < 4; ++i) close(rsqrt_out[i], 1.0f / std::sqrt(pos_xs[i]));

    std::vector<float> s_out(n), c_out(n), e_out(n), g_out(n);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::sin_kernel(n, xs, s_out.data());
        heme::cos_kernel(n, xs, c_out.data());
        heme::erf_kernel(n, xs, e_out.data());
        heme::gelu_kernel(n, xs, g_out.data());
    });
    for (uint64_t i = 0; i < n; ++i) {
        close(s_out[i], std::sin(xs[i]));
        close(c_out[i], std::cos(xs[i]));
        close(e_out[i], std::erf(xs[i]));
        close(g_out[i], 0.5f * xs[i] * (1.0f + std::erf(xs[i] * 0.7071067811865475f)));
    }

    // Extended binary ops with 2D broadcasting and NaN propagation.
    const float ba[6] = {2.0f, -1.0f, NAN, 3.0f, 0.0f, 4.0f};
    const float bb[3] = {3.0f, -1.0f, 1.0f};
    HemeSpec bs{};
    bs.count = 6;
    bs.rank = 2;
    bs.dims[0] = 2; bs.dims[1] = 3;
    bs.left[0] = 3; bs.left[1] = 1;
    bs.right[0] = 0; bs.right[1] = 1;
    std::vector<float> bout(6);
    const uint64_t bin_ops[] = {HE_MIN, HE_MAX, HE_EQ, HE_NE, HE_LT, HE_LE, HE_GT, HE_GE};
    for (uint64_t op : bin_ops) {
        bs.op = op;
        launch({1, 1, 1}, {8, 1, 1}, [&] {
            heme::ext_binary_simple_kernel(bs, ba, bb, bout.data());
        });
        for (uint64_t i = 0; i < 6; ++i) {
            const float expected = heme::apply_binary(op, ba[i], bb[i % 3]);
            if (std::isnan(expected)) assert(std::isnan(bout[i]));
            else assert(bout[i] == expected);
        }
    }
    const float pa[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    const float pb[2] = {3.0f, 0.0f};
    HemeSpec ps{};
    ps.op = HE_POW;
    ps.count = 4;
    ps.rank = 2;
    ps.dims[0] = 2; ps.dims[1] = 2;
    ps.left[0] = 2; ps.left[1] = 1;
    ps.right[0] = 0; ps.right[1] = 1;
    std::vector<float> pout(4);
    launch({1, 1, 1}, {8, 1, 1}, [&] { heme::pow_map_kernel(ps, pa, pb, pout.data()); });
    close(pout[0], 8.0f);
    close(pout[1], 1.0f);
    close(pout[2], 64.0f);
    close(pout[3], 1.0f);

    // FP16 / BF16 conversion kernels.
    const float cast_in[8] = {0.0f, -0.0f, 1.5f, -3.25f, 1e-6f, 65504.0f, INFINITY, NAN};
    uint16_t f16_out[8]{}, bf16_out[8]{};
    launch({1, 1, 1}, {8, 1, 1}, [&] {
        heme::f32_to_f16_kernel(8, cast_in, f16_out);
        heme::f32_to_bf16_kernel(8, cast_in, bf16_out);
    });
    assert(heme::f16_to_f32(f16_out[2]) == 1.5f);
    assert(heme::f16_to_f32(f16_out[3]) == -3.25f);
    assert(std::isinf(heme::f16_to_f32(f16_out[6])));
    assert(std::isnan(heme::f16_to_f32(f16_out[7])));
    assert(heme::bf16_to_f32(bf16_out[2]) == 1.5f);
    assert(heme::bf16_to_f32(bf16_out[3]) == -3.25f);
    assert(std::isinf(heme::bf16_to_f32(bf16_out[6])));
    assert(std::isnan(heme::bf16_to_f32(bf16_out[7])));
}

void exercise_asymmetric_dilated_windows() {
    for (uint64_t C : {uint64_t(3), uint64_t(8)}) {
        constexpr uint64_t B = 2, H = 6, W = 7, kh = 2, kw = 3;
        constexpr uint64_t sh = 2, sw = 1, ph = 1, pw = 2, dh = 2, dw = 2;
        const uint64_t eff_kh = (kh - 1) * dh + 1;
        const uint64_t eff_kw = (kw - 1) * dw + 1;
        const uint64_t out_r = (H + 2 * ph - eff_kh) / sh + 1;
        const uint64_t out_c = (W + 2 * pw - eff_kw) / sw + 1;
        std::vector<float> img(B * H * W * C);
        std::vector<float> patches(B * out_r * out_c * kh * kw * C, -1.0f);
        std::vector<float> folded(B * H * W * C, -1.0f);
        for (uint64_t i = 0; i < img.size(); ++i) img[i] = float(int(i % 19) - 9) * 0.25f;

        launch({1, unsigned(out_r), unsigned(B)}, {4, 4, 1}, [&] {
            heme::unfold_general_kernel(B, H, W, C, out_r, out_c, kh, kw, sh, sw, ph, pw, dh, dw,
                                        img.data(), patches.data());
        });
        HemeSpec su{};
        su.op = HE_UNFOLD;
        su.count = patches.size();
        su.rank = 4;
        su.dims[0] = B; su.dims[1] = H; su.dims[2] = W; su.dims[3] = C;
        su.rows = out_r; su.cols = out_c;
        su.left[0] = kh; su.left[1] = kw; su.left[2] = sh; su.left[3] = ph;
        su.left[4] = sw; su.left[5] = pw; su.left[6] = dh; su.left[7] = dw;
        for (uint64_t i = 0; i < patches.size(); ++i) {
            close(patches[i], heme::window_value(su, i, img.data()));
        }

        std::vector<float> grad_p(patches.size());
        for (uint64_t i = 0; i < grad_p.size(); ++i) grad_p[i] = float(int(i % 13) - 6) * 0.1f;
        launch({1, unsigned(H), unsigned(B)}, {4, 4, 1}, [&] {
            heme::fold_general_kernel(B, H, W, C, out_r, out_c, kh, kw, sh, sw, ph, pw, dh, dw,
                                      grad_p.data(), folded.data());
        });
        // Adjoint dot-product check: <unfold(img), grad_p> == <img, fold(grad_p)>.
        double lhs = 0.0, rhs = 0.0;
        for (size_t i = 0; i < patches.size(); ++i) lhs += double(patches[i]) * grad_p[i];
        for (size_t i = 0; i < img.size(); ++i) rhs += double(img[i]) * folded[i];
        close(static_cast<float>(lhs), static_cast<float>(rhs), 1e-4f);
    }
}

void exercise_extended_reductions() {
    constexpr uint64_t outer = 2, cols = 9, inner = 3;
    const uint64_t rows = outer * inner;
    std::vector<float> x(rows * cols);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 7) % 11) - 5) * 0.5f;
    // Introduce deliberate ties for argmax/argmin and a NaN in one row for min/max propagation.
    x[0] = 2.5f;
    x[0 + 4 * inner] = 2.5f;
    std::vector<float> x_nan = x;
    x_nan[1 + 3 * inner] = NAN;

    std::vector<float> rmax(rows), rmin(rows), rprod(rows), ramax(rows), ramin(rows);
    std::vector<float> rmax_nan(rows), rmin_nan(rows);
    launch({2, 1, 1}, {32, 1, 1}, [&] {
        HemeSpec s{};
        s.count = rows;
        s.cols = cols;
        s.inner = inner;
        s.op = HE_REDUCE_MAX; heme::reduce_minmax_kernel(s, x.data(), rmax.data());
        s.op = HE_REDUCE_MIN; heme::reduce_minmax_kernel(s, x.data(), rmin.data());
        s.op = HE_REDUCE_PROD; heme::reduce_prod_kernel(s, x.data(), rprod.data());
        s.op = HE_ARGMAX; heme::reduce_arg_kernel(s, x.data(), ramax.data());
        s.op = HE_ARGMIN; heme::reduce_arg_kernel(s, x.data(), ramin.data());
        s.op = HE_REDUCE_MAX; heme::reduce_minmax_kernel(s, x_nan.data(), rmax_nan.data());
        s.op = HE_REDUCE_MIN; heme::reduce_minmax_kernel(s, x_nan.data(), rmin_nan.data());
    });
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t start = (r / inner) * cols * inner + r % inner;
        float mx = x[start], mn = x[start];
        double prod = 1.0;
        uint64_t amx = 0, amn = 0;
        for (uint64_t j = 0; j < cols; ++j) {
            const float v = x[start + j * inner];
            prod *= v;
            if (v > mx) { mx = v; amx = j; }
            if (v < mn) { mn = v; amn = j; }
        }
        close(rmax[r], mx);
        close(rmin[r], mn);
        close(rprod[r], static_cast<float>(prod));
        assert(ramax[r] == static_cast<float>(amx));
        assert(ramin[r] == static_cast<float>(amn));
    }
    assert(std::isnan(rmax_nan[1]) && std::isnan(rmin_nan[1]));
    assert(!std::isnan(rmax_nan[0]) && !std::isnan(rmin_nan[0]));

    // Regression: parallel argmax/argmin strict total order with NaN (matching CPU sequential).
    const float arg_nan_cases[4 * 4] = {
        5.0f, 1.0f, NAN, 10.0f,   // NaN after index 0 ignored -> argmax=3, argmin=1
        NAN, 1.0f, 10.0f, -5.0f,  // NaN at index 0 sticks -> argmax=0, argmin=0
        1.0f, NAN, 10.0f, 10.0f,  // NaN ignored + tie -> argmax=2, argmin=0
        NAN, NAN, NAN, NAN        // all NaN -> argmax=0, argmin=0
    };
    std::vector<float> amax_nan(4, -1.0f), amin_nan(4, -1.0f);
    launch({4, 1, 1}, {32, 1, 1}, [&] {
        HemeSpec s{};
        s.count = 4;
        s.cols = 4;
        s.inner = 1;
        s.op = HE_ARGMAX; heme::reduce_arg_kernel(s, arg_nan_cases, amax_nan.data());
        s.op = HE_ARGMIN; heme::reduce_arg_kernel(s, arg_nan_cases, amin_nan.data());
    });
    assert(amax_nan[0] == 3.0f && amin_nan[0] == 1.0f);
    assert(amax_nan[1] == 0.0f && amin_nan[1] == 0.0f);
    assert(amax_nan[2] == 2.0f && amin_nan[2] == 0.0f);
    assert(amax_nan[3] == 0.0f && amin_nan[3] == 0.0f);
}

void exercise_indexing_and_structural() {
    // Select
    const float cond[6] = {1.0f, 0.0f, -2.0f, 0.0f, NAN, 1.0f};
    const float sa[6] = {10, 20, 30, 40, 50, 60};
    const float sb[6] = {-1, -2, -3, -4, -5, -6};
    std::vector<float> sout(6);
    launch({1, 1, 1}, {8, 1, 1}, [&] { heme::select_kernel(6, cond, sa, sb, sout.data()); });
    assert(sout[0] == 10 && sout[1] == -2 && sout[2] == 30 &&
           sout[3] == -4 && sout[4] == 50 && sout[5] == 60);

    // Slice (outer=2, src_axis=5, start=1, len=2, stride=2, inner=2)
    std::vector<float> sl_in(2 * 5 * 2), sl_out(2 * 2 * 2);
    for (size_t i = 0; i < sl_in.size(); ++i) sl_in[i] = float(i);
    launch({1, 1, 1}, {8, 1, 1}, [&] {
        heme::slice_kernel(2, 5, 1, 2, 2, 2, sl_in.data(), sl_out.data());
    });
    assert(sl_out[0] == 2 && sl_out[1] == 3 && sl_out[2] == 6 && sl_out[3] == 7);
    assert(sl_out[4] == 12 && sl_out[5] == 13 && sl_out[6] == 16 && sl_out[7] == 17);

    // Concat (outer=2, a_axis=2, b_axis=3, inner=2)
    std::vector<float> ca(2 * 2 * 2, 1.0f), cb(2 * 3 * 2, 2.0f), cout(2 * 5 * 2);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::concat_kernel(2, 2, 3, 2, ca.data(), cb.data(), cout.data());
    });
    for (uint64_t o = 0; o < 2; ++o)
        for (uint64_t j = 0; j < 5; ++j)
            for (uint64_t k = 0; k < 2; ++k)
                assert(cout[(o * 5 + j) * 2 + k] == (j < 2 ? 1.0f : 2.0f));

    // Pad: Constant, Reflect, Replicate (outer=1, src_axis=3, before=2, after=1, inner=1)
    const float pin[3] = {10.0f, 20.0f, 30.0f};
    std::vector<float> pc(6), pref(6), prep(6);
    const uint32_t fill_bits = heme::float_to_bits(-7.0f);
    launch({1, 1, 1}, {8, 1, 1}, [&] {
        heme::pad_kernel(1, 3, 2, 1, HE_PAD_CONSTANT, fill_bits, 1, pin, pc.data());
        heme::pad_kernel(1, 3, 2, 1, HE_PAD_REFLECT, 0, 1, pin, pref.data());
        heme::pad_kernel(1, 3, 2, 1, HE_PAD_REPLICATE, 0, 1, pin, prep.data());
    });
    assert(pc[0] == -7 && pc[1] == -7 && pc[2] == 10 && pc[3] == 20 && pc[4] == 30 && pc[5] == -7);
    assert(pref[0] == 30 && pref[1] == 20 && pref[2] == 10 && pref[3] == 20 && pref[4] == 30 && pref[5] == 20);
    assert(prep[0] == 10 && prep[1] == 10 && prep[2] == 10 && prep[3] == 20 && prep[4] == 30 && prep[5] == 30);

    // RandUniform (deterministic SplitMix64)
    const float seed = 42.0f, counter = 3.0f;
    std::vector<float> rng_out(64);
    launch({2, 1, 1}, {16, 1, 1}, [&] {
        heme::rand_uniform_kernel(64, &seed, &counter, rng_out.data());
    });
    const uint64_t rbase = heme::rand_uniform_base(seed, counter);
    for (uint64_t i = 0; i < 64; ++i) {
        assert(rng_out[i] >= 0.0f && rng_out[i] < 1.0f);
        assert(rng_out[i] == heme::rand_uniform_value(rbase, i));
    }

    // GatherAxis & ScatterAdd (with colliding indices AND out-of-bounds indices safety!)
    const float gsrc[2 * 4 * 2] = {
        0, 1, 2, 3, 4, 5, 6, 7,
        10, 11, 12, 13, 14, 15, 16, 17
    };
    const float gidx[2 * 3 * 2] = {
        3, 0, -1, 2, 4, 1,
        1, 1, 2, 0, 1, NAN
    };
    std::vector<float> gout(2 * 3 * 2, -9.0f);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::gather_axis_kernel(2, 4, 3, 2, gsrc, gidx, gout.data());
    });
    assert(gout[0] == 6 && gout[1] == 1 && gout[2] == 0 && gout[3] == 5 && gout[4] == 0 && gout[5] == 3);
    assert(gout[6] == 12 && gout[7] == 13 && gout[8] == 14 && gout[9] == 11 && gout[10] == 12 && gout[11] == 0);

    std::vector<float> sc_out(2 * 4 * 2, 1.0f);
    const float sc_src[2 * 3 * 2] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::scatter_add_kernel(2, 4, 3, 2, gidx, sc_src, sc_out.data());
    });
    close(sc_out[0 * 2 + 1], 1.0f + 2.0f);
    close(sc_out[3 * 2 + 0], 1.0f + 1.0f);
    close(sc_out[2 * 2 + 1], 1.0f + 4.0f);
    close(sc_out[1 * 2 + 1], 1.0f + 6.0f);
    // Batch 1, idx 1, k=0 receives both 7 and 11 concurrently!
    close(sc_out[(1 * 4 + 1) * 2 + 0], 1.0f + 7.0f + 11.0f);
    close(sc_out[(1 * 4 + 1) * 2 + 1], 1.0f + 8.0f);

    // IndexSelect & IndexAdd (with duplicate & OOB indices)
    const float iidx[4] = {2.0f, 0.0f, 2.0f, -5.0f};
    std::vector<float> isel_out(2 * 4 * 2, -1.0f);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::index_select_kernel(2, 4, 4, 2, gsrc, iidx, isel_out.data());
    });
    assert(isel_out[0] == 4 && isel_out[1] == 5 && isel_out[2] == 0 && isel_out[3] == 1);
    assert(isel_out[4] == 4 && isel_out[5] == 5 && isel_out[6] == 0 && isel_out[7] == 0);

    std::vector<float> iadd_out(2 * 4 * 2, 0.0f);
    std::vector<float> iadd_src(2 * 4 * 2, 1.5f);
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::index_add_kernel(2, 4, 4, 2, iidx, iadd_src.data(), iadd_out.data());
    });
    close(iadd_out[2 * 2 + 0], 3.0f);
    close(iadd_out[0 * 2 + 0], 1.5f);
    close(iadd_out[1 * 2 + 0], 0.0f);

    // TopKIndices (largest & smallest, ties break to smaller index, NaN goes last)
    const float tk_in[2 * 5] = {
        3.0f, 5.0f, 5.0f, NAN, 1.0f,
        -2.0f, 4.0f, -2.0f, 0.0f, 4.0f
    };
    std::vector<float> tk_hi(2 * 4), tk_lo(2 * 3);
    launch({1, 1, 1}, {8, 1, 1}, [&] {
        heme::topk_indices_kernel(2, 5, 4, 1, true, tk_in, tk_hi.data());
        heme::topk_indices_kernel(2, 5, 3, 1, false, tk_in, tk_lo.data());
    });
    // Row 0 largest: 5(idx 1), 5(idx 2), 3(idx 0), 1(idx 4) (NaN at idx 3 comes last)
    assert(tk_hi[0] == 1 && tk_hi[1] == 2 && tk_hi[2] == 0 && tk_hi[3] == 4);
    // Row 1 smallest: -2(idx 0), -2(idx 2), 0(idx 3)
    assert(tk_lo[3] == 0 && tk_lo[4] == 2 && tk_lo[5] == 3);
}

void exercise_buffer_pool() {
    struct MockSlot { HemeSpec spec; float *data = nullptr; };
    struct MockUpdate { uint64_t target; uint64_t source; };
    // Build a 10-step chain: 0=leaf(w), 1=leaf(x), 2..8=chain of intermediates, 9=update_src(w_new)
    std::vector<MockSlot> slots(10);
    slots[0].spec.op = HE_LEAF; slots[0].spec.count = 1024;
    slots[1].spec.op = HE_LEAF; slots[1].spec.count = 1024;
    for (uint64_t i = 2; i < 9; ++i) {
        slots[i].spec.op = HE_RELU;
        slots[i].spec.a = i - 1;
        slots[i].spec.count = 1024;
    }
    slots[9].spec.op = HE_SUB;
    slots[9].spec.a = 0;
    slots[9].spec.b = 8;
    slots[9].spec.count = 1024;
    MockUpdate upd{0, 9};

    const heme::PoolPlan plan = heme::plan_buffer_pool(slots.data(), slots.size(), &upd, 1);
    assert(plan.dedicated[0] == 1 && plan.dedicated[1] == 1 && plan.dedicated[9] == 1);
    for (uint64_t i = 2; i < 9; ++i) {
        assert(plan.dedicated[i] == 0);
        assert(plan.offsets[i] != heme::PoolPlan::no_offset);
        assert((plan.offsets[i] % heme::PoolPlan::align_floats) == 0);
    }
    // 7 intermediates of 1024 floats each (7168 logical floats) reuse into just 2*1024 = 2048 floats!
    assert(plan.logical_floats == 7 * 1024);
    assert(plan.arena_floats == 2 * 1024);
    // Adjacent steps must NEVER alias the same arena slice!
    for (uint64_t i = 3; i < 9; ++i) {
        assert(plan.offsets[i] != plan.offsets[i - 1]);
    }

    // Explicit objective pinning keeps non-sink loss slots dedicated even when consumed by backward.
    const heme::PoolPlan pinned = heme::plan_buffer_pool(slots.data(), slots.size(), &upd, 1, 3);
    assert(pinned.dedicated[3] == 1);
    assert(pinned.offsets[3] == heme::PoolPlan::no_offset);
    assert(pinned.logical_floats == 6 * 1024);
}

template <unsigned Dh, bool Interleaved>
void check_flash_attn_fwd_bwd(uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
                              bool causal, bool pass_saved_lse) {
    const size_t q_n = size_t(B) * Hq * Tq * Dh;
    const size_t kv_n = size_t(B) * Hkv * Tk * Dh;
    std::vector<float> Q(q_n), K(kv_n), V(kv_n), O(q_n, 0.0f), dO(q_n);
    std::vector<float> LSE(size_t(B) * Hq * Tq, 0.0f);
    std::vector<float> LSE_tmp(size_t(B) * Hq * Tq, 0.0f);
    std::vector<float> D_tmp(size_t(B) * Hq * Tq, 0.0f);
    std::vector<float> dQ(q_n, -9.0f), dK(kv_n, -9.0f), dV(kv_n, -9.0f);
    for (size_t i = 0; i < q_n; ++i) {
        Q[i] = float(int((i * 5) % 13) - 6) * 0.12f;
        dO[i] = float(int((i * 11) % 15) - 7) * 0.1f;
    }
    for (size_t i = 0; i < kv_n; ++i) {
        K[i] = float(int((i * 3) % 11) - 5) * 0.12f;
        V[i] = float(int((i * 7) % 17) - 8) * 0.08f;
    }
    std::vector<float> fmask;
    const float *mask_ptr = nullptr;
    uint32_t mask_rows = 1;
    if (causal) {
        fmask.assign(size_t(Tq) * Tk, 0.0f);
        for (uint32_t r = 0; r < Tq; ++r) {
            for (uint32_t c = r + 1; c < Tk; ++c) {
                fmask[size_t(r) * Tk + c] = -std::numeric_limits<float>::infinity();
            }
        }
        mask_ptr = fmask.data();
        mask_rows = Tq;
    }
    const float fsc = 1.0f / std::sqrt(float(Dh));
    const uint32_t br = (Dh == 128) ? 8u : 16u;
    const uint32_t bc = (Dh == 128) ? 8u : 16u;

    launch({(Tq + br - 1) / br, Hq, B}, {32, 4, 1}, [&] {
        heme::flash_attn_fwd_kernel<Dh, Interleaved>(
            B, Hq, Hkv, Tq, Tk, Q.data(), K.data(), V.data(), &fsc, mask_ptr, mask_rows,
            O.data(), pass_saved_lse ? LSE.data() : nullptr);
    });
    launch({(Tq + br - 1) / br, Hq, B}, {32, 4, 1}, [&] {
        heme::flash_attn_bwd_dq_kernel<Dh, Interleaved>(
            B, Hq, Hkv, Tq, Tk, Q.data(), K.data(), V.data(), O.data(), dO.data(),
            &fsc, mask_ptr, mask_rows, pass_saved_lse ? LSE.data() : nullptr,
            dQ.data(), pass_saved_lse ? nullptr : LSE_tmp.data(), D_tmp.data());
    });
    const float *lse_ref_ptr = pass_saved_lse ? LSE.data() : LSE_tmp.data();
    launch({(Tk + bc - 1) / bc, Hkv, B}, {32, 4, 1}, [&] {
        heme::flash_attn_bwd_dkv_kernel<Dh, Interleaved>(
            B, Hq, Hkv, Tq, Tk, Q.data(), K.data(), V.data(), dO.data(),
            lse_ref_ptr, D_tmp.data(), &fsc, mask_ptr, mask_rows, dK.data(), dV.data());
    });

    auto q_idx = [&](uint32_t b, uint32_t h, uint32_t t, uint32_t d) {
        return Interleaved ? ((size_t(b) * Tq + t) * Hq + h) * Dh + d
                           : ((size_t(b) * Hq + h) * Tq + t) * Dh + d;
    };
    auto kv_idx = [&](uint32_t b, uint32_t h, uint32_t t, uint32_t d) {
        return Interleaved ? ((size_t(b) * Tk + t) * Hkv + h) * Dh + d
                           : ((size_t(b) * Hkv + h) * Tk + t) * Dh + d;
    };

    const uint32_t group = Hq / Hkv;
    std::vector<double> ref_dQ(q_n, 0.0), ref_dK(kv_n, 0.0), ref_dV(kv_n, 0.0);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t hkv = h / group;
            for (uint32_t tq = 0; tq < Tq; ++tq) {
                std::vector<double> scores(Tk, -1e300);
                double mx = -1e300;
                for (uint32_t tk = 0; tk < Tk; ++tk) {
                    if (causal && tk > tq) continue;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < Dh; ++d) {
                        dot += double(Q[q_idx(b, h, tq, d)]) * double(K[kv_idx(b, hkv, tk, d)]);
                    }
                    scores[tk] = dot * double(fsc);
                    if (scores[tk] > mx) mx = scores[tk];
                }
                double sum = 0.0;
                std::vector<double> probs(Tk, 0.0);
                for (uint32_t tk = 0; tk < Tk; ++tk) {
                    if (causal && tk > tq) continue;
                    probs[tk] = std::exp(scores[tk] - mx);
                    sum += probs[tk];
                }
                for (uint32_t tk = 0; tk < Tk; ++tk) probs[tk] /= sum;

                std::vector<double> o_ref(Dh, 0.0);
                double Di = 0.0;
                for (uint32_t d = 0; d < Dh; ++d) {
                    for (uint32_t tk = 0; tk < Tk; ++tk) o_ref[d] += probs[tk] * double(V[kv_idx(b, hkv, tk, d)]);
                    close(O[q_idx(b, h, tq, d)], static_cast<float>(o_ref[d]), 1e-4f);
                    Di += double(dO[q_idx(b, h, tq, d)]) * o_ref[d];
                }

                for (uint32_t tk = 0; tk < Tk; ++tk) {
                    double dp = 0.0;
                    for (uint32_t d = 0; d < Dh; ++d) {
                        dp += double(dO[q_idx(b, h, tq, d)]) * double(V[kv_idx(b, hkv, tk, d)]);
                        ref_dV[kv_idx(b, hkv, tk, d)] += probs[tk] * double(dO[q_idx(b, h, tq, d)]);
                    }
                    const double ds = probs[tk] * (dp - Di) * double(fsc);
                    for (uint32_t d = 0; d < Dh; ++d) {
                        ref_dQ[q_idx(b, h, tq, d)] += ds * double(K[kv_idx(b, hkv, tk, d)]);
                        ref_dK[kv_idx(b, hkv, tk, d)] += ds * double(Q[q_idx(b, h, tq, d)]);
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < q_n; ++i) close(dQ[i], static_cast<float>(ref_dQ[i]), 1e-4f);
    for (size_t i = 0; i < kv_n; ++i) {
        close(dK[i], static_cast<float>(ref_dK[i]), 1e-4f);
        close(dV[i], static_cast<float>(ref_dV[i]), 1e-4f);
    }
}

void exercise_flash_attn_upgrades() {
    // Dh=32 GQA (Hq=4, Hkv=2), causal, non-interleaved, saved LSE.
    check_flash_attn_fwd_bwd<32, false>(1, 4, 2, 18, 18, true, true);
    // Dh=64 GQA (Hq=4, Hkv=2), non-causal, interleaved, recomputed LSE (lse_in=nullptr).
    check_flash_attn_fwd_bwd<64, true>(1, 4, 2, 10, 14, false, false);
    // Dh=128 sub-tiled (Hq=2, Hkv=1 MQA), causal, both layouts, saved & recomputed LSE.
    check_flash_attn_fwd_bwd<128, false>(1, 2, 1, 10, 10, true, true);
    check_flash_attn_fwd_bwd<128, true>(1, 2, 1, 9, 11, false, false);

    // Regression: NaN in attention mask must propagate (never treated as -inf or tile-skipped).
    {
        constexpr uint32_t B = 1, Hq = 1, Hkv = 1, Tq = 4, Tk = 4, Dh = 32;
        std::vector<float> Q(Tq * Dh, 0.25f), K(Tk * Dh, 0.25f), V(Tk * Dh, 0.5f);
        std::vector<float> dO(Tq * Dh, 1.0f), O(Tq * Dh, 0.0f), LSE(Tq, 0.0f), D_tmp(Tq, 0.0f);
        std::vector<float> dQ(Tq * Dh, 0.0f), dK(Tk * Dh, 0.0f), dV(Tk * Dh, 0.0f);
        // Row 0: finite + NaN; Row 1: all finite; Row 2: NaN + -inf only (tests tile skip + m_new == -inf);
        // Row 3: all finite.
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> mask = {
            0.0f, NAN,  0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            ninf, NAN,  ninf, ninf,
            0.0f, 0.0f, 0.0f, 0.0f
        };
        const float fsc = 1.0f / std::sqrt(float(Dh));
        launch({1, 1, 1}, {32, 4, 1}, [&] {
            heme::flash_attn_fwd_kernel<Dh, false>(
                B, Hq, Hkv, Tq, Tk, Q.data(), K.data(), V.data(), &fsc, mask.data(), Tq,
                O.data(), LSE.data());
        });
        assert(std::isnan(O[0 * Dh]) && std::isnan(LSE[0]));
        assert(std::isfinite(O[1 * Dh]) && std::isfinite(LSE[1]));
        assert(std::isnan(O[2 * Dh]) && std::isnan(LSE[2]));
        assert(std::isfinite(O[3 * Dh]) && std::isfinite(LSE[3]));

        launch({1, 1, 1}, {32, 4, 1}, [&] {
            heme::flash_attn_bwd_dq_kernel<Dh, false>(
                B, Hq, Hkv, Tq, Tk, Q.data(), K.data(), V.data(), O.data(), dO.data(),
                &fsc, mask.data(), Tq, LSE.data(), dQ.data(), nullptr, D_tmp.data());
            heme::flash_attn_bwd_dkv_kernel<Dh, false>(
                B, Hq, Hkv, Tq, Tk, Q.data(), K.data(), V.data(), dO.data(),
                LSE.data(), D_tmp.data(), &fsc, mask.data(), Tq, dK.data(), dV.data());
        });
        assert(std::isnan(dQ[0 * Dh]));
        assert(std::isfinite(dQ[1 * Dh]));
        assert(std::isnan(dQ[2 * Dh]));
        assert(std::isfinite(dQ[3 * Dh]));
        assert(std::isnan(dK[1 * Dh]) && std::isnan(dV[1 * Dh]));
    }
}

void exercise_implicit_gemm_conv2d() {
    constexpr uint64_t B = 2, H = 5, W = 6, C_in = 3, C_out = 5;
    constexpr uint64_t kh = 2, kw = 3, sh = 1, sw = 2, ph = 1, pw = 1, dh = 2, dw = 1;
    const uint64_t eff_kh = (kh - 1) * dh + 1;
    const uint64_t eff_kw = (kw - 1) * dw + 1;
    const uint64_t out_h = (H + 2 * ph - eff_kh) / sh + 1;
    const uint64_t out_w = (W + 2 * pw - eff_kw) / sw + 1;
    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;

    std::vector<float> x(B * H * W * C_in), w(K * C_out), bias(C_out);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) * 0.25f;
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(int((i * 3) % 11) - 5) * 0.2f;
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = float(i) * 0.3f - 0.5f;

    std::vector<float> out_b(M * C_out, -1.0f), out_nb(M * C_out, -1.0f);
    launch({unsigned((C_out + 31) / 32), unsigned((M + 31) / 32), 1}, {16, 16, 1}, [&] {
        heme::implicit_gemm_conv2d_kernel(
            B, H, W, C_in, out_h, out_w, C_out, kh, kw, sh, sw, ph, pw, dh, dw,
            x.data(), w.data(), bias.data(), out_b.data());
        heme::implicit_gemm_conv2d_kernel(
            B, H, W, C_in, out_h, out_w, C_out, kh, kw, sh, sw, ph, pw, dh, dw,
            x.data(), w.data(), nullptr, out_nb.data());
    });

    HemeSpec su{};
    su.op = HE_UNFOLD;
    su.count = M * K;
    su.rank = 4;
    su.dims[0] = B; su.dims[1] = H; su.dims[2] = W; su.dims[3] = C_in;
    su.rows = out_h; su.cols = out_w;
    su.left[0] = kh; su.left[1] = kw; su.left[2] = sh; su.left[3] = ph;
    su.left[4] = sw; su.left[5] = pw; su.left[6] = dh; su.left[7] = dw;

    for (uint64_t m = 0; m < M; ++m) {
        for (uint64_t oc = 0; oc < C_out; ++oc) {
            double acc = 0.0;
            for (uint64_t k = 0; k < K; ++k) {
                acc += double(heme::window_value(su, m * K + k, x.data())) * double(w[k * C_out + oc]);
            }
            close(out_nb[m * C_out + oc], static_cast<float>(acc), 1e-4f);
            close(out_b[m * C_out + oc], static_cast<float>(acc + bias[oc]), 1e-4f);
        }
    }
}

void exercise_rmsnorm_and_bias_act() {
    // RMSNorm warp (cols=16) and block (cols=32) forward + backward.
    constexpr uint64_t rows = 5, cols = 16, quads = cols / 4;
    alignas(16) float x[rows * cols], sc[cols], dy[rows * cols];
    alignas(16) float sq[rows * cols], norm[rows * cols], out[rows * cols], dx[rows * cols];
    alignas(16) float dsc[cols]{};
    float msq[rows]{}, stab[rows]{}, inv_r[rows]{};
    for (uint64_t i = 0; i < rows * cols; ++i) {
        x[i] = float(int(i % 17) - 8) * 0.25f;
        dy[i] = float(int((i * 5) % 13) - 6) * 0.15f;
    }
    for (uint64_t c = 0; c < cols; ++c) sc[c] = 0.75f + float(c) * 0.05f;
    const float eps = 1e-5f;

    launch({2, 1, 1}, {32, 4, 1}, [&] {
        heme::rmsnorm_full_vec4_warp_kernel<1>(
            rows, quads, x, &eps, sc, sq, msq, stab, inv_r, norm, out);
        heme::rmsnorm_bwd_dx_warp_kernel<1>(rows, quads, dy, norm, inv_r, sc, dx);
    });
    launch({1, 1, 1}, {4, 4, 1}, [&] {
        heme::layernorm_bwd_dgb_kernel(rows, quads, dy, norm, dsc, nullptr);
    });

    alignas(16) float bout[rows * cols], bdx[rows * cols];
    launch({rows, 1, 1}, {32, 1, 1}, [&] {
        heme::rmsnorm_full_vec4_block_kernel<1>(
            rows, quads, x, &eps, sc, nullptr, nullptr, nullptr, nullptr, nullptr, bout);
        heme::rmsnorm_bwd_dx_block_kernel<1>(rows, quads, dy, norm, inv_r, sc, bdx);
    });

    std::vector<double> ref_dsc(cols, 0.0);
    for (uint64_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint64_t c = 0; c < cols; ++c) ss += double(x[r * cols + c]) * double(x[r * cols + c]);
        const double mean_sq = ss / double(cols);
        const double ir = 1.0 / std::sqrt(mean_sq + double(eps));
        close(msq[r], static_cast<float>(mean_sq));
        close(stab[r], static_cast<float>(mean_sq + eps));
        close(inv_r[r], static_cast<float>(ir));
        double dot = 0.0;
        for (uint64_t c = 0; c < cols; ++c) {
            const double nv = double(x[r * cols + c]) * ir;
            close(norm[r * cols + c], static_cast<float>(nv));
            close(out[r * cols + c], static_cast<float>(nv * sc[c]));
            close(bout[r * cols + c], static_cast<float>(nv * sc[c]));
            dot += double(dy[r * cols + c]) * double(sc[c]) * nv;
            ref_dsc[c] += double(dy[r * cols + c]) * nv;
        }
        const double m2 = dot / double(cols);
        for (uint64_t c = 0; c < cols; ++c) {
            const double nv = double(x[r * cols + c]) * ir;
            const double ref_dx = (double(dy[r * cols + c]) * double(sc[c]) - nv * m2) * ir;
            close(dx[r * cols + c], static_cast<float>(ref_dx), 1e-4f);
            close(bdx[r * cols + c], static_cast<float>(ref_dx), 1e-4f);
        }
    }
    for (uint64_t c = 0; c < cols; ++c) close(dsc[c], static_cast<float>(ref_dsc[c]), 1e-4f);

    // Fused bias + GELU and bias + SiLU.
    alignas(16) float bias_out[rows * cols], gelu_out[rows * cols], silu_out[rows * cols];
    launch({1, 2, 1}, {4, 4, 1}, [&] {
        heme::bias_gelu_vec4_kernel(rows, quads, x, sc, bias_out, gelu_out);
        heme::bias_silu_vec4_kernel(rows, quads, x, sc, nullptr, silu_out);
    });
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
            const float v = x[r * cols + c] + sc[c];
            close(bias_out[r * cols + c], v);
            close(gelu_out[r * cols + c], heme::apply_unary(HE_GELU, v));
            close(silu_out[r * cols + c], heme::apply_unary(HE_SILU, v));
        }
    }
}

void exercise_new_optimizers() {
    constexpr uint64_t n = 13;
    float g[n], m[n], v[n], vm[n], w[n], ga[n], mom[n];
    float m_out[n], v_out[n], vm_out[n], w_out[n], ga_out[n], mom_out[n];
    for (uint64_t i = 0; i < n; ++i) {
        g[i] = float(int(i) - 6) * 0.2f;
        m[i] = float(i) * 0.03f;
        v[i] = float(i + 1) * 0.04f;
        vm[i] = float(i + 1) * 0.05f;
        w[i] = float(i) * 0.25f - 1.5f;
        ga[i] = float(int(i) - 5) * 0.02f;
        mom[i] = float(i) * 0.01f;
    }
    const float b1 = 0.9f, a1 = 0.1f, b2 = 0.999f, a2 = 0.001f;
    const float c1 = 0.19f, c2 = 0.001999f, eps = 1e-8f, lr = 0.01f, wd = 0.05f;
    const float alpha = 0.99f, oma = 0.01f, mom_c = 0.5f;
    int flag = 0;

    // AMSGrad with weight decay.
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::amsgrad_step_kernel(n, g, m, v, vm, w, m_out, v_out, vm_out, w_out,
                                  &a1, &a2, &b1, &b2, &c1, &c2, &eps, &lr, &wd, 15u, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float mn = m[i] * b1 + g[i] * a1;
        const float vn = v[i] * b2 + g[i] * g[i] * a2;
        const float vmn = std::fmax(vm[i], vn);
        const float wn = w[i] - ((mn / c1) / (std::sqrt(vmn / c2) + eps) + w[i] * wd) * lr;
        close(m_out[i], mn);
        close(v_out[i], vn);
        close(vm_out[i], vmn);
        close(w_out[i], wn);
    }

    // Lion with weight decay.
    const float lb1 = 0.9f, la1 = 0.1f, lb2 = 0.99f, la2 = 0.01f;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::lion_step_kernel(n, g, m, w, m_out, w_out,
                               &lb1, &la1, &lb2, &la2, &lr, &wd, true, true, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float interp = m[i] * lb1 + g[i] * la1;
        const float dir = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : 0.0f);
        close(m_out[i], m[i] * lb2 + g[i] * la2);
        close(w_out[i], w[i] - (dir + w[i] * wd) * lr);
    }

    // Adagrad with weight decay.
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::adagrad_step_kernel(n, g, v, w, v_out, w_out, &eps, &lr, &wd, true, true, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float an = v[i] + g[i] * g[i];
        close(v_out[i], an);
        close(w_out[i], w[i] - (g[i] / (std::sqrt(an) + eps) + w[i] * wd) * lr);
    }

    // RMSprop centered + momentum + weight decay (both 0.0 and non-zero variance floor).
    const float vfloor_zero = 0.0f;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::rmsprop_step_kernel(n, g, v, ga, mom, w, v_out, ga_out, mom_out, w_out,
                                  &alpha, &oma, &vfloor_zero, &eps, &mom_c, &lr, &wd, 15u, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float sqn = v[i] * alpha + g[i] * g[i] * oma;
        const float gan = ga[i] * alpha + g[i] * oma;
        const float var = std::fmax(sqn - gan * gan, 0.0f);
        const float sd = g[i] / (std::sqrt(var) + eps);
        const float mn = mom[i] * mom_c + sd;
        close(v_out[i], sqn);
        close(ga_out[i], gan);
        close(mom_out[i], mn);
        close(w_out[i], w[i] - (mn + w[i] * wd) * lr);
    }

    const float vfloor_nonzero = 0.5f;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::rmsprop_step_kernel(n, g, v, ga, mom, w, v_out, ga_out, mom_out, w_out,
                                  &alpha, &oma, &vfloor_nonzero, &eps, &mom_c, &lr, &wd, 15u, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float sqn = v[i] * alpha + g[i] * g[i] * oma;
        const float gan = ga[i] * alpha + g[i] * oma;
        const float var = std::fmax(sqn - gan * gan, vfloor_nonzero);
        const float sd = g[i] / (std::sqrt(var) + eps);
        const float mn = mom[i] * mom_c + sd;
        close(w_out[i], w[i] - (mn + w[i] * wd) * lr);
    }

    // NaN detection on Lion.
    g[3] = NAN;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::lion_step_kernel(n, g, m, w, m_out, w_out,
                               &lb1, &la1, &lb2, &la2, &lr, nullptr, true, true, &flag);
    });
    assert(flag == 1);
}

} // namespace

int main() {
    exercise_rows(1, 32, true);
    exercise_rows(heme::block_size - 1, 64, false);
    exercise_rows(heme::block_size * 2 + 7, 128, false);
    exercise_rows(heme::block_size * 2 + 7, heme::block_size, false);
    exercise_two_stage_and_strided();
    exercise_softmax_vec4();
    exercise_flat_and_broadcast();
    exercise_transpose_permute_windows();
    exercise_fused_layers();
    exercise_mlp2_train();
    exercise_fused_optimizers();
    exercise_extended_elementwise_and_casts();
    exercise_asymmetric_dilated_windows();
    exercise_extended_reductions();
    exercise_indexing_and_structural();
    exercise_buffer_pool();
    exercise_flash_attn_upgrades();
    exercise_implicit_gemm_conv2d();
    exercise_rmsnorm_and_bias_act();
    exercise_new_optimizers();
    std::puts("Passed synchronized host tests of CUDA kernel bodies.");
}
