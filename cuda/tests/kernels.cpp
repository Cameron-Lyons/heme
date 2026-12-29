// Run the actual CUDA kernel bodies on the host with synchronized C++20
// threads so block reductions, vector paths, tiled transposes, fused kernels,
// custom SGEMM, spatial kernels and boundary checks are verified without a GPU.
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
} // namespace

#define __global__
#define __device__
#define __shared__ static
#define __syncthreads() barrier->arrive_and_wait()
#define CUDART_INF_F INFINITY
#include "../native/kernels.cuh"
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

void exercise_rows(uint64_t width, unsigned threads) {
    constexpr uint64_t rows = 6, inner = 3;
    const uint64_t n = rows * width;
    std::vector<float> input(n), squares(n), sums(rows), means(rows), logs(n), logs_reg(n), exps_reg(n);
    for (uint64_t i = 0; i < n; ++i) input[i] = float(int(i % 19) - 9) * 0.25f;
    std::vector<float> bad = input;
    bad.back() = -INFINITY;
    int valid_flag = 0, invalid_flag = 0;

    launch({1, 1, 1}, {threads, 1, 1}, [&] {
        HemeSpec s{};
        s.op = HE_SQUARE;
        s.count = n;
        heme::map_kernel(s, input.data(), nullptr, squares.data());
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
        heme::finite_kernel(input.data(), n, &valid_flag);
        heme::finite_kernel(bad.data(), n, &invalid_flag);
    });

    assert(valid_flag == 0 && invalid_flag == 1);
    for (uint64_t i = 0; i < n; ++i) assert(squares[i] == input[i] * input[i]);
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
    alignas(16) float vx[outer * cols_s * vinner], vout[outer * vinner];
    for (uint64_t i = 0; i < outer * cols_s * vinner; ++i)
        vx[i] = float(int(i % 29) - 14) * 0.25f;
    launch({1, outer, 1}, {4, 8, 1}, [&] {
        heme::reduce_strided_vec4_kernel(outer, cols_s, vquads, false, vx, vout);
    });
    for (uint64_t o = 0; o < outer; ++o)
        for (uint64_t c = 0; c < vinner; ++c) {
            double sum = 0;
            for (uint64_t j = 0; j < cols_s; ++j) sum += vx[(o * cols_s + j) * vinner + c];
            close(vout[o * vinner + c], static_cast<float>(sum));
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
        heme::softmax_plain_vec4_block_kernel<1>(2, bquads, bx, bol, boe);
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

// --- Fused layer, LayerNorm, MSE, ReLU backward, SGEMM and optimizer kernels ---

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

    // Full fused LayerNorm (warp & block variants).
    float eps = 1e-5f;
    alignas(16) float mean_o[rows], cent_o[rows * cols], sq_o[rows * cols];
    alignas(16) float var_o[rows], stab_o[rows], dev_o[rows], ln_out[rows * cols];
    launch({2, 1, 1}, {32, 4, 1}, [&] {
        heme::layernorm_full_vec4_warp_kernel<1>(
            rows, quads, ma, &eps, rb, rb,
            mean_o, cent_o, sq_o, var_o, stab_o, dev_o, norm_o, sc_o, ln_out);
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
        for (uint64_t c = 0; c < cols; ++c) {
            const float cn = ma[r * cols + c] - static_cast<float>(m);
            close(cent_o[r * cols + c], cn);
            close(ln_out[r * cols + c], (cn / sd) * rb[c] + rb[c]);
        }
    }
    launch({rows, 1, 1}, {32, 1, 1}, [&] {
        heme::layernorm_full_vec4_block_kernel<1>(
            rows, quads, ma, &eps, rb, rb,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ln_out);
    });
    for (uint64_t r = 0; r < rows; ++r) {
        double m = 0, v = 0;
        for (uint64_t c = 0; c < cols; ++c) m += ma[r * cols + c];
        m /= cols;
        for (uint64_t c = 0; c < cols; ++c) v += (ma[r * cols + c] - m) * (ma[r * cols + c] - m);
        v /= cols;
        const float sd = std::sqrt(static_cast<float>(v) + eps);
        for (uint64_t c = 0; c < cols; ++c)
            close(ln_out[r * cols + c], ((ma[r * cols + c] - static_cast<float>(m)) / sd) * rb[c] + rb[c]);
    }

    float scv = 0.5f;
    launch({1, 1, 1}, {8, 8, 1}, [&] {
        heme::scale_add_row_vec4_kernel(rows, quads, ma, &scv, rb, sc_o, f2out);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c)
            close(f2out[r * cols + c], ma[r * cols + c] * scv + rb[c]);

    // Fused ReLU backward & fused MSE fwd+bwd.
    alignas(16) float dy_in[rows * cols], mask_o[rows * cols], dx_o[rows * cols];
    for (uint64_t i = 0; i < rows * cols; ++i) dy_in[i] = float(int(i % 7) - 3) * 0.5f;
    launch({1, 1, 1}, {32, 1, 1}, [&] {
        heme::relu_bwd_kernel(rows * cols, dy_in, ma, mask_o, dx_o);
    });
    for (uint64_t i = 0; i < rows * cols; ++i) {
        const float m = ma[i] > 0.0f ? 1.0f : 0.0f;
        assert(mask_o[i] == m && dx_o[i] == dy_in[i] * m);
    }

    float seed = 1.0f, inv_n = 1.0f / float(rows * cols), loss_o = 0.0f;
    int inv_flag = 1;
    launch({1, 1, 1}, {32, 1, 1}, [&] {
        heme::mse_fwd_bwd_kernel(rows * cols, ma, dy_in, &seed, &inv_n, &loss_o, dx_o, &inv_flag);
    });
    assert(inv_flag == 0);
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
        for (uint32_t k = 0; k < In; ++k)
            for (uint32_t h = 0; h < Hid; ++h) {
                float g = 0;
                for (uint32_t r = 0; r < B; ++r) g += x[r * In + k] * dh0[r * Hid + h];
                const size_t idx = k * Hid + h;
                const float mn = mW1[idx] * b1c + g * a1;
                const float vn = vW1[idx] * b2c + g * g * a2;
                const float wn = W1[idx] - ((mn / c1) / (std::sqrt(vn / c2) + eps) + W1[idx] * wd) * lr;
                close(W1_o[idx], wn, 2e-5f);
            }
        for (uint32_t h = 0; h < Hid; ++h)
            for (uint32_t o = 0; o < Out; ++o) {
                float g = 0;
                for (uint32_t r = 0; r < B; ++r) g += h1[r * Hid + h] * dy[r * Out + o];
                const size_t idx = h * Out + o;
                const float mn = mW2[idx] * b1c + g * a1;
                const float vn = vW2[idx] * b2c + g * g * a2;
                const float wn = W2[idx] - ((mn / c1) / (std::sqrt(vn / c2) + eps) + W2[idx] * wd) * lr;
                close(W2_o[idx], wn, 2e-5f);
            }
    }
}

void exercise_fused_optimizers() {
    constexpr uint64_t an = 13;
    alignas(16) float ag[16], am[16], av[16], aw[16], am_out[16], av_out[16], aw_out[16];
    for (uint64_t i = 0; i < an; ++i) {
        ag[i] = float(int(i) - 6) * 0.1f;
        am[i] = float(i) * 0.01f;
        av[i] = float(i + 1) * 0.02f;
        aw[i] = float(i) * 0.25f - 1.0f;
    }
    float a1 = 0.1f, a2 = 0.001f, b1 = 0.9f, b2 = 0.999f, c1 = 0.1f, c2 = 0.001f;
    float eps = 1e-8f, lr = 0.01f, wd = 0.05f;
    int flag = 0;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::adam_step_kernel(an, ag, am, av, aw, am_out, av_out, aw_out,
                               &a1, &a2, &b1, &b2, &c1, &c2, &eps, &lr, &wd,
                               true, true, true, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < an; ++i) {
        const float mn = am[i] * b1 + ag[i] * a1;
        const float vn = av[i] * b2 + (ag[i] * ag[i]) * a2;
        const float wn = aw[i] - ((mn / c1) / (std::sqrt(vn / c2) + eps) + aw[i] * wd) * lr;
        close(am_out[i], mn);
        close(av_out[i], vn);
        close(aw_out[i], wn);
    }

    // Multi-tensor AdamW + inline powers across 2 tensors in ONE launch.
    float p1 = 0.9f, p2 = 0.999f, one = 1.0f, p1_out = 0, c1_out = 0, p2_out = 0, c2_out = 0;
    alignas(16) float am2[16], av2[16], aw2[16];
    heme::AdamMultiBatch batch{};
    batch.count = 2;
    batch.has_powers = 1;
    batch.pow_flags = 3;
    batch.p1 = &p1; batch.b1 = &b1; batch.one = &one; batch.p1_out = &p1_out; batch.c1_out = &c1_out;
    batch.p2 = &p2; batch.b2 = &b2; batch.p2_out = &p2_out; batch.c2_out = &c2_out;
    batch.a1 = &a1; batch.a2 = &a2; batch.eps = &eps; batch.lr = &lr; batch.wd = &wd;
    batch.t[0] = {an, ag, am, av, aw, am_out, av_out, aw_out, 0, 7};
    batch.t[1] = {8, ag, am, av, aw, am2, av2, aw2, 1, 7};
    flag = 0;
    launch({2, 1, 1}, {16, 1, 1}, [&] {
        heme::adam_multi_step_kernel(batch, &flag);
    });
    assert(flag == 0);
    close(p1_out, p1 * b1);
    close(c1_out, 1.0f - p1 * b1);
    close(p2_out, p2 * b2);
    close(c2_out, 1.0f - p2 * b2);
    for (uint64_t i = 0; i < 8; ++i) {
        const float mn = am[i] * b1 + ag[i] * a1;
        const float vn = av[i] * b2 + (ag[i] * ag[i]) * a2;
        const float wn = aw[i] - ((mn / c1_out) / (std::sqrt(vn / c2_out) + eps) + aw[i] * wd) * lr;
        close(am2[i], mn);
        close(av2[i], vn);
        close(aw2[i], wn);
    }

    ag[5] = NAN;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::adam_step_kernel(an, ag, am, av, aw, am_out, av_out, aw_out,
                               &a1, &a2, &b1, &b2, &c1, &c2, &eps, &lr, nullptr,
                               true, true, true, &flag);
    });
    assert(flag == 1);

    // Pack validation kernel.
    float obj = 1.25f;
    heme::HostValidation hv{};
    launch({1, 1, 1}, {1, 1, 1}, [&] {
        heme::pack_validation_kernel(&flag, &obj, &hv);
    });
    assert(hv.failed == 1 && hv.loss == 1.25f);

    // Standalone Adam powers & SGD.
    flag = 0;
    launch({1, 1, 1}, {1, 1, 1}, [&] {
        heme::adam_powers_kernel(&p1, &b1, &one, &p1_out, &c1_out, true,
                                 &p2, &b2, &p2_out, &c2_out, true, &flag);
    });
    assert(flag == 0);
    ag[5] = 0.25f;
    float beta = 0.8f;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::sgd_step_kernel(an, ag, am, aw, am_out, aw_out, &beta, &lr, &wd, true, true, &flag);
    });
    assert(flag == 0);
    for (uint64_t i = 0; i < an; ++i) {
        const float mn = am[i] * beta + ag[i];
        const float wn = aw[i] - (mn + aw[i] * wd) * lr;
        close(am_out[i], mn);
        close(aw_out[i], wn);
    }
}

void exercise_v4_kernels() {
    // 1. reduce_strided_fast_vec4_kernel
    {
        const uint64_t cols = 19, quads = 4;
        std::vector<float> x(cols * quads * 4);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 17) - 8) * 0.25f;
        std::vector<float> out(quads * 4, 0.0f);
        launch({2, 1, 1}, {2, 8, 1}, [&] {
            heme::reduce_strided_fast_vec4_kernel(cols, quads, true, x.data(), out.data());
        });
        for (uint64_t c = 0; c < quads * 4; ++c) {
            double s = 0.0;
            for (uint64_t r = 0; r < cols; ++r) s += x[r * quads * 4 + c];
            close(out[c], static_cast<float>(s / double(cols)), 1e-5f);
        }
    }

    // 2. scalar_op_fill_kernel & flat_pair_kernel
    {
        const float sa = 2.5f, sb = 0.5f;
        float sout = 0.0f;
        std::vector<float> fill_out(21, 0.0f);
        launch({1, 1, 1}, {32, 1, 1}, [&] {
            heme::scalar_op_fill_kernel(HE_MUL, 21, &sa, &sb, &sout, fill_out.data());
        });
        close(sout, 1.25f);
        for (float v : fill_out) close(v, 1.25f);

        std::vector<float> a(20), b(20), c(20), out(20);
        for (int i = 0; i < 20; ++i) { a[i] = i * 0.2f - 1.5f; b[i] = 0.5f + i * 0.1f; c[i] = -0.3f; }
        launch({1, 1, 1}, {32, 1, 1}, [&] {
            heme::flat_pair_kernel(3, HE_ADD, HE_MUL, 20, a.data(), b.data(), c.data(), out.data());
        });
        for (int i = 0; i < 20; ++i) close(out[i], (a[i] + b[i]) * c[i], 1e-5f);
    }

    // 3. layernorm_bwd_dx_warp_kernel, layernorm_bwd_dx_block_kernel & layernorm_bwd_dgb_kernel
    {
        const uint64_t rows = 6, cols = 16, quads = cols >> 2;
        std::vector<float> x(rows * cols), dy(rows * cols), norm(rows * cols), dev(rows);
        std::vector<float> gamma(cols), dx_w(rows * cols), dx_b(rows * cols), dg(cols), db(cols);
        for (uint64_t c = 0; c < cols; ++c) gamma[c] = 0.7f + 0.05f * float(c);
        for (uint64_t r = 0; r < rows; ++r) {
            double m = 0.0;
            for (uint64_t c = 0; c < cols; ++c) {
                x[r * cols + c] = float(int((r * 7 + c * 3) % 13) - 6) * 0.3f;
                dy[r * cols + c] = float(int((r * 5 + c * 11) % 11) - 5) * 0.2f;
                m += x[r * cols + c];
            }
            m /= double(cols);
            double v = 0.0;
            for (uint64_t c = 0; c < cols; ++c) {
                double d = x[r * cols + c] - m;
                v += d * d;
            }
            dev[r] = static_cast<float>(std::sqrt(v / double(cols) + 1e-5));
            for (uint64_t c = 0; c < cols; ++c)
                norm[r * cols + c] = static_cast<float>((x[r * cols + c] - m) / dev[r]);
        }
        launch({2, 1, 1}, {32, 4, 1}, [&] {
            heme::layernorm_bwd_dx_warp_kernel<1>(rows, quads, dy.data(), norm.data(), dev.data(), gamma.data(), dx_w.data());
        });
        launch({static_cast<unsigned>(rows), 1, 1}, {32, 1, 1}, [&] {
            heme::layernorm_bwd_dx_block_kernel<1>(rows, quads, dy.data(), norm.data(), dev.data(), gamma.data(), dx_b.data());
        });
        launch({2, 1, 1}, {2, 4, 1}, [&] {
            heme::layernorm_bwd_dgb_kernel(rows, quads, dy.data(), norm.data(), dg.data(), db.data());
        });
        for (uint64_t r = 0; r < rows; ++r) {
            double s1 = 0.0, s2 = 0.0;
            for (uint64_t c = 0; c < cols; ++c) {
                double dn = dy[r * cols + c] * gamma[c];
                s1 += dn;
                s2 += dn * norm[r * cols + c];
            }
            for (uint64_t c = 0; c < cols; ++c) {
                double dn = dy[r * cols + c] * gamma[c];
                float ref = static_cast<float>((dn - (s1 + norm[r * cols + c] * s2) / double(cols)) / dev[r]);
                close(dx_w[r * cols + c], ref, 1e-5f);
                close(dx_b[r * cols + c], ref, 1e-5f);
            }
        }
        for (uint64_t c = 0; c < cols; ++c) {
            double rb = 0.0, rg = 0.0;
            for (uint64_t r = 0; r < rows; ++r) {
                rb += dy[r * cols + c];
                rg += dy[r * cols + c] * norm[r * cols + c];
            }
            close(db[c], static_cast<float>(rb), 1e-5f);
            close(dg[c], static_cast<float>(rg), 1e-5f);
        }
    }

    // 4. flash_attn_fwd_kernel<32, true> & <32, false> with causal mask
    for (bool interleaved : {false, true}) {
        const uint32_t B = 1, H = 2, T = 20, Dh = 32;
        const size_t n = size_t(B) * H * T * Dh;
        std::vector<float> Q(n), K(n), V(n), O(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            Q[i] = float(int(i % 13) - 6) * 0.15f;
            K[i] = float(int((i * 3) % 11) - 5) * 0.15f;
            V[i] = float(int((i * 7) % 17) - 8) * 0.1f;
        }
        std::vector<float> mask(T * T, 0.0f);
        for (uint32_t r = 0; r < T; ++r)
            for (uint32_t c = r + 1; c < T; ++c) mask[r * T + c] = -std::numeric_limits<float>::infinity();
        const float sc = 1.0f / std::sqrt(float(Dh));
        launch({(T + 15) / 16, H, B}, {32, 4, 1}, [&] {
            if (interleaved)
                heme::flash_attn_fwd_kernel<32, true>(B, H, T, T, Q.data(), K.data(), V.data(), &sc, mask.data(), T, O.data());
            else
                heme::flash_attn_fwd_kernel<32, false>(B, H, T, T, Q.data(), K.data(), V.data(), &sc, mask.data(), T, O.data());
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
                    scores[tk] = dot * sc;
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

} // namespace

int main() {
    exercise_rows(1, 32);
    exercise_rows(128, 32);
    exercise_rows(heme::block_size - 1, 64);
    exercise_rows(heme::block_size * 2 + 7, 128);
    exercise_rows(heme::block_size * 2 + 7, heme::block_size);
    exercise_two_stage_and_strided();
    exercise_softmax_vec4();
    exercise_flat_and_broadcast();
    exercise_transpose_permute_windows();
    exercise_fused_layers();
    exercise_mlp2_train();
    exercise_fused_optimizers();
    exercise_v4_kernels();
    std::puts("Passed synchronized host tests of CUDA kernel bodies.");
}
