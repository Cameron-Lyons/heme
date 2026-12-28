// Run the actual CUDA kernel bodies on the host with synchronized C++20
// threads so block reductions, vector paths, tiled transposes, fused kernels
// and boundary checks are verified without requiring a GPU driver.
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
    // Two-stage reduction across multiple parts and multiple rows.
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

    // Coalesced strided 1D and 2D reductions with non-multiple-of-32 inner width.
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
}

// --- Flat elementwise, 2D broadcast and transpose ---

void exercise_flat_and_broadcast() {
    // Flat unary, binary, right-scalar, left-scalar and fill (including tail elements).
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

    // 2D row and column broadcasts.
    constexpr uint64_t rows = 5, cols = 12, quads = cols / 4;
    alignas(16) float ma[rows * cols], rb[cols], cb[rows], mout[rows * cols];
    for (uint64_t i = 0; i < rows * cols; ++i) ma[i] = float(i) * 0.5f;
    for (uint64_t c = 0; c < cols; ++c) rb[c] = float(c + 1);
    for (uint64_t r = 0; r < rows; ++r) cb[r] = float(r + 2);
    launch({1, 1, 1}, {8, 8, 1}, [&] {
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

void exercise_transpose() {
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
}

// --- Fused layer and optimizer kernels ---

void exercise_fused_layers() {
    constexpr uint64_t rows = 5, cols = 12, quads = cols / 4;
    alignas(16) float ma[rows * cols], rb[cols], cb[rows];
    alignas(16) float mid[rows * cols], f2out[rows * cols], norm_o[rows * cols], sc_o[rows * cols];
    for (uint64_t i = 0; i < rows * cols; ++i) ma[i] = float(i) * 0.5f;
    for (uint64_t c = 0; c < cols; ++c) rb[c] = float(c + 1);
    for (uint64_t r = 0; r < rows; ++r) cb[r] = float(r + 2);

    launch({1, 1, 1}, {8, 8, 1}, [&] {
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

    float scv = 0.5f;
    launch({1, 1, 1}, {8, 8, 1}, [&] {
        heme::scale_add_row_vec4_kernel(rows, quads, ma, &scv, rb, sc_o, f2out);
    });
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c)
            close(f2out[r * cols + c], ma[r * cols + c] * scv + rb[c]);
}

void exercise_fused_optimizers() {
    // Fused AdamW step (including tail elements and inline non-finite detection).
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

    ag[5] = NAN;
    launch({1, 1, 1}, {16, 1, 1}, [&] {
        heme::adam_step_kernel(an, ag, am, av, aw, am_out, av_out, aw_out,
                               &a1, &a2, &b1, &b2, &c1, &c2, &eps, &lr, nullptr,
                               true, true, true, &flag);
    });
    assert(flag == 1);

    // Fused Adam bias-correction powers.
    float p1 = 0.9f, p2 = 0.999f, one = 1.0f, p1_out = 0, c1_out = 0, p2_out = 0, c2_out = 0;
    flag = 0;
    launch({1, 1, 1}, {1, 1, 1}, [&] {
        heme::adam_powers_kernel(&p1, &b1, &one, &p1_out, &c1_out, true,
                                 &p2, &b2, &p2_out, &c2_out, true, &flag);
    });
    assert(flag == 0);
    close(p1_out, p1 * b1);
    close(c1_out, 1.0f - p1 * b1);
    close(p2_out, p2 * b2);
    close(c2_out, 1.0f - p2 * b2);

    // Fused SGD with momentum and weight decay.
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

} // namespace

int main() {
    exercise_rows(1, 32);
    exercise_rows(128, 32);
    exercise_rows(heme::block_size - 1, 64);
    exercise_rows(heme::block_size * 2 + 7, 128);
    exercise_rows(heme::block_size * 2 + 7, heme::block_size);
    exercise_two_stage_and_strided();
    exercise_flat_and_broadcast();
    exercise_transpose();
    exercise_fused_layers();
    exercise_fused_optimizers();
    std::puts("Passed synchronized host tests of CUDA kernel bodies.");
}
