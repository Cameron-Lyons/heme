// Run the kernel bodies as a single synchronized host block. This checks
// work partitioning and shared-memory reductions without a driver. It does
// not model GPU scheduling, CUDA math intrinsics, transfers or cuBLAS.
#include <atomic>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
struct Index { unsigned x; };
thread_local Index threadIdx{};
const Index blockIdx{0}, gridDim{1};
extern const Index blockDim;
void synchronize();
void atomicExch(int *p, int value) { std::atomic_ref<int>(*p).exchange(value); }
} // namespace

#define __global__
#define __device__
#define __shared__ static
#define __syncthreads() synchronize()
#define CUDART_INF_F INFINITY
#include "../native/kernels.cuh"
#undef CUDART_INF_F
#undef __syncthreads
#undef __shared__
#undef __device__
#undef __global__

namespace {
const Index blockDim{heme::block_size};
std::barrier barrier(heme::block_size);
void synchronize() { barrier.arrive_and_wait(); }

void exercise(uint64_t width) {
    constexpr uint64_t rows = 6, inner = 3;
    const uint64_t n = rows * width;
    std::vector<float> input(n), squares(n), sums(rows), means(rows), logs(n);
    std::vector<float> bad(n, 0);
    for (uint64_t i = 0; i < n; ++i)
        input[i] = 10000.0f + float((i * 31) % 101) * 0.125f;
    bad.back() = -INFINITY;
    int valid_flag = 0, invalid_flag = 0;
    std::vector<std::thread> lanes;
    for (unsigned t = 0; t < heme::block_size; ++t) {
        lanes.emplace_back([&, t] {
            threadIdx.x = t;
            HemeSpec s{};
            s.op = HE_SQUARE;
            s.count = n;
            heme::map_kernel(s, input.data(), nullptr, squares.data());
            heme::finite_kernel(input.data(), n, &valid_flag);
            heme::finite_kernel(bad.data(), n, &invalid_flag);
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
        });
    }
    for (auto &thread : lanes) thread.join();
    assert(!valid_flag && invalid_flag);
    for (uint64_t row = 0; row < rows; ++row) {
        const auto start = row / inner * width * inner + row % inner;
        double sum = 0, normalizer = 0;
        for (uint64_t j = 0; j < width; ++j) {
            const auto i = start + j * inner;
            assert(squares[i] == input[i] * input[i]);
            sum += input[i];
            normalizer += std::exp(double(input[i]) - 10000.0);
        }
        assert(sums[row] == float(sum));
        assert(means[row] == float(sum / width));
        for (uint64_t j = 0; j < width; ++j) {
            const auto i = start + j * inner;
            const double expected = double(input[i]) - 10000.0 - std::log(normalizer);
            assert(std::abs(logs[i] - expected) < 0.000005);
        }
    }
}
} // namespace

int main() {
    exercise(1);
    exercise(heme::block_size - 1);
    exercise(heme::block_size * 2 + 7);
    std::puts("Passed synchronized host tests of CUDA kernel bodies.");
}
