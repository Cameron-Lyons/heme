// Native multi-threaded CPU SIMD/BLAS HAL backend (ABI v4.1, HE_KIND_CPU).
// Features:
// - Runtime/compile-time SIMD dispatch (AVX-512F / AVX2+FMA / ARM NEON / scalar)
// - Cache-blocked register-tiled SGEMM/DGEMM + optional CBLAS (`-DHEME_USE_CBLAS`) acceleration
// - Lock-free work-stealing thread pool (`HEME_CPU_THREADS`) for GEMM, QMatmul, Conv3d,
//   GroupedGemm, FlashAttention / VarlenAttn / PagedAttention, elementwise, reductions & softmax
// - Full 18-dtype support with exact F64 / I64 / U64 / I32 / U32 / I16 / U16 arithmetic
// - All 27 ABI v4.1 trailing entrypoints: ordered async worker streams & cross-stream events,
//   persistent 64B-aligned device buffers, zero-copy slot aliasing & D2D copy, pinned aligned host
//   memory, zero-copy DLPack v1.0 (`kDLCPU`), and POSIX shm / live-alias IPC handles.
#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "../common/host_comm.hpp"
#include "../common/patterns.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#ifdef HEME_USE_CBLAS
#include <cblas.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace heme::cpu {

using CpuCommRegistry = heme::HostCommRegistry<0x48454D4543505534ULL>; // "HEMECPU4"

// --- Hardware SIMD capability detection & aligned allocation ---

enum class SimdIsa : uint32_t {
    Scalar = 0,
    Neon = 1,
    Avx2Fma = 2,
    Avx512 = 3
};

struct CpuInfo {
    SimdIsa isa = SimdIsa::Scalar;
    uint32_t major = 1;
    uint32_t minor = 0;
    uint32_t threads = 1;
    uint64_t total_ram = 4ULL * 1024 * 1024 * 1024;
    std::string name;

    static const CpuInfo &get() {
        static const CpuInfo info = detect();
        return info;
    }

private:
    static CpuInfo detect() {
        CpuInfo out{};
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        if (const char *env = std::getenv("HEME_CPU_THREADS")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1 && v <= 256) hw = static_cast<unsigned>(v);
        }
        out.threads = hw;

#if defined(__unix__) || defined(__APPLE__)
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long page_sz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && page_sz > 0) {
            out.total_ram = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
        }
#endif

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
            out.isa = SimdIsa::Avx512;
            out.major = 5;
            out.minor = 1;
        } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            out.isa = SimdIsa::Avx2Fma;
            out.major = 2;
            out.minor = 0;
        } else {
            out.isa = SimdIsa::Scalar;
            out.major = 1;
            out.minor = 0;
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        out.isa = SimdIsa::Neon;
        out.major = 1;
        out.minor = 1;
#else
        out.isa = SimdIsa::Scalar;
        out.major = 1;
        out.minor = 0;
#endif

        const char *isa_tag = "Scalar";
        if (out.isa == SimdIsa::Avx512) isa_tag = "AVX-512F";
        else if (out.isa == SimdIsa::Avx2Fma) isa_tag = "AVX2+FMA";
        else if (out.isa == SimdIsa::Neon) isa_tag = "NEON";
#ifdef HEME_USE_CBLAS
        const char *blas_tag = "+CBLAS";
#else
        const char *blas_tag = "";
#endif
        char buf[HEME_DEVICE_NAME_LEN]{};
        std::snprintf(buf, sizeof(buf), "Heme Native CPU (%s%s, %uT)", isa_tag, blas_tag, out.threads);
        out.name = buf;
        return out;
    }
};

inline int32_t logical_device_count() {
    if (const char *env = std::getenv("HEME_CPU_DEVICES")) {
        const long v = std::strtol(env, nullptr, 10);
        if (v >= 1 && v <= 64) return static_cast<int32_t>(v);
    }
    const uint32_t t = CpuInfo::get().threads;
    return static_cast<int32_t>(std::max<uint32_t>(1u, std::min<uint32_t>(4u, t)));
}

inline void *aligned_alloc_bytes(size_t bytes, size_t align = 64) {
    const size_t sz = bytes > 0 ? bytes : 64;
    const size_t padded = ((sz + align - 1) / align) * align;
#if defined(_WIN32)
    void *p = _aligned_malloc(padded, align);
#elif defined(__unix__) || defined(__APPLE__)
    void *p = nullptr;
    if (posix_memalign(&p, align, padded) != 0) p = nullptr;
#else
    void *p = std::aligned_alloc(align, padded);
#endif
    if (p) std::memset(p, 0, padded);
    return p;
}

inline void aligned_free_bytes(void *p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// --- Persistent multi-threaded fork-join thread pool ---

class CpuThreadPool {
    struct Job {
        std::function<void(uint64_t, uint64_t)> fn;
        uint64_t total = 0;
        uint64_t chunk = 1;
        std::atomic<uint64_t> next{0};
        std::atomic<uint32_t> active{0};
    };

    std::vector<std::thread> workers;
    std::mutex dispatch_mu; // one job at a time, whatever type of function it runs
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    Job *current_job = nullptr;
    uint64_t job_gen = 0;
    bool stop = false;

    static thread_local bool in_pool_worker;

    void worker_loop() {
        in_pool_worker = true;
        uint64_t seen_gen = 0;
        for (;;) {
            Job *job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || job_gen != seen_gen; });
                if (stop) return;
                seen_gen = job_gen;
                job = current_job;
            }
            if (job) {
                run_chunks(job);
                if (job->active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu);
                    done_cv.notify_one();
                }
            }
        }
    }

    static void run_chunks(Job *job) {
        for (;;) {
            const uint64_t start = job->next.fetch_add(job->chunk, std::memory_order_relaxed);
            if (start >= job->total) break;
            const uint64_t end = std::min(start + job->chunk, job->total);
            job->fn(start, end);
        }
    }

public:
    explicit CpuThreadPool(uint32_t num_threads) {
        const uint32_t n_workers = num_threads > 1 ? (num_threads - 1) : 0;
        workers.reserve(n_workers);
        for (uint32_t i = 0; i < n_workers; ++i) {
            workers.emplace_back([this] { worker_loop(); });
        }
    }

    ~CpuThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++job_gen;
        }
        cv.notify_all();
        for (auto &w : workers) {
            if (w.joinable()) w.join();
        }
    }

    static CpuThreadPool &instance() {
        static CpuThreadPool pool(CpuInfo::get().threads);
        return pool;
    }

    template <class Fn>
    void parallel_for(uint64_t total, uint64_t min_grain, Fn &&fn) {
        if (total == 0) return;
        const uint32_t nthreads = static_cast<uint32_t>(workers.size()) + 1u;
        if (nthreads <= 1 || total <= min_grain || in_pool_worker) {
            fn(0, total);
            return;
        }
        const uint64_t target_chunks = static_cast<uint64_t>(nthreads) * 4ULL;
        const uint64_t chunk = std::max<uint64_t>(min_grain, (total + target_chunks - 1ULL) / target_chunks);
        if (chunk >= total) {
            fn(0, total);
            return;
        }
        std::lock_guard<std::mutex> dlk(dispatch_mu);
        Job job;
        job.fn = [&](uint64_t s, uint64_t e) { fn(s, e); };
        job.total = total;
        job.chunk = chunk;
        job.next.store(0, std::memory_order_relaxed);
        job.active.store(static_cast<uint32_t>(workers.size()), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            current_job = &job;
            ++job_gen;
        }
        cv.notify_all();
        in_pool_worker = true; // a loop inside fn runs on this thread: the pool is busy
        run_chunks(&job);
        in_pool_worker = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            done_cv.wait(lk, [&] { return job.active.load(std::memory_order_acquire) == 0; });
            current_job = nullptr;
        }
    }
};

thread_local bool CpuThreadPool::in_pool_worker = false;

// --- Runtime/compile-time SIMD micro-kernels ---

inline float dot_f32_scalar(const float *a, const float *b, uint64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void axpy_f32_scalar(float alpha, const float *x, float *y, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

inline int64_t dot_i8_scalar(const int8_t *a, const int8_t *b, uint64_t n) {
    int64_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) {
        acc += static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[i]);
    }
    return acc;
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx2,fma")))
inline float dot_f32_avx2(const float *a, const float *b, uint64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float res = _mm_cvtss_f32(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx512f,fma")))
inline float dot_f32_avx512(const float *a, const float *b, uint64_t n) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float res = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx2,fma")))
inline void axpy_f32_avx2(float alpha, const float *x, float *y, uint64_t n) {
    const __m256 va = _mm256_set1_ps(alpha);
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 y0 = _mm256_loadu_ps(y + i);
        __m256 y1 = _mm256_loadu_ps(y + i + 8);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), y0));
        _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8), y1));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

__attribute__((target("avx512f,fma")))
inline void axpy_f32_avx512(float alpha, const float *x, float *y, uint64_t n) {
    const __m512 va = _mm512_set1_ps(alpha);
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

__attribute__((target("avx2")))
inline int64_t dot_i8_avx2(const int8_t *a, const int8_t *b, uint64_t n) {
    __m256i acc = _mm256_setzero_si256();
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i va8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
        __m128i vb8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i));
        __m256i va16 = _mm256_cvtepi8_epi16(va8);
        __m256i vb16 = _mm256_cvtepi8_epi16(vb8);
        __m256i prod32 = _mm256_madd_epi16(va16, vb16);
        acc = _mm256_add_epi32(acc, prod32);
    }
    int32_t lanes[8]{};
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes), acc);
    int64_t res = 0;
    for (int k = 0; k < 8; ++k) res += static_cast<int64_t>(lanes[k]);
    for (; i < n; ++i) res += static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[i]);
    return res;
}

__attribute__((target("avx2,fma")))
inline void sgemm_kernel_avx2(uint64_t m0, uint64_t m1, uint64_t N, uint64_t K,
                              const float *A, const float *B, float *C) {
    constexpr uint64_t KB = 128;
    constexpr uint64_t NB = 128;
    for (uint64_t m = m0; m < m1; ++m) std::memset(C + m * N, 0, static_cast<size_t>(N) * sizeof(float));
    for (uint64_t kb = 0; kb < K; kb += KB) {
        const uint64_t k_end = std::min(kb + KB, K);
        for (uint64_t nb = 0; nb < N; nb += NB) {
            const uint64_t n_end = std::min(nb + NB, N);
            uint64_t m = m0;
            for (; m + 4 <= m1; m += 4) {
                uint64_t n = nb;
                for (; n + 16 <= n_end; n += 16) {
                    __m256 c00 = _mm256_loadu_ps(C + (m + 0) * N + n);
                    __m256 c01 = _mm256_loadu_ps(C + (m + 0) * N + n + 8);
                    __m256 c10 = _mm256_loadu_ps(C + (m + 1) * N + n);
                    __m256 c11 = _mm256_loadu_ps(C + (m + 1) * N + n + 8);
                    __m256 c20 = _mm256_loadu_ps(C + (m + 2) * N + n);
                    __m256 c21 = _mm256_loadu_ps(C + (m + 2) * N + n + 8);
                    __m256 c30 = _mm256_loadu_ps(C + (m + 3) * N + n);
                    __m256 c31 = _mm256_loadu_ps(C + (m + 3) * N + n + 8);
                    for (uint64_t k = kb; k < k_end; ++k) {
                        const __m256 b0 = _mm256_loadu_ps(B + k * N + n);
                        const __m256 b1 = _mm256_loadu_ps(B + k * N + n + 8);
                        const __m256 a0 = _mm256_set1_ps(A[(m + 0) * K + k]);
                        const __m256 a1 = _mm256_set1_ps(A[(m + 1) * K + k]);
                        const __m256 a2 = _mm256_set1_ps(A[(m + 2) * K + k]);
                        const __m256 a3 = _mm256_set1_ps(A[(m + 3) * K + k]);
                        c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
                        c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
                        c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
                        c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
                    }
                    _mm256_storeu_ps(C + (m + 0) * N + n, c00); _mm256_storeu_ps(C + (m + 0) * N + n + 8, c01);
                    _mm256_storeu_ps(C + (m + 1) * N + n, c10); _mm256_storeu_ps(C + (m + 1) * N + n + 8, c11);
                    _mm256_storeu_ps(C + (m + 2) * N + n, c20); _mm256_storeu_ps(C + (m + 2) * N + n + 8, c21);
                    _mm256_storeu_ps(C + (m + 3) * N + n, c30); _mm256_storeu_ps(C + (m + 3) * N + n + 8, c31);
                }
                for (; n < n_end; ++n) {
                    float c0 = C[(m + 0) * N + n], c1 = C[(m + 1) * N + n];
                    float c2 = C[(m + 2) * N + n], c3 = C[(m + 3) * N + n];
                    for (uint64_t k = kb; k < k_end; ++k) {
                        const float bv = B[k * N + n];
                        c0 += A[(m + 0) * K + k] * bv;
                        c1 += A[(m + 1) * K + k] * bv;
                        c2 += A[(m + 2) * K + k] * bv;
                        c3 += A[(m + 3) * K + k] * bv;
                    }
                    C[(m + 0) * N + n] = c0; C[(m + 1) * N + n] = c1;
                    C[(m + 2) * N + n] = c2; C[(m + 3) * N + n] = c3;
                }
            }
            for (; m < m1; ++m) {
                uint64_t n = nb;
                for (; n + 8 <= n_end; n += 8) {
                    __m256 c0 = _mm256_loadu_ps(C + m * N + n);
                    for (uint64_t k = kb; k < k_end; ++k) {
                        c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[m * K + k]),
                                             _mm256_loadu_ps(B + k * N + n), c0);
                    }
                    _mm256_storeu_ps(C + m * N + n, c0);
                }
                for (; n < n_end; ++n) {
                    float acc = C[m * N + n];
                    for (uint64_t k = kb; k < k_end; ++k) acc += A[m * K + k] * B[k * N + n];
                    C[m * N + n] = acc;
                }
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
inline void sgemm_kernel_avx512(uint64_t m0, uint64_t m1, uint64_t N, uint64_t K,
                                const float *A, const float *B, float *C) {
    constexpr uint64_t KB = 128;
    constexpr uint64_t NB = 128;
    for (uint64_t m = m0; m < m1; ++m) std::memset(C + m * N, 0, static_cast<size_t>(N) * sizeof(float));
    for (uint64_t kb = 0; kb < K; kb += KB) {
        const uint64_t k_end = std::min(kb + KB, K);
        for (uint64_t nb = 0; nb < N; nb += NB) {
            const uint64_t n_end = std::min(nb + NB, N);
            uint64_t m = m0;
            for (; m + 4 <= m1; m += 4) {
                uint64_t n = nb;
                for (; n + 32 <= n_end; n += 32) {
                    __m512 c00 = _mm512_loadu_ps(C + (m + 0) * N + n);
                    __m512 c01 = _mm512_loadu_ps(C + (m + 0) * N + n + 16);
                    __m512 c10 = _mm512_loadu_ps(C + (m + 1) * N + n);
                    __m512 c11 = _mm512_loadu_ps(C + (m + 1) * N + n + 16);
                    __m512 c20 = _mm512_loadu_ps(C + (m + 2) * N + n);
                    __m512 c21 = _mm512_loadu_ps(C + (m + 2) * N + n + 16);
                    __m512 c30 = _mm512_loadu_ps(C + (m + 3) * N + n);
                    __m512 c31 = _mm512_loadu_ps(C + (m + 3) * N + n + 16);
                    for (uint64_t k = kb; k < k_end; ++k) {
                        const __m512 b0 = _mm512_loadu_ps(B + k * N + n);
                        const __m512 b1 = _mm512_loadu_ps(B + k * N + n + 16);
                        const __m512 a0 = _mm512_set1_ps(A[(m + 0) * K + k]);
                        const __m512 a1 = _mm512_set1_ps(A[(m + 1) * K + k]);
                        const __m512 a2 = _mm512_set1_ps(A[(m + 2) * K + k]);
                        const __m512 a3 = _mm512_set1_ps(A[(m + 3) * K + k]);
                        c00 = _mm512_fmadd_ps(a0, b0, c00); c01 = _mm512_fmadd_ps(a0, b1, c01);
                        c10 = _mm512_fmadd_ps(a1, b0, c10); c11 = _mm512_fmadd_ps(a1, b1, c11);
                        c20 = _mm512_fmadd_ps(a2, b0, c20); c21 = _mm512_fmadd_ps(a2, b1, c21);
                        c30 = _mm512_fmadd_ps(a3, b0, c30); c31 = _mm512_fmadd_ps(a3, b1, c31);
                    }
                    _mm512_storeu_ps(C + (m + 0) * N + n, c00); _mm512_storeu_ps(C + (m + 0) * N + n + 16, c01);
                    _mm512_storeu_ps(C + (m + 1) * N + n, c10); _mm512_storeu_ps(C + (m + 1) * N + n + 16, c11);
                    _mm512_storeu_ps(C + (m + 2) * N + n, c20); _mm512_storeu_ps(C + (m + 2) * N + n + 16, c21);
                    _mm512_storeu_ps(C + (m + 3) * N + n, c30); _mm512_storeu_ps(C + (m + 3) * N + n + 16, c31);
                }
                for (; n < n_end; ++n) {
                    float c0 = C[(m + 0) * N + n], c1 = C[(m + 1) * N + n];
                    float c2 = C[(m + 2) * N + n], c3 = C[(m + 3) * N + n];
                    for (uint64_t k = kb; k < k_end; ++k) {
                        const float bv = B[k * N + n];
                        c0 += A[(m + 0) * K + k] * bv;
                        c1 += A[(m + 1) * K + k] * bv;
                        c2 += A[(m + 2) * K + k] * bv;
                        c3 += A[(m + 3) * K + k] * bv;
                    }
                    C[(m + 0) * N + n] = c0; C[(m + 1) * N + n] = c1;
                    C[(m + 2) * N + n] = c2; C[(m + 3) * N + n] = c3;
                }
            }
            for (; m < m1; ++m) {
                uint64_t n = nb;
                for (; n + 16 <= n_end; n += 16) {
                    __m512 c0 = _mm512_loadu_ps(C + m * N + n);
                    for (uint64_t k = kb; k < k_end; ++k) {
                        c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[m * K + k]),
                                             _mm512_loadu_ps(B + k * N + n), c0);
                    }
                    _mm512_storeu_ps(C + m * N + n, c0);
                }
                for (; n < n_end; ++n) {
                    float acc = C[m * N + n];
                    for (uint64_t k = kb; k < k_end; ++k) acc += A[m * K + k] * B[k * N + n];
                    C[m * N + n] = acc;
                }
            }
        }
    }
}

__attribute__((target("avx2")))
inline void flat_binary_avx2(uint64_t op, const float *a, const float *b, float *out, uint64_t n) {
    uint64_t i = 0;
    if (op == HE_ADD) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    } else if (op == HE_SUB) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    } else if (op == HE_MUL) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    } else if (op == HE_DIV) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_div_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) out[i] = heme::apply_binary(op, a[i], b[i]);
}

__attribute__((target("avx2")))
inline void flat_unary_avx2(uint64_t op, const float *a, float *out, uint64_t n) {
    uint64_t i = 0;
    if (op == HE_RELU) {
        const __m256 z = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_loadu_ps(a + i);
            const __m256 lt = _mm256_cmp_ps(x, z, _CMP_LT_OQ);
            _mm256_storeu_ps(out + i, _mm256_blendv_ps(x, z, lt));
        }
    } else if (op == HE_NEG) {
        const __m256 sign = _mm256_set1_ps(-0.0f);
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_xor_ps(_mm256_loadu_ps(a + i), sign));
    } else if (op == HE_SQUARE) {
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_loadu_ps(a + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(x, x));
        }
    } else if (op == HE_ABS) {
        const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_and_ps(_mm256_loadu_ps(a + i), mask));
    }
    for (; i < n; ++i) out[i] = heme::apply_unary(op, a[i]);
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
inline float dot_f32_neon(const float *a, const float *b, uint64_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    float res = vaddvq_f32(acc);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

inline void axpy_f32_neon(float alpha, const float *x, float *y, uint64_t n) {
    const float32x4_t va = vdupq_n_f32(alpha);
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

inline void sgemm_kernel_neon(uint64_t m0, uint64_t m1, uint64_t N, uint64_t K,
                              const float *A, const float *B, float *C) {
    for (uint64_t m = m0; m < m1; ++m) std::memset(C + m * N, 0, static_cast<size_t>(N) * sizeof(float));
    for (uint64_t m = m0; m < m1; ++m) {
        for (uint64_t k = 0; k < K; ++k) {
            const float av = A[m * K + k];
            const float32x4_t va = vdupq_n_f32(av);
            uint64_t n = 0;
            for (; n + 4 <= N; n += 4) {
                vst1q_f32(C + m * N + n, vfmaq_f32(vld1q_f32(C + m * N + n), va, vld1q_f32(B + k * N + n)));
            }
            for (; n < N; ++n) C[m * N + n] += av * B[k * N + n];
        }
    }
}
#endif

inline void sgemm_kernel_scalar(uint64_t m0, uint64_t m1, uint64_t N, uint64_t K,
                                const float *A, const float *B, float *C) {
    for (uint64_t m = m0; m < m1; ++m) {
        std::memset(C + m * N, 0, static_cast<size_t>(N) * sizeof(float));
        for (uint64_t k = 0; k < K; ++k) {
            const float av = A[m * K + k];
            const float *brow = B + k * N;
            float *crow = C + m * N;
            for (uint64_t n = 0; n < N; ++n) crow[n] += av * brow[n];
        }
    }
}

inline float simd_dot_f32(const float *a, const float *b, uint64_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    const SimdIsa isa = CpuInfo::get().isa;
    if (isa == SimdIsa::Avx512) return dot_f32_avx512(a, b, n);
    if (isa == SimdIsa::Avx2Fma) return dot_f32_avx2(a, b, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
    return dot_f32_neon(a, b, n);
#endif
    return dot_f32_scalar(a, b, n);
}

inline void simd_axpy_f32(float alpha, const float *x, float *y, uint64_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    const SimdIsa isa = CpuInfo::get().isa;
    if (isa == SimdIsa::Avx512) { axpy_f32_avx512(alpha, x, y, n); return; }
    if (isa == SimdIsa::Avx2Fma) { axpy_f32_avx2(alpha, x, y, n); return; }
#elif defined(__aarch64__) || defined(_M_ARM64)
    axpy_f32_neon(alpha, x, y, n);
    return;
#endif
    axpy_f32_scalar(alpha, x, y, n);
}

inline int64_t simd_dot_i8(const int8_t *a, const int8_t *b, uint64_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    const SimdIsa isa = CpuInfo::get().isa;
    if (isa == SimdIsa::Avx512 || isa == SimdIsa::Avx2Fma) return dot_i8_avx2(a, b, n);
#endif
    return dot_i8_scalar(a, b, n);
}

inline void run_sgemm(uint64_t M, uint64_t N, uint64_t K, const float *A, const float *B, float *C) {
#ifdef HEME_USE_CBLAS
    if (M <= static_cast<uint64_t>(INT_MAX) && N <= static_cast<uint64_t>(INT_MAX) &&
        K <= static_cast<uint64_t>(INT_MAX) && M * N * K >= 8192ULL) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0f, A, static_cast<int>(K), B, static_cast<int>(N),
                    0.0f, C, static_cast<int>(N));
        return;
    }
#endif
    const uint64_t work = M * N * K;
    const uint64_t grain = work >= 32768ULL ? std::max<uint64_t>(4ULL, M / (CpuInfo::get().threads * 2ULL)) : M;
    CpuThreadPool::instance().parallel_for(M, grain, [&](uint64_t m0, uint64_t m1) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        const SimdIsa isa = CpuInfo::get().isa;
        if (isa == SimdIsa::Avx512) { sgemm_kernel_avx512(m0, m1, N, K, A, B, C); return; }
        if (isa == SimdIsa::Avx2Fma) { sgemm_kernel_avx2(m0, m1, N, K, A, B, C); return; }
#elif defined(__aarch64__) || defined(_M_ARM64)
        sgemm_kernel_neon(m0, m1, N, K, A, B, C);
        return;
#endif
        sgemm_kernel_scalar(m0, m1, N, K, A, B, C);
    });
}

inline void run_dgemm(uint64_t M, uint64_t N, uint64_t K, const double *A, const double *B, double *C) {
#ifdef HEME_USE_CBLAS
    if (M <= static_cast<uint64_t>(INT_MAX) && N <= static_cast<uint64_t>(INT_MAX) &&
        K <= static_cast<uint64_t>(INT_MAX) && M * N * K >= 4096ULL) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0, A, static_cast<int>(K), B, static_cast<int>(N),
                    0.0, C, static_cast<int>(N));
        return;
    }
#endif
    const uint64_t grain = (M * N * K >= 16384ULL) ? 4ULL : M;
    CpuThreadPool::instance().parallel_for(M, grain, [&](uint64_t m0, uint64_t m1) {
        for (uint64_t m = m0; m < m1; ++m) {
            std::memset(C + m * N, 0, static_cast<size_t>(N) * sizeof(double));
            for (uint64_t k = 0; k < K; ++k) {
                const double av = A[m * K + k];
                const double *brow = B + k * N;
                double *crow = C + m * N;
                for (uint64_t n = 0; n < N; ++n) crow[n] += av * brow[n];
            }
        }
    });
}

// --- Quantized block dequant helpers ---

inline void dequant_block_to_f32(uint32_t dtype, const uint8_t *src, uint64_t count, float *dst) {
    const uint64_t blocks = count >> 5;
    if (dtype == HE_DTYPE_Q4_0) {
        CpuThreadPool::instance().parallel_for(blocks, 64, [&](uint64_t b0, uint64_t b1) {
            for (uint64_t b = b0; b < b1; ++b) {
                const uint8_t *blk = src + b * 18ULL;
                const float d = heme::f16_to_f32(heme::load_u16_le(blk));
                for (uint64_t j = 0; j < 16; ++j) {
                    const uint8_t p = blk[2 + j];
                    dst[b * 32 + j] = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * d;
                    dst[b * 32 + j + 16] = static_cast<float>(static_cast<int>(p >> 4) - 8) * d;
                }
            }
        });
    } else if (dtype == HE_DTYPE_Q4_NF4) {
        CpuThreadPool::instance().parallel_for(blocks, 64, [&](uint64_t b0, uint64_t b1) {
            for (uint64_t b = b0; b < b1; ++b) {
                const uint8_t *blk = src + b * 18ULL;
                const float d = heme::f16_to_f32(heme::load_u16_le(blk));
                for (uint64_t j = 0; j < 16; ++j) {
                    const uint8_t p = blk[2 + j];
                    dst[b * 32 + j * 2] = heme::nf4_dequant_nibble(p & 0x0Fu) * d;
                    dst[b * 32 + j * 2 + 1] = heme::nf4_dequant_nibble(p >> 4) * d;
                }
            }
        });
    } else if (dtype == HE_DTYPE_Q8_0) {
        CpuThreadPool::instance().parallel_for(blocks, 64, [&](uint64_t b0, uint64_t b1) {
            for (uint64_t b = b0; b < b1; ++b) {
                const uint8_t *blk = src + b * 34ULL;
                const float d = heme::f16_to_f32(heme::load_u16_le(blk));
                for (uint64_t j = 0; j < 32; ++j) {
                    dst[b * 32 + j] = static_cast<float>(static_cast<int8_t>(blk[2 + j])) * d;
                }
            }
        });
    }
}

// --- Async ordered worker streams & cross-stream events ---
using CpuEvent = std::shared_ptr<heme::WorkerEvent>; // queued work keeps a destroyed event alive
using CpuStream = heme::WorkerStream;

// --- Persistent device buffers, DLPack v1.0, pinned host memory, and POSIX shm IPC ---

enum class CpuBufKind : uint8_t {
    AlignedHeap = 0,
    PosixShm = 1,
    ImportedDlpack = 2
};

struct CpuBufStorage;

struct CpuIpcRegistry {
    std::mutex mu;
    std::unordered_map<uint64_t, std::weak_ptr<CpuBufStorage>> entries;
    std::atomic<uint64_t> next_id{1};

    static CpuIpcRegistry &instance() {
        // Never destroyed: buffers may be freed after static destructors run.
        static CpuIpcRegistry &reg = *new CpuIpcRegistry;
        return reg;
    }
};

struct CpuBufStorage {
    int32_t device = 0;
    void *ptr = nullptr;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    uint64_t byte_size = 0;
    size_t mapped_len = 0;
    CpuBufKind kind = CpuBufKind::AlignedHeap;
    DLManagedTensor *dl_owner = nullptr;
    uint64_t ipc_id = 0;
    std::string shm_name;
    uint64_t shm_pid = 0; // the process that created shm_name

    ~CpuBufStorage() {
        if (ipc_id != 0) {
            auto &reg = CpuIpcRegistry::instance();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.entries.erase(ipc_id);
        }
        if (kind == CpuBufKind::ImportedDlpack) {
            if (dl_owner && dl_owner->deleter) dl_owner->deleter(dl_owner);
            return;
        }
        if (kind == CpuBufKind::PosixShm) {
#if defined(__unix__) || defined(__APPLE__)
            if (ptr && mapped_len > 0) munmap(ptr, mapped_len);
#endif
            ptr = nullptr;
            return;
        }
#if defined(__unix__) || defined(__APPLE__)
        // A forked child must not remove the name its parent exported.
        if (shm_pid == static_cast<uint64_t>(getpid())) shm_unlink(shm_name.c_str());
#endif
        aligned_free_bytes(ptr);
        ptr = nullptr;
    }
};

struct CpuBufHandle {
    std::shared_ptr<CpuBufStorage> storage;
};

struct CustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

// --- Native CPU HAL Runtime ---

struct CpuRuntime : heme::HostCommAdapter<0x48454D4543505534ULL, CpuRuntime, heme::HostDirectCommOps<CpuRuntime>> {
    static constexpr bool supports_typed_objective = true;

    int32_t device = 0;
    bool finite = true;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    float staged_objective_val = 0.0f;
    std::vector<CustomOpEntry> custom_ops;
    std::mutex async_mu;
    std::condition_variable async_cv;
    size_t async_tasks = 0; // this session's tasks, on any stream
    int lost_error = HE_OK; // of earlier work, and no call has returned it yet
    std::mutex run_mu;      // schedules of one session share its slots, so they run one at a time

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        *out = logical_device_count();
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        if (ordinal < 0 || ordinal >= logical_device_count()) return HE_DEVICE;
        const auto &ci = CpuInfo::get();
        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_CPU;
        out->memory_bytes = ci.total_ram;
        out->compute_major = ci.major;
        out->compute_minor = ci.minor;
        std::snprintf(out->name, HEME_DEVICE_NAME_LEN, "%s #%d", ci.name.c_str(), ordinal);
        return HE_OK;
    }

    int init(int32_t ordinal) {
        if (ordinal < 0 || ordinal >= logical_device_count()) return HE_DEVICE;
        device = ordinal;
        return HE_OK;
    }

    int set_options(const HemeSessionOptions *opt) {
        math_mode = opt->math_mode;
        return HE_OK;
    }

    void set_pool_active(bool) {}
    void invalidate_caches() { lost_error = sync(); }
    int activate() { return HE_OK; }
    int sync() {
        std::unique_lock<std::mutex> lk(async_mu);
        async_cv.wait(lk, [&] { return async_tasks == 0; });
        return std::exchange(lost_error, HE_OK);
    }

    void enqueue(void *stream, std::function<int()> task) {
        { std::lock_guard<std::mutex> lk(async_mu); ++async_tasks; }
        static_cast<CpuStream *>(stream)->enqueue([this, task = std::move(task)]() {
            const int rc = task();
            std::lock_guard<std::mutex> lk(async_mu);
            if (--async_tasks == 0) async_cv.notify_all();
            return rc;
        });
    }

    int allocate(float **p, size_t n) {
        void *mem = aligned_alloc_bytes(n * sizeof(float));
        if (!mem) return HE_ALLOC;
        *p = static_cast<float *>(mem);
        return HE_OK;
    }
    void release(float *p) { aligned_free_bytes(p); }

    int allocate_bytes(void **p, size_t bytes) {
        void *mem = aligned_alloc_bytes(bytes);
        if (!mem) return HE_ALLOC;
        *p = mem;
        return HE_OK;
    }
    void release_bytes(void *p) { aligned_free_bytes(p); }

    int write(float *dst, const float *src, size_t n) {
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }
    int read(const float *src, float *dst, size_t n) { return write(dst, src, n); }

    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }
    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(CustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    template <class Fn>
    int replay(heme::ReplayKey, Fn &&fn) { return fn(); }

    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int execute_slots(const heme::Slot *slots, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            if (slots[i].spec.op == HE_LEAF) continue;
            HE_TRY(compute_slot(slots, i));
        }
        return HE_OK;
    }

    int execute_forward(const heme::Slot *slots, uint64_t count, uint8_t) {
        std::lock_guard<std::mutex> lk(run_mu);
        return execute_slots(slots, count);
    }

    int execute_forward_full(const heme::Slot *slots, uint64_t count) {
        return execute_slots(slots, count);
    }

    int begin_profile(const heme::Slot *, uint64_t) { return HE_OK; }

    int profile_step(const heme::Slot *slots, uint64_t idx, const HemeSpec &,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        const auto t0 = std::chrono::steady_clock::now();
        HE_TRY(compute_slot(slots, idx));
        const auto t1 = std::chrono::steady_clock::now();
        *elapsed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        return HE_OK;
    }

    int execute_train(const heme::Slot *slots, uint64_t size,
                      const heme::Update *updates, size_t changes, uint64_t objective) {
        std::lock_guard<std::mutex> lk(run_mu);
        HE_TRY(execute_slots(slots, size));
        HE_TRY(begin_validation());
        for (size_t i = 0; i < changes; ++i) {
            HE_TRY(check_slot(slots[updates[i].source]));
        }
        return stage_validation_slot(slots[objective]);
    }

    int begin_validation() { finite = true; return HE_OK; }

    int check_slot(const heme::Slot &s) {
        if (s.dtype == HE_DTYPE_F32) {
            for (uint64_t i = 0; i < s.spec.count; ++i) finite &= std::isfinite(s.data[i]);
        } else if (s.dtype == HE_DTYPE_F64) {
            const auto *p = static_cast<const double *>(s.raw());
            for (uint64_t i = 0; i < s.spec.count; ++i) finite &= std::isfinite(p[i]);
        } else if (heme::is_float_dtype(s.dtype)) {
            for (uint64_t i = 0; i < s.spec.count; ++i) {
                finite &= std::isfinite(heme::load_scalar_as_f32(s.raw(), s.dtype, i));
            }
        }
        return HE_OK;
    }

    int stage_validation_slot(const heme::Slot &obj) {
        staged_objective_val = heme::load_scalar_as_f32(obj.raw(), obj.dtype, 0);
        return HE_OK;
    }

    int finish_validation(float *loss) {
        *loss = staged_objective_val;
        return finite ? HE_OK : HE_NONFINITE;
    }

    // --- ABI v4.1 Async worker streams, events, persistent buffers, DLPack & POSIX shm IPC ---

    int stream_create(void **stream_out) {
        auto *st = new (std::nothrow) CpuStream(device);
        if (!st) return HE_ALLOC;
        *stream_out = st;
        return HE_OK;
    }

    int stream_destroy(void *stream) {
        // The bindings ignore this result, so a later call returns the error.
        if (const int rc = stream_sync(stream)) {
            std::lock_guard<std::mutex> lk(async_mu);
            lost_error = rc;
        }
        delete static_cast<CpuStream *>(stream);
        return HE_OK;
    }

    int stream_sync(void *stream) {
        if (!stream) return HE_OK;
        return static_cast<CpuStream *>(stream)->sync();
    }

    int event_create(void **event_out) {
        auto *ev = new (std::nothrow) CpuEvent(std::make_shared<heme::WorkerEvent>());
        if (!ev) return HE_ALLOC;
        *event_out = ev;
        return HE_OK;
    }

    int event_destroy(void *event) {
        delete static_cast<CpuEvent *>(event);
        return HE_OK;
    }

    int event_record(void *event, void *stream) {
        if (!event) return HE_INVALID;
        const CpuEvent ev = *static_cast<CpuEvent *>(event);
        uint64_t ticket = 0;
        if (!stream) {
            ev->prepare_record(ticket);
            ev->signal(ticket);
            return HE_OK;
        }
        std::lock_guard<std::mutex> lk(ev->mu); // another thread must not queue a wait for this ticket first
        ticket = ++ev->target_seq;
        static_cast<CpuStream *>(stream)->enqueue([ev, ticket]() {
            ev->signal(ticket);
            return HE_OK;
        });
        return HE_OK;
    }

    int event_wait(void *stream, void *event) {
        if (!event) return HE_INVALID;
        const CpuEvent ev = *static_cast<CpuEvent *>(event);
        const uint64_t ticket = ev->latest_target();
        if (ticket == 0) return HE_OK;
        if (!stream) {
            ev->wait(ticket);
            return HE_OK;
        }
        static_cast<CpuStream *>(stream)->enqueue([ev, ticket]() {
            ev->wait(ticket);
            return HE_OK;
        });
        return HE_OK;
    }

    int execute_forward_async(const heme::Slot *slots, uint64_t count, uint8_t phase, void *stream) {
        if (!stream) return execute_forward(slots, count, phase);
        std::vector<heme::Slot> snap(slots, slots + count);
        enqueue(stream, [this, snap = std::move(snap), count, phase]() {
            return execute_forward(snap.data(), count, phase);
        });
        return HE_OK;
    }

    int execute_train_async(const heme::Slot *slots, uint64_t size,
                            const heme::Update *updates, size_t changes, uint64_t objective,
                            void *stream, float *loss_out) {
        if (!stream) {
            HE_TRY(execute_train(slots, size, updates, changes, objective));
            return finish_validation(loss_out);
        }
        std::vector<heme::Slot> snap_s(slots, slots + size);
        std::vector<heme::Update> snap_u(updates, updates + changes);
        int rc = HE_OK; // not left on the stream, where another session could take the error
        enqueue(stream, [this, snap_s = std::move(snap_s), snap_u = std::move(snap_u),
                         size, changes, objective, loss_out, &rc]() {
            rc = execute_train(snap_s.data(), size, snap_u.data(), changes, objective);
            if (rc == HE_OK) rc = finish_validation(loss_out);
            return HE_OK;
        });
        const int earlier = stream_sync(stream);
        return rc != HE_OK ? rc : earlier;
    }

    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *stream) {
        if (!stream) return write_bytes(dst, src, bytes);
        std::vector<uint8_t> copy(src, src + bytes);
        enqueue(stream, [dst, copy = std::move(copy)]() {
            if (!copy.empty()) std::memcpy(dst, copy.data(), copy.size());
            return HE_OK;
        });
        return HE_OK;
    }

    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *stream) {
        if (!stream) return read_bytes(src, dst, bytes);
        enqueue(stream, [src, dst, bytes]() {
            if (bytes > 0) std::memcpy(dst, src, bytes);
            return HE_OK;
        });
        return HE_OK;
    }

    int collective_wait(void *, void *stream) {
        return stream ? static_cast<CpuStream *>(stream)->sync() : HE_OK;
    }

    int collective_poll(void *, int32_t *done_out) {
        if (!done_out) return HE_INVALID;
        *done_out = 1;
        return HE_OK;
    }

    static int buf_alloc(int32_t dev, uint64_t count, uint32_t dtype, void **buf_out) {
        if (dev < 0 || dev >= logical_device_count()) return HE_DEVICE;
        uint64_t bytes = 0;
        if (!heme::dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
        auto st = std::make_shared<CpuBufStorage>();
        st->device = dev;
        st->count = count;
        st->dtype = dtype;
        st->byte_size = bytes;
        st->ptr = aligned_alloc_bytes(static_cast<size_t>(bytes));
        if (!st->ptr) return HE_ALLOC;
        st->kind = CpuBufKind::AlignedHeap;
        auto *h = new (std::nothrow) CpuBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }

    static void buf_free(void *buf) {
        delete static_cast<CpuBufHandle *>(buf);
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<CpuBufHandle *>(buf);
        if (!h || !h->storage || byte_len != h->storage->byte_size) return HE_INVALID;
        if (byte_len > 0) std::memcpy(h->storage->ptr, data, byte_len);
        return HE_OK;
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<CpuBufHandle *>(buf);
        if (!h || !h->storage || byte_len != h->storage->byte_size) return HE_INVALID;
        if (byte_len > 0) std::memcpy(data, h->storage->ptr, byte_len);
        return HE_OK;
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *db = static_cast<CpuBufHandle *>(dst_buf);
        auto *sb = static_cast<CpuBufHandle *>(src_buf);
        if (!db || !db->storage || !sb || !sb->storage) return HE_INVALID;
        if (dst_off > db->storage->byte_size || byte_len > db->storage->byte_size - dst_off ||
            src_off > sb->storage->byte_size || byte_len > sb->storage->byte_size - src_off) {
            return HE_INVALID;
        }
        if (byte_len > 0) {
            std::memmove(static_cast<uint8_t *>(db->storage->ptr) + dst_off,
                         static_cast<const uint8_t *>(sb->storage->ptr) + src_off, byte_len);
        }
        return HE_OK;
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<CpuBufHandle *>(buf);
        return (h && h->storage) ? h->storage->ptr : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev, uint64_t &count,
                         uint32_t &dtype, uint64_t &bytes) {
        auto *h = static_cast<CpuBufHandle *>(buf);
        if (!h || !h->storage) return false;
        dev = h->storage->device;
        count = h->storage->count;
        dtype = h->storage->dtype;
        bytes = h->storage->byte_size;
        return true;
    }

    static bool bufs_overlap(void *a, void *b) {
        const auto &x = static_cast<CpuBufHandle *>(a)->storage, &y = static_cast<CpuBufHandle *>(b)->storage;
        if (!x || !y) return false;
        // Each import in another process maps the memory at a new address.
        if (x->kind == CpuBufKind::PosixShm && y->kind == x->kind && x->shm_name == y->shm_name) return true;
        return heme::memory_overlaps(x->ptr, x->byte_size, y->ptr, y->byte_size);
    }

    static int copy_slot_d2d(CpuRuntime *, void *dst, CpuRuntime *, const void *src, size_t bytes) {
        if (bytes > 0) std::memmove(dst, src, bytes);
        return HE_OK;
    }

    static int exec_eager_op(int32_t dev, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t eager_math_mode) {
        if (dev < 0 || dev >= logical_device_count()) return HE_DEVICE;
        if (!spec || !out_buf || in_count > 3) return HE_INVALID;
        auto *ob = static_cast<CpuBufHandle *>(out_buf);
        if (!ob->storage || ob->storage->device != dev) return HE_INVALID;
        heme::Slot slots[4]{};
        for (size_t k = 0; k < in_count; ++k) {
            auto *ib = static_cast<CpuBufHandle *>(in_bufs[k]);
            if (!ib || !ib->storage || ib->storage->device != dev) return HE_INVALID;
            HemeSpec ls{};
            ls.op = HE_LEAF;
            ls.count = ib->storage->count;
            ls.dtype = ib->storage->dtype;
            slots[k] = heme::Slot{
                ls, static_cast<float *>(ib->storage->ptr),
                ib->storage->dtype, ib->storage->byte_size
            };
        }
        HemeSpec out_spec = *spec;
        out_spec.dtype = ob->storage->dtype;
        if (!heme::valid(out_spec, slots, in_count, 0, true, ob->storage->dtype)) return HE_INVALID;
        if (out_spec.count != ob->storage->count) return HE_INVALID;
        slots[in_count] = heme::Slot{
            out_spec, static_cast<float *>(ob->storage->ptr),
            ob->storage->dtype, ob->storage->byte_size
        };
        static thread_local CpuRuntime eager_rt;
        eager_rt.device = dev;
        eager_rt.math_mode = eager_math_mode;
        return eager_rt.compute_slot(slots, in_count);
    }

    static int host_alloc_pinned(int32_t dev, size_t byte_len, void **ptr_out) {
        if (dev < 0 || dev >= logical_device_count()) return HE_DEVICE;
        return heme::PinnedHostAllocator::alloc(byte_len, ptr_out, true);
    }

    static int host_free_pinned(void *ptr) {
        return heme::PinnedHostAllocator::free_ptr(ptr);
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim,
                             void **dl_managed_out) {
        auto *h = static_cast<CpuBufHandle *>(buf);
        if (!h || !h->storage) return HE_INVALID;
        return heme::dlpack_export_box(h->storage, h->storage->ptr, kDLCPU, h->storage->device,
                                       h->storage->dtype, h->storage->count, shape, ndim, true,
                                       dl_managed_out);
    }

    static int dlpack_import(int32_t dev, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        if (dev < 0 || dev >= logical_device_count()) return HE_DEVICE;
        auto *mt = static_cast<DLManagedTensor *>(dl_managed);
        if (!mt) return HE_INVALID;
        const DLTensor &t = mt->dl_tensor;
        if (t.device.device_type != kDLCPU && t.device.device_type != kDLCUDAHost) {
            return HE_UNSUPPORTED;
        }
        uint32_t dt = 0;
        uint64_t count = 0, bytes = 0;
        HE_TRY(heme::dlpack_parse_import(mt, dt, count, bytes));
        auto st = std::make_shared<CpuBufStorage>();
        st->device = dev;
        st->ptr = t.data ? static_cast<void *>(static_cast<uint8_t *>(t.data) + t.byte_offset) : nullptr;
        st->count = count;
        st->dtype = dt;
        st->byte_size = bytes;
        st->kind = CpuBufKind::ImportedDlpack;
        st->dl_owner = mt;
        auto *h = new (std::nothrow) CpuBufHandle{std::move(st)};
        if (!h) {
            st->dl_owner = nullptr;
            return HE_ALLOC;
        }
        *buf_out = h;
        *count_out = count;
        *dtype_out = dt;
        return HE_OK;
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        auto *h = static_cast<CpuBufHandle *>(buf);
        if (!h || !h->storage || *len_inout < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        auto &reg = CpuIpcRegistry::instance();
        uint64_t id = 0;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (h->storage->ipc_id == 0) {
                h->storage->ipc_id = reg.next_id.fetch_add(1, std::memory_order_relaxed);
                reg.entries[h->storage->ipc_id] = h->storage;
            }
            id = h->storage->ipc_id;
        }
        uint64_t pid_u64 = 0;
#if defined(__unix__) || defined(__APPLE__)
        pid_u64 = static_cast<uint64_t>(getpid());
        // Also publish a POSIX shared-memory object for cross-process consumers.
        if (h->storage->shm_name.empty() && h->storage->byte_size > 0) {
            char name_buf[40]{};
            std::snprintf(name_buf, sizeof(name_buf), "/heme_cpu_%llu_%llu",
                          static_cast<unsigned long long>(pid_u64),
                          static_cast<unsigned long long>(id));
            int fd = shm_open(name_buf, O_CREAT | O_RDWR, 0600);
            if (fd >= 0) {
                const size_t len = static_cast<size_t>(h->storage->byte_size);
                if (ftruncate(fd, static_cast<off_t>(len)) == 0) {
                    void *mp = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    if (mp != MAP_FAILED) {
                        std::memcpy(mp, h->storage->ptr, len);
                        munmap(mp, len);
                        h->storage->shm_name = name_buf;
                        h->storage->shm_pid = pid_u64;
                    }
                }
                close(fd);
            }
        }
#endif
        std::memset(handle_out, 0, HEME_IPC_HANDLE_SIZE);
        static const char kMagic[8] = {'H', 'E', 'C', 'P', 'U', 'S', 'H', 'M'};
        std::memcpy(handle_out, kMagic, 8);
        std::memcpy(handle_out + 8, &id, sizeof(id));
        std::memcpy(handle_out + 16, &pid_u64, sizeof(pid_u64));
        if (!h->storage->shm_name.empty()) {
            const size_t nlen = std::min<size_t>(h->storage->shm_name.size(), 39);
            std::memcpy(handle_out + 24, h->storage->shm_name.data(), nlen);
        }
        *len_inout = HEME_IPC_HANDLE_SIZE;
        return HE_OK;
    }

    static int ipc_import_handle(int32_t dev, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if (dev < 0 || dev >= logical_device_count()) return HE_DEVICE;
        if (len < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        static const char kMagic[8] = {'H', 'E', 'C', 'P', 'U', 'S', 'H', 'M'};
        if (std::memcmp(handle, kMagic, 8) != 0) return HE_INVALID;
        uint64_t id = 0, pid_u64 = 0;
        std::memcpy(&id, handle + 8, sizeof(id));
        std::memcpy(&pid_u64, handle + 16, sizeof(pid_u64));
        uint64_t bytes = 0;
        if (!heme::dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;

        // Same-process live alias fast path.
        std::shared_ptr<CpuBufStorage> storage;
        uint64_t own_pid = 0;
#if defined(__unix__) || defined(__APPLE__)
        own_pid = static_cast<uint64_t>(getpid());
#endif
        if (pid_u64 == own_pid) { // every process counts its ids from 1
            auto &reg = CpuIpcRegistry::instance();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto it = reg.entries.find(id);
            if (it != reg.entries.end()) storage = it->second.lock();
        }
        if (storage) {
            if (storage->byte_size != bytes) return HE_INVALID;
            auto *h = new (std::nothrow) CpuBufHandle{std::move(storage)};
            if (!h) return HE_ALLOC;
            *buf_out = h;
            return HE_OK;
        }
#if defined(__unix__) || defined(__APPLE__)
        // Cross-process POSIX shared-memory mapping path.
        char name_buf[40]{};
        std::memcpy(name_buf, handle + 24, 39);
        name_buf[39] = '\0';
        if (name_buf[0] == '/' && bytes > 0) {
            int fd = shm_open(name_buf, O_RDWR, 0600);
            if (fd >= 0) {
                void *mp = mmap(nullptr, static_cast<size_t>(bytes),
                                PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (mp != MAP_FAILED) {
                    auto st = std::make_shared<CpuBufStorage>();
                    st->device = dev;
                    st->ptr = mp;
                    st->count = count;
                    st->dtype = dtype;
                    st->byte_size = bytes;
                    st->mapped_len = static_cast<size_t>(bytes);
                    st->kind = CpuBufKind::PosixShm;
                    st->shm_name = name_buf;
                    auto *h = new (std::nothrow) CpuBufHandle{std::move(st)};
                    if (!h) return HE_ALLOC;
                    *buf_out = h;
                    return HE_OK;
                }
            }
        }
#endif
        return HE_INVALID;
    }

    // --- Compute operations ---

    float quantize_gemm_operand(float v) const {
        if (math_mode == HE_MATH_TF32) return heme::f32_round_tf32(v);
        if (math_mode == HE_MATH_FP16) return heme::f16_to_f32(heme::f32_to_f16_rne(v));
        if (math_mode == HE_MATH_BF16) return heme::bf16_to_f32(heme::f32_to_bf16_rne(v));
        if (math_mode == HE_MATH_FP8_E4M3) return heme::f8_e4m3_to_f32(heme::f32_to_f8_e4m3_rne(v));
        if (math_mode == HE_MATH_FP8_E5M2) return heme::f8_e5m2_to_f32(heme::f32_to_f8_e5m2_rne(v));
        return v;
    }

    int compute_cast(const heme::Slot &src, const heme::Slot &dst) {
        const uint64_t n = dst.spec.count;
        if (heme::is_quant_dtype(src.dtype)) {
            std::vector<float> tmp(static_cast<size_t>(n));
            dequant_block_to_f32(src.dtype, static_cast<const uint8_t *>(src.raw()), n, tmp.data());
            CpuThreadPool::instance().parallel_for(n, 4096, [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; ++i) {
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, i, tmp[static_cast<size_t>(i)]);
                }
            });
            return HE_OK;
        }
        if (heme::is_signed_int_dtype(src.dtype)) {
            CpuThreadPool::instance().parallel_for(n, 4096, [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; ++i) {
                    heme::store_i64_as_scalar(dst.raw(), dst.dtype, i,
                                              heme::load_scalar_as_i64(src.raw(), src.dtype, i));
                }
            });
            return HE_OK;
        }
        if (heme::is_unsigned_int_dtype(src.dtype) || src.dtype == HE_DTYPE_BOOL) {
            CpuThreadPool::instance().parallel_for(n, 4096, [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; ++i) {
                    heme::store_u64_as_scalar(dst.raw(), dst.dtype, i,
                                              heme::load_scalar_as_u64(src.raw(), src.dtype, i));
                }
            });
            return HE_OK;
        }
        if (src.dtype == HE_DTYPE_F64 || dst.dtype == HE_DTYPE_F64 || heme::is_int_dtype(dst.dtype)) {
            CpuThreadPool::instance().parallel_for(n, 4096, [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; ++i) {
                    heme::store_f64_as_scalar(dst.raw(), dst.dtype, i,
                                              heme::load_scalar_as_f64(src.raw(), src.dtype, i));
                }
            });
            return HE_OK;
        }
        CpuThreadPool::instance().parallel_for(n, 4096, [&](uint64_t a, uint64_t b) {
            for (uint64_t i = a; i < b; ++i) {
                heme::store_f32_as_scalar(dst.raw(), dst.dtype, i,
                                          heme::load_scalar_as_f32(src.raw(), src.dtype, i));
            }
        });
        return HE_OK;
    }

    int compute_qmatmul(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sa = slots[s.a];
        const auto &sb = slots[s.b];
        const uint64_t M = s.rows, N = s.cols, K = s.inner;

        if (s.flags == HE_QUANT_W8A8) {
            const auto &sc = slots[s.c];
            const auto *pa = static_cast<const int8_t *>(sa.raw());
            const auto *pb = static_cast<const int8_t *>(sb.raw());
            const auto *scales = static_cast<const float *>(sc.raw());
            const bool per_channel = (sc.spec.count == M + N);
            CpuThreadPool::instance().parallel_for(M * N, 64, [&](uint64_t idx0, uint64_t idx1) {
                for (uint64_t idx = idx0; idx < idx1; ++idx) {
                    const uint64_t m = idx / N;
                    const uint64_t n = idx % N;
                    const float sa_m = per_channel ? scales[m] : scales[0];
                    const float sb_n = per_channel ? scales[M + n] : scales[1];
                    const int64_t acc = simd_dot_i8(pa + m * K, pb + n * K, K);
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, idx,
                                              static_cast<float>(acc) * sa_m * sb_n);
                }
            });
            return HE_OK;
        }

        std::vector<float> act(static_cast<size_t>(M * K));
        if (sa.dtype == HE_DTYPE_F32) {
            std::memcpy(act.data(), sa.raw(), static_cast<size_t>(M * K) * sizeof(float));
        } else {
            CpuThreadPool::instance().parallel_for(M * K, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    act[static_cast<size_t>(i)] = heme::load_scalar_as_f32(sa.raw(), sa.dtype, i);
                }
            });
        }
        std::vector<float> w(static_cast<size_t>(N * K));
        if (s.flags == HE_QUANT_Q4_0 || s.flags == HE_QUANT_Q8_0 || s.flags == HE_QUANT_W4A16_NF4) {
            dequant_block_to_f32(sb.dtype, static_cast<const uint8_t *>(sb.raw()), N * K, w.data());
        } else {
            const auto &sc = slots[s.c];
            const auto *pb = static_cast<const uint8_t *>(sb.raw());
            const auto *scales = static_cast<const float *>(sc.raw());
            const uint64_t gs = s.left[0] ? s.left[0] : K;
            const uint64_t ng = K / gs;
            CpuThreadPool::instance().parallel_for(N, 8, [&](uint64_t n0, uint64_t n1) {
                for (uint64_t n = n0; n < n1; ++n) {
                    for (uint64_t k = 0; k < K; ++k) {
                        const uint8_t byte = pb[n * (K >> 1) + (k >> 1)];
                        const int nib = ((k & 1ULL) == 0 ? (byte & 0x0Fu) : (byte >> 4)) - 8;
                        w[static_cast<size_t>(n * K + k)] = static_cast<float>(nib) * scales[n * ng + k / gs];
                    }
                }
            });
        }
        CpuThreadPool::instance().parallel_for(M * N, 64, [&](uint64_t idx0, uint64_t idx1) {
            for (uint64_t idx = idx0; idx < idx1; ++idx) {
                const uint64_t m = idx / N;
                const uint64_t n = idx % N;
                const float v = simd_dot_f32(act.data() + m * K, w.data() + n * K, K);
                heme::store_f32_as_scalar(dst.raw(), dst.dtype, idx, v);
            }
        });
        return HE_OK;
    }

    int compute_conv3d(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sx = slots[s.a];
        const auto &sw = slots[s.b];
        const bool has_bias = (s.flags & 1ULL) != 0;
        const uint64_t N = s.dims[0], D = s.dims[1], H = s.dims[2], W = s.dims[3], C_in = s.dims[4];
        const uint64_t out_D = s.dims[5], out_H = s.dims[6], out_W = s.dims[7], C_out = s.dims[8];
        const uint64_t kD = s.left[0], kH = s.left[1], kW = s.left[2];
        const uint64_t sd = s.left[3], sh = s.left[4], sw_s = s.left[5];
        const uint64_t pd = s.left[6], ph = s.left[7], pw = s.left[8];
        const uint64_t dd = s.left[9] ? s.left[9] : 1;
        const uint64_t dh = s.left[10] ? s.left[10] : 1;
        const uint64_t dw = s.left[11] ? s.left[11] : 1;
        const uint64_t groups = s.left[12] ? s.left[12] : 1;
        const uint64_t c_in_g = C_in / groups;
        const uint64_t c_out_g = C_out / groups;
        const uint64_t total_vox = N * out_D * out_H * out_W;

        CpuThreadPool::instance().parallel_for(total_vox, 8, [&](uint64_t v0, uint64_t v1) {
            for (uint64_t v = v0; v < v1; ++v) {
                const uint64_t ow = v % out_W;
                uint64_t rem = v / out_W;
                const uint64_t oh = rem % out_H;
                rem /= out_H;
                const uint64_t od = rem % out_D;
                const uint64_t n = rem / out_D;
                const uint64_t out_base = v * C_out;
                for (uint64_t oc = 0; oc < C_out; ++oc) {
                    const uint64_t g = oc / c_out_g;
                    const uint64_t ic_base = g * c_in_g;
                    double sum = has_bias
                        ? static_cast<double>(heme::load_scalar_as_f32(slots[s.c].raw(), slots[s.c].dtype, oc))
                        : 0.0;
                    for (uint64_t kd = 0; kd < kD; ++kd) {
                        const uint64_t id_p = od * sd + kd * dd;
                        if (id_p < pd || id_p - pd >= D) continue;
                        const uint64_t id = id_p - pd;
                        for (uint64_t kh = 0; kh < kH; ++kh) {
                            const uint64_t ih_p = oh * sh + kh * dh;
                            if (ih_p < ph || ih_p - ph >= H) continue;
                            const uint64_t ih = ih_p - ph;
                            for (uint64_t kw = 0; kw < kW; ++kw) {
                                const uint64_t iw_p = ow * sw_s + kw * dw;
                                if (iw_p < pw || iw_p - pw >= W) continue;
                                const uint64_t iw = iw_p - pw;
                                const uint64_t x_base =
                                    (((n * D + id) * H + ih) * W + iw) * C_in + ic_base;
                                const uint64_t w_k_base = ((kd * kH + kh) * kW + kw) * c_in_g;
                                for (uint64_t ic = 0; ic < c_in_g; ++ic) {
                                    const float xv = heme::load_scalar_as_f32(sx.raw(), sx.dtype, x_base + ic);
                                    const float wv = heme::load_scalar_as_f32(sw.raw(), sw.dtype, (w_k_base + ic) * C_out + oc);
                                    sum += static_cast<double>(xv) * static_cast<double>(wv);
                                }
                            }
                        }
                    }
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, out_base + oc, static_cast<float>(sum));
                }
            }
        });
        return HE_OK;
    }

    int compute_grouped_gemm(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sx = slots[s.a];
        const auto &sw = slots[s.b];
        const auto &soff = slots[s.c];
        const uint64_t E = s.dims[0], total_tokens = s.rows, N = s.cols, K = s.inner;
        const bool trans_b = (s.flags & 1ULL) != 0;

        for (uint64_t i = 0; i < s.count; ++i) heme::store_f32_as_scalar(dst.raw(), dst.dtype, i, 0.0f);

        std::vector<std::pair<uint64_t, uint64_t>> ranges(static_cast<size_t>(E));
        for (uint64_t e = 0; e < E; ++e) {
            const int64_t start_i = heme::load_index_i64(soff.raw(), soff.dtype, e);
            const int64_t end_i = heme::load_index_i64(soff.raw(), soff.dtype, e + 1);
            if (start_i < 0 || end_i < start_i || static_cast<uint64_t>(end_i) > total_tokens) {
                return HE_INVALID;
            }
            ranges[static_cast<size_t>(e)] = {static_cast<uint64_t>(start_i), static_cast<uint64_t>(end_i)};
        }

        const bool fast_f32 = (sx.dtype == HE_DTYPE_F32 && sw.dtype == HE_DTYPE_F32 && dst.dtype == HE_DTYPE_F32);
        CpuThreadPool::instance().parallel_for(E, 1, [&](uint64_t e0, uint64_t e1) {
            for (uint64_t e = e0; e < e1; ++e) {
                const uint64_t t0 = ranges[static_cast<size_t>(e)].first;
                const uint64_t t1 = ranges[static_cast<size_t>(e)].second;
                if (t0 >= t1) continue;
                const uint64_t w_base = e * K * N;
                if (fast_f32 && !trans_b) {
                    run_sgemm(t1 - t0, N, K, sx.data + t0 * K, sw.data + w_base, dst.data + t0 * N);
                    continue;
                }
                if (fast_f32 && trans_b) {
                    for (uint64_t t = t0; t < t1; ++t) {
                        for (uint64_t n = 0; n < N; ++n) {
                            dst.data[t * N + n] = simd_dot_f32(sx.data + t * K, sw.data + w_base + n * K, K);
                        }
                    }
                    continue;
                }
                for (uint64_t t = t0; t < t1; ++t) {
                    for (uint64_t n = 0; n < N; ++n) {
                        double sum = 0.0;
                        for (uint64_t k = 0; k < K; ++k) {
                            const float xv = heme::load_scalar_as_f32(sx.raw(), sx.dtype, t * K + k);
                            const uint64_t wi = trans_b ? (w_base + n * K + k) : (w_base + k * N + n);
                            const float wv = heme::load_scalar_as_f32(sw.raw(), sw.dtype, wi);
                            sum += static_cast<double>(xv) * static_cast<double>(wv);
                        }
                        heme::store_f32_as_scalar(dst.raw(), dst.dtype, t * N + n, static_cast<float>(sum));
                    }
                }
            }
        });
        return HE_OK;
    }

    int compute_paged_attn(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sq = slots[s.a];
        const auto &skv = slots[s.b];
        const auto &smeta = slots[s.c];
        const uint64_t num_seqs = s.dims[0], Hq = s.dims[1], Hkv = s.dims[2], Dh = s.dims[3];
        const uint64_t num_blocks = s.dims[4], blk_sz = s.dims[5], max_blks = s.dims[6];
        const uint64_t window = s.dims[7];
        const float scale = s.flags ? heme::bits_to_float(static_cast<uint32_t>(s.flags))
                                    : (1.0f / std::sqrt(static_cast<float>(Dh)));
        const uint64_t group = Hq / Hkv;
        const uint64_t kv_plane_stride = Hkv * blk_sz * Dh;
        const uint64_t kv_block_stride = 2ULL * kv_plane_stride;

        // Validate metadata up front.
        std::vector<uint64_t> ctx_lens(static_cast<size_t>(num_seqs));
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const int64_t ctx_i = heme::load_index_i64(smeta.raw(), smeta.dtype, seq);
            if (ctx_i < 0 || static_cast<uint64_t>(ctx_i) > max_blks * blk_sz) return HE_INVALID;
            ctx_lens[static_cast<size_t>(seq)] = static_cast<uint64_t>(ctx_i);
            const uint64_t start_tok = (window > 0 && ctx_lens[static_cast<size_t>(seq)] > window)
                ? (ctx_lens[static_cast<size_t>(seq)] - window) : 0;
            for (uint64_t tok = start_tok; tok < ctx_lens[static_cast<size_t>(seq)]; ++tok) {
                const uint64_t lblk = tok / blk_sz;
                const int64_t pblk_i = heme::load_index_i64(smeta.raw(), smeta.dtype, num_seqs + seq * max_blks + lblk);
                if (pblk_i < 0 || static_cast<uint64_t>(pblk_i) >= num_blocks) return HE_INVALID;
            }
        }

        const bool fast_f32 = (sq.dtype == HE_DTYPE_F32 && skv.dtype == HE_DTYPE_F32);
        CpuThreadPool::instance().parallel_for(num_seqs * Hq, 1, [&](uint64_t sh0, uint64_t sh1) {
            std::vector<float> q_buf(static_cast<size_t>(Dh));
            std::vector<float> kv_buf(static_cast<size_t>(Dh));
            std::vector<float> acc(static_cast<size_t>(Dh));
            for (uint64_t sh = sh0; sh < sh1; ++sh) {
                const uint64_t seq = sh / Hq;
                const uint64_t h = sh % Hq;
                const uint64_t h_kv = h / group;
                const uint64_t q_base = sh * Dh;
                const uint64_t ctx_len = ctx_lens[static_cast<size_t>(seq)];
                if (ctx_len == 0) {
                    for (uint64_t d = 0; d < Dh; ++d) heme::store_f32_as_scalar(dst.raw(), dst.dtype, q_base + d, 0.0f);
                    continue;
                }
                const float *qp = fast_f32 ? (sq.data + q_base) : q_buf.data();
                if (!fast_f32) {
                    for (uint64_t d = 0; d < Dh; ++d) q_buf[static_cast<size_t>(d)] = heme::load_scalar_as_f32(sq.raw(), sq.dtype, q_base + d);
                }
                const uint64_t start_tok = (window > 0 && ctx_len > window) ? (ctx_len - window) : 0;
                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);
                // Online FlashDecoding softmax loop over paged KV blocks.
                for (uint64_t tok = start_tok; tok < ctx_len; ++tok) {
                    const uint64_t lblk = tok / blk_sz;
                    const uint64_t boff = tok % blk_sz;
                    const uint64_t pblk = static_cast<uint64_t>(heme::load_index_i64(
                        smeta.raw(), smeta.dtype, num_seqs + seq * max_blks + lblk));
                    const uint64_t k_base = pblk * kv_block_stride + (h_kv * blk_sz + boff) * Dh;
                    const float *kp = fast_f32 ? (skv.data + k_base) : kv_buf.data();
                    if (!fast_f32) {
                        for (uint64_t d = 0; d < Dh; ++d) kv_buf[static_cast<size_t>(d)] = heme::load_scalar_as_f32(skv.raw(), skv.dtype, k_base + d);
                    }
                    const float sc = simd_dot_f32(qp, kp, Dh) * scale;
                    const float m_new = std::max(m_i, sc);
                    const float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
                    const float p = (sc == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(sc - m_new);
                    if (alpha != 1.0f) {
                        for (uint64_t d = 0; d < Dh; ++d) acc[static_cast<size_t>(d)] *= alpha;
                    }
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                    const uint64_t v_base = pblk * kv_block_stride + kv_plane_stride + (h_kv * blk_sz + boff) * Dh;
                    const float *vp = fast_f32 ? (skv.data + v_base) : kv_buf.data();
                    if (!fast_f32) {
                        for (uint64_t d = 0; d < Dh; ++d) kv_buf[static_cast<size_t>(d)] = heme::load_scalar_as_f32(skv.raw(), skv.dtype, v_base + d);
                    }
                    simd_axpy_f32(p, vp, acc.data(), Dh);
                }
                const float inv_l = 1.0f / l_i;
                for (uint64_t d = 0; d < Dh; ++d) {
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, q_base + d, acc[static_cast<size_t>(d)] * inv_l);
                }
            }
        });
        return HE_OK;
    }

    int compute_flash_attn_varlen(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sq = slots[s.a];
        const auto &skv = slots[s.b];
        const auto &scu = slots[s.c];
        const uint64_t num_seqs = s.dims[0];
        const uint64_t Hq = s.dims[2], Hkv = s.dims[3], Dh = s.dims[4];
        const uint64_t total_q = s.dims[5], total_k = s.dims[6], window = s.dims[7];
        const uint32_t scale_bits = static_cast<uint32_t>(s.flags & 0xffffffffULL);
        const float scale = scale_bits ? heme::bits_to_float(scale_bits)
                                       : (1.0f / std::sqrt(static_cast<float>(Dh)));
        const bool causal = ((s.flags >> 32) & 1ULL) != 0;
        const float dropout_p = heme::bits_to_float(static_cast<uint32_t>(s.left[0] & 0xffffffffULL));
        const uint64_t dropout_seed = s.left[1];
        const float drop_scale = (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;
        const uint64_t group = Hq / Hkv;
        const uint64_t kv_plane = total_k * Hkv * Dh;

        struct SeqSpan { uint64_t qs, qe, ks, ke; };
        std::vector<SeqSpan> spans(static_cast<size_t>(num_seqs));
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const int64_t qs = heme::load_index_i64(scu.raw(), scu.dtype, seq);
            const int64_t qe = heme::load_index_i64(scu.raw(), scu.dtype, seq + 1);
            const int64_t ks = heme::load_index_i64(scu.raw(), scu.dtype, num_seqs + 1 + seq);
            const int64_t ke = heme::load_index_i64(scu.raw(), scu.dtype, num_seqs + 1 + seq + 1);
            if (qs < 0 || qe < qs || static_cast<uint64_t>(qe) > total_q ||
                ks < 0 || ke < ks || static_cast<uint64_t>(ke) > total_k) {
                return HE_INVALID;
            }
            spans[static_cast<size_t>(seq)] = {
                static_cast<uint64_t>(qs), static_cast<uint64_t>(qe),
                static_cast<uint64_t>(ks), static_cast<uint64_t>(ke)
            };
        }
        if (dst.byte_size > 0) std::memset(dst.raw(), 0, static_cast<size_t>(dst.byte_size));

        const bool fast_f32 = (sq.dtype == HE_DTYPE_F32 && skv.dtype == HE_DTYPE_F32);
        CpuThreadPool::instance().parallel_for(num_seqs * Hq, 1, [&](uint64_t sh0, uint64_t sh1) {
            std::vector<float> q_buf(static_cast<size_t>(Dh));
            std::vector<float> kv_buf(static_cast<size_t>(Dh));
            std::vector<float> acc(static_cast<size_t>(Dh));
            for (uint64_t sh = sh0; sh < sh1; ++sh) {
                const uint64_t seq = sh / Hq;
                const uint64_t h = sh % Hq;
                const uint64_t h_kv = h / group;
                const auto sp = spans[static_cast<size_t>(seq)];
                const uint64_t Tq = sp.qe - sp.qs;
                const uint64_t Tk = sp.ke - sp.ks;
                if (Tq == 0 || Tk == 0) continue;
                const uint64_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0ULL;

                for (uint64_t qr = 0; qr < Tq; ++qr) {
                    const uint64_t q_pos = qr + k_offset;
                    const uint64_t q_base = ((sp.qs + qr) * Hq + h) * Dh;
                    const float *qp = fast_f32 ? (sq.data + q_base) : q_buf.data();
                    if (!fast_f32) {
                        for (uint64_t d = 0; d < Dh; ++d) q_buf[static_cast<size_t>(d)] = heme::load_scalar_as_f32(sq.raw(), sq.dtype, q_base + d);
                    }
                    float m_i = -std::numeric_limits<float>::infinity();
                    float l_i = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (uint64_t kr = 0; kr < Tk; ++kr) {
                        if (causal && kr > q_pos) break;
                        if (window > 0) {
                            if (kr + window <= q_pos) continue;
                            if (!causal && q_pos + window <= kr) continue;
                        }
                        const uint64_t k_base = ((sp.ks + kr) * Hkv + h_kv) * Dh;
                        const float *kp = fast_f32 ? (skv.data + k_base) : kv_buf.data();
                        if (!fast_f32) {
                            for (uint64_t d = 0; d < Dh; ++d) kv_buf[static_cast<size_t>(d)] = heme::load_scalar_as_f32(skv.raw(), skv.dtype, k_base + d);
                        }
                        const float sc = simd_dot_f32(qp, kp, Dh) * scale;
                        const float m_new = std::max(m_i, sc);
                        const float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
                        float p = (sc == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(sc - m_new);
                        if (alpha != 1.0f) {
                            for (uint64_t d = 0; d < Dh; ++d) acc[static_cast<size_t>(d)] *= alpha;
                        }
                        l_i = l_i * alpha + p;
                        m_i = m_new;
                        if (dropout_p > 0.0f) {
                            const float u = heme::philox_uniform(dropout_seed, seq * Hq + h, qr * Tk + kr);
                            p = (u < dropout_p) ? 0.0f : (p * drop_scale);
                        }
                        if (p == 0.0f) continue;
                        const uint64_t v_base = kv_plane + ((sp.ks + kr) * Hkv + h_kv) * Dh;
                        const float *vp = fast_f32 ? (skv.data + v_base) : kv_buf.data();
                        if (!fast_f32) {
                            for (uint64_t d = 0; d < Dh; ++d) kv_buf[static_cast<size_t>(d)] = heme::load_scalar_as_f32(skv.raw(), skv.dtype, v_base + d);
                        }
                        simd_axpy_f32(p, vp, acc.data(), Dh);
                    }
                    if (std::isinf(m_i)) continue;
                    const float inv_l = 1.0f / l_i;
                    for (uint64_t d = 0; d < Dh; ++d) {
                        heme::store_f32_as_scalar(dst.raw(), dst.dtype, q_base + d, acc[static_cast<size_t>(d)] * inv_l);
                    }
                }
            }
        });
        return HE_OK;
    }

    int compute_custom(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        if (s.flags == 0 || s.flags > custom_ops.size()) return HE_INVALID;
        const auto &entry = custom_ops[static_cast<size_t>(s.flags - 1)];
        const bool has_a = heme::has_a_operand(s);
        const bool has_b = heme::has_b_operand(s);
        const bool has_c = heme::has_c_operand(s);
        HemeCustomOpArgs args{};
        args.spec = &s;
        args.a = has_a ? slots[s.a].raw() : nullptr;
        args.b = has_b ? slots[s.b].raw() : nullptr;
        args.c = has_c ? slots[s.c].raw() : nullptr;
        args.out = dst.raw();
        args.a_dtype = has_a ? slots[s.a].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.b_dtype = has_b ? slots[s.b].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.c_dtype = has_c ? slots[s.c].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.out_dtype = dst.dtype;
        args.a_count = has_a ? slots[s.a].spec.count : 0;
        args.b_count = has_b ? slots[s.b].spec.count : 0;
        args.c_count = has_c ? slots[s.c].spec.count : 0;
        args.stream = nullptr;
        args.device = device;
        return entry.fn(&args, entry.user_data);
    }

    template <typename T, typename LoadFn, typename StoreFn, typename UnaryFn, typename BinaryFn>
    int compute_exact_typed(const heme::Slot *slots, uint64_t idx,
                            LoadFn &&load_fn, StoreFn &&store_fn,
                            UnaryFn &&unary_fn, BinaryFn &&binary_fn, bool is_float_mode) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        const auto &sa = slots[s.a];
        auto load_a = [&](uint64_t k) -> T { return load_fn(sa.raw(), sa.dtype, k); };
        auto store_d = [&](uint64_t k, T v) { store_fn(dst.raw(), dst.dtype, k, v); };

        if (s.op == HE_MATMUL) {
            const auto &sb = slots[s.b];
            if constexpr (std::is_same_v<T, double>) {
                if (sa.dtype == HE_DTYPE_F64 && sb.dtype == HE_DTYPE_F64 && dst.dtype == HE_DTYPE_F64) {
                    const uint64_t M = s.rows, N = s.cols, K = s.inner;
                    const uint64_t batches = s.count / (M * N);
                    const auto *pa = static_cast<const double *>(sa.raw());
                    const auto *pb = static_cast<const double *>(sb.raw());
                    auto *po = static_cast<double *>(dst.raw());
                    const auto layout = batches == 1 ? heme::BatchLayout::Paired : heme::batch_layout(s);
                    if (batches == 1) { run_dgemm(M, N, K, pa, pb, po); return HE_OK; }
                    if (layout == heme::BatchLayout::SharedRight) { run_dgemm(batches * M, N, K, pa, pb, po); return HE_OK; }
                    for (uint64_t b = 0; b < batches; ++b) {
                        const double *lhs = pa + heme::offset(s, b, s.left) * M * K;
                        const double *rhs = pb + heme::offset(s, b, s.right) * K * N;
                        run_dgemm(M, N, K, lhs, rhs, po + b * M * N);
                    }
                    return HE_OK;
                }
            }
            CpuThreadPool::instance().parallel_for(s.count, 1024, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto batch = i / (s.rows * s.cols);
                    const auto lhs = heme::offset(s, batch, s.left) * s.rows + (i / s.cols) % s.rows;
                    const auto rhs = heme::offset(s, batch, s.right) * s.inner;
                    T sum = static_cast<T>(0);
                    for (uint64_t k = 0; k < s.inner; ++k) {
                        const T av = load_a(lhs * s.inner + k);
                        const T bv = load_fn(sb.raw(), sb.dtype, (rhs + k) * s.cols + i % s.cols);
                        sum = binary_fn(HE_ADD, sum, binary_fn(HE_MUL, av, bv));
                    }
                    store_d(i, sum);
                }
            });
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            CpuThreadPool::instance().parallel_for(s.count, 256, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto start = heme::row_start(s, i);
                    T sum = static_cast<T>(0);
                    for (uint64_t j = 0; j < s.cols; ++j) sum = binary_fn(HE_ADD, sum, load_a(start + j * s.inner));
                    if (s.op == HE_SUM) store_d(i, sum);
                    else if (is_float_mode) heme::store_f64_as_scalar(dst.raw(), dst.dtype, i, static_cast<double>(sum) / static_cast<double>(s.cols));
                    else store_d(i, static_cast<T>(sum / static_cast<T>(s.cols)));
                }
            });
            return HE_OK;
        }
        if (s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) {
            const bool is_max = s.op == HE_REDUCE_MAX;
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                T best = load_a(start);
                for (uint64_t j = 1; j < s.cols; ++j) {
                    const T v = load_a(start + j * s.inner);
                    if (is_float_mode) {
                        if (best != best) continue;
                        if (v != v) { best = v; continue; }
                    }
                    if (is_max ? (v > best) : (v < best)) best = v;
                }
                store_d(i, best);
            }
            return HE_OK;
        }
        if (s.op == HE_REDUCE_PROD) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                T acc = static_cast<T>(1);
                for (uint64_t j = 0; j < s.cols; ++j) acc = binary_fn(HE_MUL, acc, load_a(start + j * s.inner));
                store_d(i, acc);
            }
            return HE_OK;
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) {
            const bool is_max = s.op == HE_ARGMAX;
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                uint64_t best_idx = 0;
                T best_val = load_a(start);
                for (uint64_t j = 1; j < s.cols; ++j) {
                    const T v = load_a(start + j * s.inner);
                    if (is_max ? (v > best_val) : (v < best_val)) { best_val = v; best_idx = j; }
                }
                heme::store_i64_as_scalar(dst.raw(), dst.dtype, i, static_cast<int64_t>(best_idx));
            }
            return HE_OK;
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            CpuThreadPool::instance().parallel_for(rows, 16, [&](uint64_t r0, uint64_t r1) {
                for (uint64_t row = r0; row < r1; ++row) {
                    const auto start = heme::row_start(s, row);
                    double peak = heme::load_scalar_as_f64(sa.raw(), sa.dtype, start);
                    for (uint64_t j = 1; j < s.cols; ++j) {
                        peak = std::max(peak, heme::load_scalar_as_f64(sa.raw(), sa.dtype, start + j * s.inner));
                    }
                    double sum = 0.0;
                    for (uint64_t j = 0; j < s.cols; ++j) {
                        sum += std::exp(heme::load_scalar_as_f64(sa.raw(), sa.dtype, start + j * s.inner) - peak);
                    }
                    const double lse = peak + std::log(sum);
                    for (uint64_t j = 0; j < s.cols; ++j) {
                        const auto pos = start + j * s.inner;
                        heme::store_f64_as_scalar(dst.raw(), dst.dtype, pos,
                                                  heme::load_scalar_as_f64(sa.raw(), sa.dtype, pos) - lse);
                    }
                }
            });
            return HE_OK;
        }
        if (s.op == HE_SELECT) {
            const auto &sb = slots[s.b];
            const auto &sc = slots[s.c];
            CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const bool cond = heme::is_float_dtype(sa.dtype)
                        ? (heme::load_scalar_as_f64(sa.raw(), sa.dtype, i) != 0.0)
                        : (heme::load_scalar_as_u64(sa.raw(), sa.dtype, i) != 0ULL);
                    store_d(i, cond ? load_fn(sb.raw(), sb.dtype, i) : load_fn(sc.raw(), sc.dtype, i));
                }
            });
            return HE_OK;
        }
        if (s.op == HE_SLICE) {
            const uint64_t src_axis = s.left[0], start = s.left[1], stride = s.left[2];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    const uint64_t src_off = (o * src_axis + start + j * stride) * s.inner;
                    const uint64_t dst_off = (o * s.cols + j) * s.inner;
                    for (uint64_t k = 0; k < s.inner; ++k) store_d(dst_off + k, load_a(src_off + k));
                }
            }
            return HE_OK;
        }
        if (s.op == HE_CONCAT) {
            const auto &sb = slots[s.b];
            const uint64_t a_len = s.left[0] * s.inner, b_len = s.left[1] * s.inner, out_len = a_len + b_len;
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t k = 0; k < a_len; ++k) store_d(o * out_len + k, load_a(o * a_len + k));
                for (uint64_t k = 0; k < b_len; ++k) store_d(o * out_len + a_len + k, load_fn(sb.raw(), sb.dtype, o * b_len + k));
            }
            return HE_OK;
        }
        if (s.op == HE_PAD) {
            const uint64_t src_axis = s.cols, before = s.left[0], mode = s.left[2];
            const uint64_t out_axis = src_axis + before + s.left[1];
            const float pad = heme::bits_to_float(static_cast<uint32_t>(s.flags));
            const float fill = is_float_mode ? pad : std::trunc(pad); // 0.5 is false
            for (uint64_t o = 0; o < s.rows; ++o) {
                const uint64_t sbase = o * src_axis * s.inner, dbase = o * out_axis * s.inner;
                for (uint64_t j = 0; j < out_axis; ++j) {
                    const uint64_t doff = dbase + j * s.inner;
                    if (j >= before && j < before + src_axis) {
                        const uint64_t soff = sbase + (j - before) * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) store_d(doff + k, load_a(soff + k));
                    } else if (mode == HE_PAD_CONSTANT) {
                        for (uint64_t k = 0; k < s.inner; ++k) heme::store_f32_as_scalar(dst.raw(), dst.dtype, doff + k, fill);
                    } else if (mode == HE_PAD_REFLECT) {
                        const uint64_t sj = j < before ? (before - j) : (src_axis - 2 - (j - before - src_axis));
                        const uint64_t soff = sbase + sj * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) store_d(doff + k, load_a(soff + k));
                    } else {
                        const uint64_t sj = j < before ? 0 : (src_axis - 1);
                        const uint64_t soff = sbase + sj * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) store_d(doff + k, load_a(soff + k));
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_GATHER_AXIS) {
            const auto &sb = slots[s.b];
            const uint64_t src_axis = s.left[0];
            for (uint64_t i = 0; i < s.count; ++i) {
                const uint64_t k = i % s.inner, o = (i / s.inner) / s.cols;
                uint64_t tidx = 0;
                store_d(i, heme::decode_index_typed(sb.raw(), sb.dtype, i, src_axis, tidx)
                               ? load_a((o * src_axis + tidx) * s.inner + k)
                               : static_cast<T>(0));
            }
            return HE_OK;
        }
        if (s.op == HE_SCATTER_ADD) {
            const auto &sb = slots[s.b], &sc = slots[s.c];
            const uint64_t dst_axis = s.left[0];
            for (uint64_t i = 0; i < s.count; ++i) store_d(i, load_a(i));
            const uint64_t work = s.rows * s.cols * s.inner;
            for (uint64_t i = 0; i < work; ++i) {
                const uint64_t k = i % s.inner, o = (i / s.inner) / s.cols;
                uint64_t tidx = 0;
                if (heme::decode_index_typed(sb.raw(), sb.dtype, i, dst_axis, tidx)) {
                    const uint64_t off = (o * dst_axis + tidx) * s.inner + k;
                    store_d(off, binary_fn(HE_ADD, load_fn(dst.raw(), dst.dtype, off),
                                           load_fn(sc.raw(), sc.dtype, i)));
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            const auto &sb = slots[s.b];
            const uint64_t src_axis = s.left[0];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    const uint64_t doff = (o * s.cols + j) * s.inner;
                    uint64_t tidx = 0;
                    if (heme::decode_index_typed(sb.raw(), sb.dtype, j, src_axis, tidx)) {
                        const uint64_t soff = (o * src_axis + tidx) * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) store_d(doff + k, load_a(soff + k));
                    } else {
                        for (uint64_t k = 0; k < s.inner; ++k) store_d(doff + k, static_cast<T>(0));
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            const auto &sb = slots[s.b], &sc = slots[s.c];
            const uint64_t dst_axis = s.left[0];
            for (uint64_t i = 0; i < s.count; ++i) store_d(i, load_a(i));
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    uint64_t tidx = 0;
                    if (heme::decode_index_typed(sb.raw(), sb.dtype, j, dst_axis, tidx)) {
                        const uint64_t doff = (o * dst_axis + tidx) * s.inner;
                        const uint64_t soff = (o * s.cols + j) * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) {
                            store_d(doff + k, binary_fn(HE_ADD, load_fn(dst.raw(), dst.dtype, doff + k),
                                                        load_fn(sc.raw(), sc.dtype, soff + k)));
                        }
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t src_axis = s.cols, k_val = s.left[0];
            const bool largest = s.flags != 0;
            auto better = [&](T va, uint64_t ia, T vb, uint64_t ib) -> bool {
                if (is_float_mode) {
                    const bool a_nan = (va != va), b_nan = (vb != vb);
                    if (a_nan && b_nan) return ia < ib;
                    if (a_nan) return false;
                    if (b_nan) return true;
                }
                if (va == vb) return ia < ib;
                return largest ? (va > vb) : (va < vb);
            };
            for (uint64_t o = 0; o < s.rows; ++o) {
                const uint64_t sbase = o * src_axis * s.inner, obase = o * k_val * s.inner;
                for (uint64_t m = 0; m < s.inner; ++m) {
                    bool has_prev = false;
                    T prev_val = static_cast<T>(0);
                    uint64_t prev_idx = 0;
                    for (uint64_t r = 0; r < k_val; ++r) {
                        bool found = false;
                        T best_val = static_cast<T>(0);
                        uint64_t best_idx = 0;
                        for (uint64_t j = 0; j < src_axis; ++j) {
                            const T v = load_a(sbase + j * s.inner + m);
                            if (has_prev && !better(prev_val, prev_idx, v, j)) continue;
                            if (!found || better(v, j, best_val, best_idx)) {
                                best_val = v; best_idx = j; found = true;
                            }
                        }
                        heme::store_i64_as_scalar(dst.raw(), dst.dtype, obase + r * s.inner + m,
                                                  static_cast<int64_t>(best_idx));
                        prev_val = best_val; prev_idx = best_idx; has_prev = true;
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            const float sv = heme::load_scalar_as_f32(sa.raw(), sa.dtype, 0);
            const float cv = heme::load_scalar_as_f32(slots[s.b].raw(), slots[s.b].dtype, 0);
            const uint64_t base = heme::rand_uniform_base(sv, cv);
            CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, i, heme::rand_uniform_value(base, i));
                }
            });
            return HE_OK;
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            CpuThreadPool::instance().parallel_for(s.count, 2048, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    heme::window_value_typed(s, i, sa.raw(), sa.dtype, dst.raw(), dst.dtype);
                }
            });
            return HE_OK;
        }
        if (heme::is_binary_op(s.op)) {
            const auto &sb = slots[s.b];
            CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    uint64_t la = 0, lb = 0;
                    heme::offsets(s, i, la, lb);
                    store_d(i, binary_fn(s.op, load_a(la), load_fn(sb.raw(), sb.dtype, lb)));
                }
            });
            return HE_OK;
        }
        CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
            for (uint64_t i = i0; i < i1; ++i) store_d(i, unary_fn(s.op, load_a(heme::offset(s, i, s.left))));
        });
        return HE_OK;
    }

    int compute_slot(const heme::Slot *slots, uint64_t idx) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.op == HE_CAST) return compute_cast(slots[s.a], dst);
        if (s.op == HE_QMATMUL) return compute_qmatmul(slots, idx);
        if (s.op == HE_CONV3D) return compute_conv3d(slots, idx);
        if (s.op == HE_GROUPED_GEMM) return compute_grouped_gemm(slots, idx);
        if (s.op == HE_PAGED_ATTN) return compute_paged_attn(slots, idx);
        if (s.op == HE_OP_FLASH_ATTN_VARLEN) return compute_flash_attn_varlen(slots, idx);
        if (s.op == HE_CUSTOM) return compute_custom(slots, idx);
        if (s.op == HE_COPY) {
            if (dst.byte_size > 0) std::memcpy(dst.raw(), slots[s.a].raw(), static_cast<size_t>(dst.byte_size));
            return HE_OK;
        }

        const bool has_a = heme::has_a_operand(s);
        const bool has_b = heme::has_b_operand(s);
        const bool has_c = heme::has_c_operand(s);
        const bool all_f32 =
            dst.dtype == HE_DTYPE_F32 &&
            (!has_a || slots[s.a].dtype == HE_DTYPE_F32) &&
            (!has_b || slots[s.b].dtype == HE_DTYPE_F32) &&
            (!has_c || slots[s.c].dtype == HE_DTYPE_F32);
        if (all_f32) {
            return compute_f32(s, has_a ? slots[s.a].data : nullptr,
                               has_b ? slots[s.b].data : nullptr,
                               has_c ? slots[s.c].data : nullptr, dst.data);
        }

        const bool is_idx_op = (s.op == HE_GATHER_AXIS || s.op == HE_SCATTER_ADD ||
                                s.op == HE_INDEX_SELECT || s.op == HE_INDEX_ADD);
        const bool is_cmp_op = (s.op >= HE_EQ && s.op <= HE_GE);
        const bool is_arg_op = (s.op == HE_ARGMAX || s.op == HE_ARGMIN || s.op == HE_TOPK_INDICES);
        const uint32_t dt_a = has_a ? slots[s.a].dtype : dst.dtype;
        const uint32_t dt_b = has_b ? slots[s.b].dtype : dst.dtype;
        const uint32_t dt_c = has_c ? slots[s.c].dtype : dst.dtype;

        auto val_dtype_is = [&](auto pred) {
            if (is_arg_op) return pred(dt_a);
            if (is_cmp_op) return pred(dt_a) || pred(dt_b);
            if (s.op == HE_SELECT) return pred(dst.dtype) || pred(dt_b) || pred(dt_c);
            if (is_idx_op) return pred(dst.dtype) || pred(dt_a) || (has_c && pred(dt_c));
            return pred(dst.dtype) || (has_a && pred(dt_a)) || (has_b && pred(dt_b)) ||
                   (has_c && pred(dt_c));
        };

        const bool any_f64 = val_dtype_is([](uint32_t dt) { return dt == HE_DTYPE_F64; });
        const bool any_float = val_dtype_is([](uint32_t dt) { return heme::is_float_dtype(dt); });
        const bool any_signed = val_dtype_is([](uint32_t dt) { return heme::is_signed_int_dtype(dt); });
        const bool any_unsigned =
            val_dtype_is([](uint32_t dt) { return heme::is_unsigned_int_dtype(dt) || dt == HE_DTYPE_BOOL; });

        if (!any_float && any_unsigned && !any_signed) {
            return compute_exact_typed<uint64_t>(
                slots, idx, heme::load_scalar_as_u64, heme::store_u64_as_scalar,
                heme::apply_unary_u64, heme::apply_binary_u64, false);
        }
        if (!any_float && (any_signed || any_unsigned)) {
            return compute_exact_typed<int64_t>(
                slots, idx, heme::load_scalar_as_i64, heme::store_i64_as_scalar,
                heme::apply_unary_i64, heme::apply_binary_i64, false);
        }
        if (any_f64 || is_idx_op || is_arg_op) {
            return compute_exact_typed<double>(
                slots, idx, heme::load_scalar_as_f64, heme::store_f64_as_scalar,
                heme::apply_unary_f64, heme::apply_binary_f64, true);
        }

        // Low-precision float storage (F16/BF16/FP8): unpack -> SIMD F32 compute -> pack.
        std::vector<float> tmp_a, tmp_b, tmp_c, tmp_out;
        auto unpack_in = [&](bool present, uint64_t sid, std::vector<float> &buf) -> const float * {
            if (!present) return nullptr;
            if (slots[sid].dtype == HE_DTYPE_F32) return slots[sid].data;
            buf.resize(static_cast<size_t>(slots[sid].spec.count));
            heme::host_unpack_floats(static_cast<const uint8_t *>(slots[sid].raw()),
                                     buf.size(), slots[sid].dtype, buf.data());
            return buf.data();
        };
        const float *pa = unpack_in(has_a, s.a, tmp_a);
        const float *pb = unpack_in(has_b, s.b, tmp_b);
        const float *pc = unpack_in(has_c, s.c, tmp_c);
        float *pout = dst.data;
        if (dst.dtype != HE_DTYPE_F32) {
            tmp_out.resize(static_cast<size_t>(s.count));
            pout = tmp_out.data();
        }
        HE_TRY(compute_f32(s, pa, pb, pc, pout));
        if (dst.dtype != HE_DTYPE_F32) {
            CpuThreadPool::instance().parallel_for(tmp_out.size(), 4096, [&](uint64_t k0, uint64_t k1) {
                for (uint64_t k = k0; k < k1; ++k) {
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, k, tmp_out[static_cast<size_t>(k)]);
                }
            });
        }
        return HE_OK;
    }

    int compute_f32(const HemeSpec &s, const float *a, const float *b, const float *c, float *out) {
        if (s.op == HE_MATMUL) {
            const uint64_t M = s.rows, N = s.cols, K = s.inner;
            const uint64_t lhs_sz = M * K, rhs_sz = K * N, dst_sz = M * N;
            const uint64_t batches = s.count / dst_sz;
            if (math_mode == HE_MATH_PEDANTIC_F32) {
                const auto layout = batches == 1 ? heme::BatchLayout::Paired : heme::batch_layout(s);
                if (batches == 1) { run_sgemm(M, N, K, a, b, out); return HE_OK; }
                if (layout == heme::BatchLayout::SharedRight) { run_sgemm(batches * M, N, K, a, b, out); return HE_OK; }
                if (batches >= 4 && M * N * K < 131072ULL) {
                    CpuThreadPool::instance().parallel_for(batches, 1, [&](uint64_t b0, uint64_t b1) {
                        for (uint64_t bi = b0; bi < b1; ++bi) {
                            const float *lhs = a + heme::offset(s, bi, s.left) * lhs_sz;
                            const float *rhs = b + heme::offset(s, bi, s.right) * rhs_sz;
                            run_sgemm(M, N, K, lhs, rhs, out + bi * dst_sz);
                        }
                    });
                } else {
                    for (uint64_t bi = 0; bi < batches; ++bi) {
                        const float *lhs = a + heme::offset(s, bi, s.left) * lhs_sz;
                        const float *rhs = b + heme::offset(s, bi, s.right) * rhs_sz;
                        run_sgemm(M, N, K, lhs, rhs, out + bi * dst_sz);
                    }
                }
                return HE_OK;
            }
            // Low-precision emulated math modes (TF32/FP16/BF16/FP8).
            std::vector<float> qa(static_cast<size_t>(batches == 1 ? lhs_sz : 0));
            std::vector<float> qb(static_cast<size_t>(batches == 1 ? rhs_sz : 0));
            if (batches == 1) {
                for (uint64_t i = 0; i < lhs_sz; ++i) qa[static_cast<size_t>(i)] = quantize_gemm_operand(a[i]);
                for (uint64_t i = 0; i < rhs_sz; ++i) qb[static_cast<size_t>(i)] = quantize_gemm_operand(b[i]);
                run_sgemm(M, N, K, qa.data(), qb.data(), out);
                return HE_OK;
            }
            CpuThreadPool::instance().parallel_for(s.count, 512, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto batch = i / dst_sz;
                    const auto lhs = heme::offset(s, batch, s.left) * M + (i / N) % M;
                    const auto rhs = heme::offset(s, batch, s.right) * K;
                    float sum = 0.0f;
                    for (uint64_t k = 0; k < K; ++k) {
                        sum += quantize_gemm_operand(a[lhs * K + k]) *
                               quantize_gemm_operand(b[(rhs + k) * N + i % N]);
                    }
                    out[i] = sum;
                }
            });
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            CpuThreadPool::instance().parallel_for(s.count, 256, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto start = heme::row_start(s, i);
                    double sum = 0.0;
                    for (uint64_t j = 0; j < s.cols; ++j) sum += a[start + j * s.inner];
                    out[i] = static_cast<float>(s.op == HE_SUM ? sum : sum / static_cast<double>(s.cols));
                }
            });
            return HE_OK;
        }
        if (s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) {
            const bool is_max = s.op == HE_REDUCE_MAX;
            CpuThreadPool::instance().parallel_for(s.count, 256, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto start = heme::row_start(s, i);
                    float best = a[start];
                    for (uint64_t j = 1; j < s.cols; ++j) {
                        const float v = a[start + j * s.inner];
                        if (best != best) continue;
                        if (v != v) best = v;
                        else if (is_max ? (v > best) : (v < best)) best = v;
                    }
                    out[i] = best;
                }
            });
            return HE_OK;
        }
        if (s.op == HE_REDUCE_PROD) {
            CpuThreadPool::instance().parallel_for(s.count, 256, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto start = heme::row_start(s, i);
                    double acc = 1.0;
                    for (uint64_t j = 0; j < s.cols; ++j) acc *= static_cast<double>(a[start + j * s.inner]);
                    out[i] = static_cast<float>(acc);
                }
            });
            return HE_OK;
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) {
            const bool is_max = s.op == HE_ARGMAX;
            CpuThreadPool::instance().parallel_for(s.count, 256, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto start = heme::row_start(s, i);
                    uint64_t best_idx = 0;
                    float best_val = a[start];
                    for (uint64_t j = 1; j < s.cols; ++j) {
                        const float v = a[start + j * s.inner];
                        if (is_max ? (v > best_val) : (v < best_val)) { best_val = v; best_idx = j; }
                    }
                    out[i] = static_cast<float>(best_idx);
                }
            });
            return HE_OK;
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            CpuThreadPool::instance().parallel_for(rows, 16, [&](uint64_t r0, uint64_t r1) {
                for (uint64_t row = r0; row < r1; ++row) {
                    const auto start = heme::row_start(s, row);
                    float peak = a[start];
                    for (uint64_t j = 1; j < s.cols; ++j) peak = std::max(peak, a[start + j * s.inner]);
                    double sum = 0.0;
                    for (uint64_t j = 0; j < s.cols; ++j) sum += std::exp(a[start + j * s.inner] - peak);
                    const double log_sum = std::log(sum);
                    for (uint64_t j = 0; j < s.cols; ++j) {
                        const auto i = start + j * s.inner;
                        out[i] = static_cast<float>(a[i] - peak - log_sum);
                    }
                }
            });
            return HE_OK;
        }
        if (s.op == HE_SELECT) {
            CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) out[i] = a[i] != 0.0f ? b[i] : c[i];
            });
            return HE_OK;
        }
        if (s.op == HE_SLICE) {
            const uint64_t src_axis = s.left[0], start = s.left[1], stride = s.left[2];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    std::memcpy(out + (o * s.cols + j) * s.inner,
                                a + (o * src_axis + start + j * stride) * s.inner,
                                s.inner * sizeof(float));
                }
            }
            return HE_OK;
        }
        if (s.op == HE_CONCAT) {
            const uint64_t a_len = s.left[0] * s.inner, b_len = s.left[1] * s.inner, out_len = a_len + b_len;
            for (uint64_t o = 0; o < s.rows; ++o) {
                std::memcpy(out + o * out_len, a + o * a_len, a_len * sizeof(float));
                std::memcpy(out + o * out_len + a_len, b + o * b_len, b_len * sizeof(float));
            }
            return HE_OK;
        }
        if (s.op == HE_PAD) {
            const uint64_t src_axis = s.cols, before = s.left[0], after = s.left[1], mode = s.left[2];
            const uint64_t out_axis = src_axis + before + after;
            const float fill = heme::bits_to_float(static_cast<uint32_t>(s.flags));
            for (uint64_t o = 0; o < s.rows; ++o) {
                const float *sbase = a + o * src_axis * s.inner;
                float *dbase = out + o * out_axis * s.inner;
                for (uint64_t j = 0; j < out_axis; ++j) {
                    float *dst = dbase + j * s.inner;
                    if (j >= before && j < before + src_axis) {
                        std::memcpy(dst, sbase + (j - before) * s.inner, s.inner * sizeof(float));
                    } else if (mode == HE_PAD_CONSTANT) {
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] = fill;
                    } else if (mode == HE_PAD_REFLECT) {
                        const uint64_t sj = j < before ? (before - j) : (src_axis - 2 - (j - before - src_axis));
                        std::memcpy(dst, sbase + sj * s.inner, s.inner * sizeof(float));
                    } else {
                        const uint64_t sj = j < before ? 0 : (src_axis - 1);
                        std::memcpy(dst, sbase + sj * s.inner, s.inner * sizeof(float));
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            const uint64_t base = heme::rand_uniform_base(a[0], b[0]);
            CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) out[i] = heme::rand_uniform_value(base, i);
            });
            return HE_OK;
        }
        if (s.op == HE_GATHER_AXIS) {
            const uint64_t src_axis = s.left[0];
            CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const uint64_t k = i % s.inner, o = (i / s.inner) / s.cols;
                    uint64_t idx = 0;
                    out[i] = heme::decode_index(b[i], src_axis, idx) ? a[(o * src_axis + idx) * s.inner + k] : 0.0f;
                }
            });
            return HE_OK;
        }
        if (s.op == HE_SCATTER_ADD) {
            const uint64_t dst_axis = s.left[0];
            std::memcpy(out, a, s.count * sizeof(float));
            const uint64_t work = s.rows * s.cols * s.inner;
            for (uint64_t i = 0; i < work; ++i) {
                const uint64_t k = i % s.inner, o = (i / s.inner) / s.cols;
                uint64_t idx = 0;
                if (heme::decode_index(b[i], dst_axis, idx)) out[(o * dst_axis + idx) * s.inner + k] += c[i];
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            const uint64_t src_axis = s.left[0];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    float *dst = out + (o * s.cols + j) * s.inner;
                    uint64_t idx = 0;
                    if (heme::decode_index(b[j], src_axis, idx)) {
                        std::memcpy(dst, a + (o * src_axis + idx) * s.inner, s.inner * sizeof(float));
                    } else {
                        std::memset(dst, 0, s.inner * sizeof(float));
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            const uint64_t dst_axis = s.left[0];
            std::memcpy(out, a, s.count * sizeof(float));
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    uint64_t idx = 0;
                    if (heme::decode_index(b[j], dst_axis, idx)) {
                        float *dst = out + (o * dst_axis + idx) * s.inner;
                        const float *src = c + (o * s.cols + j) * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] += src[k];
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t src_axis = s.cols, k_val = s.left[0];
            const bool largest = s.flags != 0;
            CpuThreadPool::instance().parallel_for(s.rows, 8, [&](uint64_t o0, uint64_t o1) {
                for (uint64_t o = o0; o < o1; ++o) {
                    const uint64_t sbase = o * src_axis * s.inner, obase = o * k_val * s.inner;
                    for (uint64_t m = 0; m < s.inner; ++m) {
                        bool has_prev = false;
                        float prev_val = 0.0f;
                        uint64_t prev_idx = 0;
                        for (uint64_t r = 0; r < k_val; ++r) {
                            bool found = false;
                            float best_val = 0.0f;
                            uint64_t best_idx = 0;
                            for (uint64_t j = 0; j < src_axis; ++j) {
                                const float v = a[sbase + j * s.inner + m];
                                if (has_prev && !heme::topk_better(prev_val, prev_idx, v, j, largest)) continue;
                                if (!found || heme::topk_better(v, j, best_val, best_idx, largest)) {
                                    best_val = v; best_idx = j; found = true;
                                }
                            }
                            out[obase + r * s.inner + m] = static_cast<float>(best_idx);
                            prev_val = best_val; prev_idx = best_idx; has_prev = true;
                        }
                    }
                }
            });
            return HE_OK;
        }

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        if (s.rank == 0 && (CpuInfo::get().isa == SimdIsa::Avx2Fma || CpuInfo::get().isa == SimdIsa::Avx512)) {
            if (s.op == HE_ADD || s.op == HE_SUB || s.op == HE_MUL || s.op == HE_DIV) {
                CpuThreadPool::instance().parallel_for(s.count, 8192, [&](uint64_t i0, uint64_t i1) {
                    flat_binary_avx2(s.op, a + i0, b + i0, out + i0, i1 - i0);
                });
                return HE_OK;
            }
            if (s.op == HE_RELU || s.op == HE_NEG || s.op == HE_SQUARE || s.op == HE_ABS) {
                CpuThreadPool::instance().parallel_for(s.count, 8192, [&](uint64_t i0, uint64_t i1) {
                    flat_unary_avx2(s.op, a + i0, out + i0, i1 - i0);
                });
                return HE_OK;
            }
        }
#endif
        CpuThreadPool::instance().parallel_for(s.count, 4096, [&](uint64_t i0, uint64_t i1) {
            for (uint64_t i = i0; i < i1; ++i) out[i] = heme::pointwise(s, i, a, b);
        });
        return HE_OK;
    }
};

} // namespace heme::cpu

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1() {
    return heme::Program<heme::cpu::CpuRuntime>::api();
}
