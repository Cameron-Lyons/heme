// Native schedule representation, plan validation, eager runner, and `Program<Runtime>` protocol.
#pragma once

#include "math.hpp"
#include "pool.hpp"
#include <chrono>
#include <climits>
#include <cmath>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#define HE_TRY(expr) do { const int rc_ = (expr); if (rc_ != HE_OK) return rc_; } while (0)

namespace heme {

// --- Schedule representation ---

struct Slot {
    HemeSpec spec;
    float *data;
};

struct Update {
    uint64_t target, source;
};

struct ReplayKey {
    uint64_t index;
    uint8_t phase;
    bool training;
    bool operator==(const ReplayKey &o) const {
        return index == o.index && phase == o.phase && training == o.training;
    }
};

// --- Plan validation ---

inline bool mul_checked(uint64_t a, uint64_t b, uint64_t &out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool prod3_eq(uint64_t a, uint64_t b, uint64_t c, uint64_t expected) {
    uint64_t ab = 0, abc = 0;
    return a && b && c && mul_checked(a, b, ab) && mul_checked(ab, c, abc) && abc == expected;
}

// Validate the maximum address reachable by each strided operand. Zero
// strides (broadcast axes) do not enlarge the required storage.
inline bool fits(const HemeSpec &s, const uint64_t *strides, uint64_t extent, uint64_t size) {
    if (size == 0) return false;
    if (s.rank == 0) return extent == size;
    uint64_t available = size - 1;
    for (uint64_t i = 0; i < s.rank; ++i) {
        const uint64_t dim = s.dims[i];
        if (!dim || extent % dim != 0) return false;
        extent /= dim;
        if (strides[i] && dim - 1 > available / strides[i]) return false;
        available -= (dim - 1) * strides[i];
    }
    return extent == 1;
}

inline bool valid_window(const HemeSpec &s, uint64_t x) {
    if (s.rank != 4 || !s.left[0] || !s.left[1] || !s.left[2]) return false;
    uint64_t stride_h = 0, pad_h = 0, stride_w = 0, pad_w = 0, dil_h = 0, dil_w = 0;
    window_params(s, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);
    if (!stride_h || !stride_w || !dil_h || !dil_w) return false;
    uint64_t image = s.op == HE_UNFOLD ? x : s.count;
    uint64_t patches = s.op == HE_UNFOLD ? s.count : x;
    for (unsigned i = 0; i < 4; ++i) {
        if (!s.dims[i] || image % s.dims[i]) return false;
        image /= s.dims[i];
    }
    const uint64_t strides[2] = {stride_h, stride_w};
    const uint64_t pads[2] = {pad_h, pad_w};
    const uint64_t dils[2] = {dil_h, dil_w};
    const uint64_t outs[2] = {s.rows, s.cols};
    for (unsigned axis = 0; axis < 2; ++axis) {
        const uint64_t d = s.dims[axis + 1], kernel = s.left[axis];
        if (kernel - 1 > (UINT64_MAX - 1) / dils[axis]) return false;
        const uint64_t eff_k = (kernel - 1) * dils[axis] + 1;
        if (pads[axis] > (UINT64_MAX - d) / 2 || d + pads[axis] * 2 < eff_k) return false;
        if ((d + pads[axis] * 2 - eff_k) / strides[axis] + 1 != outs[axis]) return false;
    }
    for (uint64_t d : {s.dims[0], s.rows, s.cols, s.left[0], s.left[1], s.dims[3]}) {
        if (!d || patches % d) return false;
        patches /= d;
    }
    return image == 1 && patches == 1;
}

inline bool valid(const HemeSpec &s, const Slot *slots, size_t i, size_t initial) {
    if (!s.count || s.count > SIZE_MAX / sizeof(float) || s.rank > HEME_RANK) return false;
    if (s.op == HE_LEAF) return initial == s.count;
    if (initial || s.a >= i) return false;
    const uint64_t x = slots[s.a].spec.count;
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return valid_window(s, x);
    if (s.op == HE_GATHER) return fits(s, s.left, s.count, x);
    if (s.op == HE_COPY || is_unary_op(s.op)) return !s.rank && x == s.count;
    if (is_reduce_op(s.op) || s.op == HE_LOG_SOFTMAX) {
        if (s.rank || !s.cols || !s.inner || x % s.cols || (x / s.cols) % s.inner) return false;
        return s.count == (s.op == HE_LOG_SOFTMAX ? x : x / s.cols);
    }
    if (s.op == HE_SLICE) {
        if (s.rank || !s.left[0] || !s.left[2] || s.left[1] >= s.left[0] || !s.cols) return false;
        if (s.cols - 1 > (s.left[0] - 1 - s.left[1]) / s.left[2]) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) && prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.op == HE_PAD) {
        if (s.rank || !s.cols || s.left[2] > HE_PAD_REPLICATE) return false;
        if (s.left[2] == HE_PAD_REFLECT && (s.left[0] >= s.cols || s.left[1] >= s.cols)) return false;
        if (s.left[0] > UINT64_MAX - s.cols) return false;
        const uint64_t mid = s.cols + s.left[0];
        if (s.left[1] > UINT64_MAX - mid) return false;
        return prod3_eq(s.rows, s.cols, s.inner, x) &&
               prod3_eq(s.rows, mid + s.left[1], s.inner, s.count);
    }
    if (s.op == HE_TOPK_INDICES) {
        if (s.rank || s.flags > 1 || !s.left[0] || s.left[0] > s.cols) return false;
        return prod3_eq(s.rows, s.cols, s.inner, x) && prod3_eq(s.rows, s.left[0], s.inner, s.count);
    }
    if (s.b >= i) return false;
    const uint64_t y = slots[s.b].spec.count;
    if (is_binary_op(s.op)) return fits(s, s.left, s.count, x) && fits(s, s.right, s.count, y);
    if (s.op == HE_MATMUL) {
        if (!s.rows || !s.cols || !s.inner ||
            s.rows > INT_MAX || s.cols > INT_MAX || s.inner > INT_MAX) return false;
        const uint64_t a = s.rows * s.inner, b = s.inner * s.cols, c = s.rows * s.cols;
        if (x % a || y % b || s.count % c) return false;
        return fits(s, s.left, s.count / c, x / a) && fits(s, s.right, s.count / c, y / b);
    }
    if (s.op == HE_CONCAT) {
        if (s.rank || !s.left[0] || !s.left[1] || s.left[0] > UINT64_MAX - s.left[1]) return false;
        if (s.cols != s.left[0] + s.left[1]) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) &&
               prod3_eq(s.rows, s.left[1], s.inner, y) &&
               prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.op == HE_RAND_UNIFORM) return !s.rank && x == 1 && y == 1;
    if (s.op == HE_GATHER_AXIS) {
        if (s.rank || !s.left[0] || y != s.count) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) && prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.op == HE_INDEX_SELECT) {
        if (s.rank || !s.left[0] || y != s.cols) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) && prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.c >= i) return false;
    const uint64_t z = slots[s.c].spec.count;
    if (s.op == HE_SELECT) return !s.rank && x == s.count && y == s.count && z == s.count;
    if (s.op == HE_SCATTER_ADD) {
        if (s.rank || !s.left[0] || x != s.count || z != y) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, s.count) && prod3_eq(s.rows, s.cols, s.inner, y);
    }
    if (s.op == HE_INDEX_ADD) {
        if (s.rank || !s.left[0] || x != s.count || y != s.cols) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, s.count) && prod3_eq(s.rows, s.cols, s.inner, z);
    }
    return false;
}

// --- Eager reference runner ---

template <class Runtime>
inline int run_eager(Runtime &runtime, const Slot *slots, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const auto &s = slots[i].spec;
        if (s.op == HE_LEAF) continue;
        const float *rhs = has_b_operand(s.op) ? slots[s.b].data : nullptr;
        const float *aux = has_c_operand(s.op) ? slots[s.c].data : nullptr;
        HE_TRY(runtime.compute(s, slots[s.a].data, rhs, aux, slots[i].data));
    }
    return HE_OK;
}

// --- Backend protocol engine ---

// The command order, transfer contract, validation, buffer pooling and atomic update
// protocol are also exercised by the host-only conformance test in ../tests.
template <class Runtime>
class Program {
    Runtime runtime{};
    size_t capacity = 0, size = 0, changes = 0;
    uint64_t lazy_count = 0;
    uint8_t phase = 0;
    HemeSessionOptions options{HE_MATH_PEDANTIC_F32, 0};
    bool pool_materialized = false;
    uint64_t pool_arena_floats = 0;
    float *pool_arena = nullptr;
    std::vector<uint8_t> slot_dedicated;
    std::unique_ptr<Slot[]> slots;
    std::unique_ptr<Update[]> updates;

    int ensure_dedicated(uint64_t slot_idx) {
        if (!options.enable_buffer_pool || !pool_materialized) return HE_OK;
        if (slot_idx >= size || slot_dedicated[slot_idx]) return HE_OK;
        float *buffer = nullptr;
        HE_TRY(runtime.allocate(&buffer, slots[slot_idx].spec.count));
        runtime.invalidate_caches();
        slots[slot_idx].data = buffer;
        slot_dedicated[slot_idx] = 1;
        lazy_count = 0;
        return HE_OK;
    }

    int materialize_pool(uint64_t pinned_slot = UINT64_MAX) {
        if (!options.enable_buffer_pool) return HE_OK;
        if (!pool_materialized) {
            const PoolPlan plan =
                plan_buffer_pool(slots.get(), size, updates.get(), changes, pinned_slot);
            if (plan.arena_floats > 0) {
                HE_TRY(runtime.allocate(&pool_arena, plan.arena_floats));
            }
            pool_arena_floats = plan.arena_floats;
            for (size_t i = 0; i < size; ++i) {
                if (slots[i].data != nullptr) continue;
                if (plan.dedicated[i]) {
                    float *buffer = nullptr;
                    HE_TRY(runtime.allocate(&buffer, slots[i].spec.count));
                    slots[i].data = buffer;
                    slot_dedicated[i] = 1;
                } else {
                    slots[i].data = pool_arena + plan.offsets[i];
                    slot_dedicated[i] = 0;
                }
            }
            pool_materialized = true;
            return HE_OK;
        }
        // If forward() materialized the pool before train(objective), promote objective out
        // of the shared arena into a dedicated buffer so reverse-pass intermediates cannot
        // overwrite it before stage_validation reads *slots[objective].data.
        if (pinned_slot < size && !slot_dedicated[pinned_slot]) {
            HE_TRY(ensure_dedicated(pinned_slot));
        }
        return HE_OK;
    }

    static int open(int32_t device, size_t capacity, void **out) {
        if (capacity > PTRDIFF_MAX / sizeof(Slot)) return HE_ALLOC;
        std::unique_ptr<Program> p(new (std::nothrow) Program);
        if (!p) return HE_ALLOC;
        HE_TRY(p->runtime.init(device));
        p->slots.reset(new (std::nothrow) Slot[capacity]);
        p->updates.reset(new (std::nothrow) Update[capacity]);
        if (!p->slots || !p->updates) return HE_ALLOC;
        p->slot_dedicated.assign(capacity, 0);
        p->capacity = capacity;
        *out = p.release();
        return HE_OK;
    }

    static void close(void *p) { delete static_cast<Program *>(p); }

    static int set_options(void *ctx, const HemeSessionOptions *opt) {
        auto &p = *static_cast<Program *>(ctx);
        if (!opt || opt->math_mode > HE_MATH_BF16 || opt->enable_buffer_pool > 1) return HE_INVALID;
        if (p.size > 0 && opt->enable_buffer_pool != p.options.enable_buffer_pool) {
            return HE_INVALID;
        }
        HE_TRY(p.runtime.activate());
        HE_TRY(p.runtime.set_options(opt));
        p.options = *opt;
        p.runtime.set_pool_active(p.options.enable_buffer_pool != 0);
        p.lazy_count = 0;
        return HE_OK;
    }

    static int append(void *ctx, const HemeSpec *s, const float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        if (p.size >= p.capacity || !valid(*s, p.slots.get(), p.size, n)) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        if (!p.options.enable_buffer_pool || s->op == HE_LEAF) {
            float *buffer = nullptr;
            HE_TRY(p.runtime.allocate(&buffer, s->count));
            p.slots[p.size] = Slot{*s, buffer};
            p.slot_dedicated[p.size] = 1;
            ++p.size;
            if (n) return p.runtime.write(buffer, data, n);
            return HE_OK;
        }
        p.slots[p.size] = Slot{*s, nullptr};
        p.slot_dedicated[p.size] = 0;
        ++p.size;
        return HE_OK;
    }

    static int update(void *ctx, uint64_t target, uint64_t source) {
        auto &p = *static_cast<Program *>(ctx);
        if (p.pool_materialized || target >= p.size || source >= p.size || p.changes >= p.capacity ||
            p.slots[target].spec.op != HE_LEAF || p.slots[source].spec.op == HE_LEAF ||
            p.slots[target].spec.count != p.slots[source].spec.count) return HE_INVALID;
        for (size_t i = 0; i < p.changes; ++i)
            if (p.updates[i].target == target || p.updates[i].source == source) return HE_INVALID;
        p.updates[p.changes++] = Update{target, source};
        return HE_OK;
    }

    static int forward(void *ctx, uint64_t count) {
        auto &p = *static_cast<Program *>(ctx);
        if (count > p.size || p.size != p.capacity) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool());
        p.lazy_count = 0;
        const ReplayKey key{count, p.phase, false};
        HE_TRY(p.runtime.replay(key, [&] {
            return p.runtime.execute_forward(p.slots.get(), count, p.phase);
        }));
        HE_TRY(p.runtime.sync());
        p.lazy_count = count;
        return HE_OK;
    }

    static int train(void *ctx, uint64_t objective, float *loss) {
        auto &p = *static_cast<Program *>(ctx);
        if (!p.changes || objective >= p.size || p.slots[objective].spec.count != 1 || p.size != p.capacity)
            return HE_INVALID;
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool(objective));
        p.lazy_count = 0;
        const ReplayKey key{objective, p.phase, true};
        HE_TRY(p.runtime.replay(key, [&] {
            return p.runtime.execute_train(p.slots.get(), p.size, p.updates.get(), p.changes, objective);
        }));
        HE_TRY(p.runtime.finish_validation(loss));
        if (!std::isfinite(*loss)) return HE_NONFINITE;
        for (size_t i = 0; i < p.changes; ++i) {
            const auto &u = p.updates[i];
            std::swap(p.slots[u.target].data, p.slots[u.source].data);
        }
        p.phase ^= 1;
        return HE_OK;
    }

    static int write(void *ctx, uint64_t i, const float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        if (i >= p.size || p.slots[i].spec.op != HE_LEAF || n != p.slots[i].spec.count) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        p.lazy_count = 0;
        return p.runtime.write(p.slots[i].data, data, n);
    }

    static int read(void *ctx, uint64_t i, float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        if (i >= p.size || n != p.slots[i].spec.count || !p.slots[i].data) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        if (p.lazy_count > 0 && i < p.lazy_count &&
            p.runtime.slot_elided(p.lazy_count, p.phase, i)) {
            HE_TRY(p.runtime.execute_forward_full(p.slots.get(), p.lazy_count));
            HE_TRY(p.runtime.sync());
            p.lazy_count = 0;
        }
        return p.runtime.read(p.slots[i].data, data, n);
    }

    static int device_count(int32_t *out) { return Runtime::device_count(out); }
    static int device_info(int32_t device, HemeDeviceInfo *out) {
        return Runtime::device_info(device, out);
    }

    static int memory_stats(void *ctx, HemeMemoryStats *out) {
        auto &p = *static_cast<Program *>(ctx);
        if (!out) return HE_INVALID;
        uint64_t logical_bytes = 0;
        uint64_t dedicated_bytes = 0;
        uint64_t arena_bytes = 0;
        for (size_t i = 0; i < p.size; ++i) {
            logical_bytes += p.slots[i].spec.count * sizeof(float);
        }
        if (!p.options.enable_buffer_pool) {
            dedicated_bytes = logical_bytes;
            arena_bytes = 0;
        } else if (p.pool_materialized) {
            for (size_t i = 0; i < p.size; ++i) {
                if (p.slot_dedicated[i]) {
                    dedicated_bytes += p.slots[i].spec.count * sizeof(float);
                }
            }
            arena_bytes = p.pool_arena_floats * sizeof(float);
        } else {
            const PoolPlan plan =
                plan_buffer_pool(p.slots.get(), p.size, p.updates.get(), p.changes);
            for (size_t i = 0; i < p.size; ++i) {
                if (plan.dedicated[i]) {
                    dedicated_bytes += p.slots[i].spec.count * sizeof(float);
                }
            }
            arena_bytes = plan.arena_floats * sizeof(float);
        }
        const uint64_t peak_bytes = dedicated_bytes + arena_bytes;
        const uint64_t saved_bytes = logical_bytes > peak_bytes ? (logical_bytes - peak_bytes) : 0;
        out->total_slots = static_cast<uint64_t>(p.size);
        out->dedicated_bytes = dedicated_bytes;
        out->pooled_arena_bytes = arena_bytes;
        out->peak_bytes = peak_bytes;
        out->saved_bytes = saved_bytes;
        return HE_OK;
    }

    static int profile(void *ctx, uint64_t count, uint64_t *step_ns, uint64_t *total_ns) {
        auto &p = *static_cast<Program *>(ctx);
        if (count > p.size || p.size != p.capacity || !total_ns || (count > 0 && !step_ns))
            return HE_INVALID;
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool());
        p.lazy_count = 0;
        HE_TRY(p.runtime.begin_profile(p.slots.get(), count));
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t sum_ns = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const auto &s = p.slots[i].spec;
            if (s.op == HE_LEAF) {
                step_ns[i] = 0;
                continue;
            }
            const float *rhs = has_b_operand(s.op) ? p.slots[s.b].data : nullptr;
            const float *aux = has_c_operand(s.op) ? p.slots[s.c].data : nullptr;
            uint64_t ns = 0;
            HE_TRY(p.runtime.profile_step(p.slots.get(), i, s, p.slots[s.a].data, rhs, aux,
                                          p.slots[i].data, &ns));
            step_ns[i] = ns;
            sum_ns += ns;
        }
        HE_TRY(p.runtime.sync());
        const auto t_end = std::chrono::steady_clock::now();
        const uint64_t wall_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
        *total_ns = wall_ns > sum_ns ? wall_ns : sum_ns;
        return HE_OK;
    }

    static int train_subset(void *ctx, uint64_t objective,
                            const uint64_t *targets, const uint64_t *sources, size_t count,
                            float *loss) {
        auto &p = *static_cast<Program *>(ctx);
        if (!count || !targets || !sources || !loss || objective >= p.size ||
            p.slots[objective].spec.count != 1 || p.size != p.capacity) {
            return HE_INVALID;
        }
        std::vector<Update> sub(count);
        uint64_t exec_limit = objective + 1;
        for (size_t k = 0; k < count; ++k) {
            const uint64_t t = targets[k];
            const uint64_t src = sources[k];
            if (t >= p.size || src >= p.size ||
                p.slots[t].spec.op != HE_LEAF || p.slots[src].spec.op == HE_LEAF ||
                p.slots[t].spec.count != p.slots[src].spec.count) {
                return HE_INVALID;
            }
            for (size_t prev = 0; prev < k; ++prev) {
                if (sub[prev].target == t || sub[prev].source == src) return HE_INVALID;
            }
            sub[k] = Update{t, src};
            if (src + 1 > exec_limit) exec_limit = src + 1;
        }
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool(objective));
        for (size_t k = 0; k < count; ++k) {
            HE_TRY(p.ensure_dedicated(sub[k].target));
            HE_TRY(p.ensure_dedicated(sub[k].source));
        }
        p.lazy_count = 0;
        HE_TRY(p.runtime.execute_train(p.slots.get(), exec_limit, sub.data(), count, objective));
        HE_TRY(p.runtime.finish_validation(loss));
        if (!std::isfinite(*loss)) return HE_NONFINITE;
        p.runtime.invalidate_caches();
        for (size_t k = 0; k < count; ++k) {
            std::swap(p.slots[sub[k].target].data, p.slots[sub[k].source].data);
        }
        p.phase ^= 1;
        return HE_OK;
    }

    static int allreduce_mean(void *const *contexts, size_t world_size, uint64_t slot) {
        if (!contexts || world_size == 0) return HE_INVALID;
        if (world_size == 1) return HE_OK;
        auto *p0 = static_cast<Program *>(contexts[0]);
        if (!p0 || slot >= p0->size || !p0->slots[slot].data) return HE_INVALID;
        const uint64_t count = p0->slots[slot].spec.count;
        std::vector<Runtime *> runtimes(world_size);
        std::vector<float *> buffers(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            auto *pr = static_cast<Program *>(contexts[r]);
            if (!pr || slot >= pr->size || pr->slots[slot].spec.count != count ||
                !pr->slots[slot].data) {
                return HE_INVALID;
            }
            runtimes[r] = &pr->runtime;
            buffers[r] = pr->slots[slot].data;
            pr->lazy_count = 0;
        }
        return Runtime::allreduce_mean(runtimes.data(), buffers.data(), world_size, count);
    }

public:
    ~Program() {
        if (size || pool_arena) {
            runtime.activate();
            runtime.sync();
            for (size_t i = 0; i < size; ++i) {
                if (slot_dedicated[i] && slots[i].data) runtime.release(slots[i].data);
            }
            if (pool_arena) runtime.release(pool_arena);
        }
    }

    static const HemeApi *api() {
        static const HemeApi table = {
            HEME_ABI, sizeof(HemeSpec),
            open, close, append, update, forward, train, write, read,
            set_options, device_count, device_info,
            memory_stats, profile, train_subset, allreduce_mean
        };
        return &table;
    }
};

} // namespace heme
