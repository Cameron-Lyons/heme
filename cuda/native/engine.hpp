// Native schedule representation, plan validation, eager runner, and `Program<Runtime>` protocol.
#pragma once

#include "math.hpp"
#include <climits>
#include <cmath>
#include <memory>
#include <new>
#include <utility>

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
    if (s.rank != 4 || !s.left[2] || !s.left[0] || !s.left[1]) return false;
    const uint64_t stride = s.left[2], pad = s.left[3];
    uint64_t image = s.op == HE_UNFOLD ? x : s.count;
    uint64_t patches = s.op == HE_UNFOLD ? s.count : x;
    for (unsigned i = 0; i < 4; ++i) {
        if (!s.dims[i] || image % s.dims[i]) return false;
        image /= s.dims[i];
    }
    for (unsigned axis = 0; axis < 2; ++axis) {
        const uint64_t d = s.dims[axis + 1], kernel = s.left[axis];
        if (pad > (UINT64_MAX - d) / 2 || d + pad * 2 < kernel) return false;
        if ((d + pad * 2 - kernel) / stride + 1 != (axis ? s.cols : s.rows)) return false;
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
    if (s.op == HE_COPY || (s.op >= HE_NEG && s.op <= HE_POSITIVE))
        return !s.rank && x == s.count;
    if (s.op == HE_SUM || s.op == HE_MEAN || s.op == HE_LOG_SOFTMAX) {
        if (s.rank || !s.cols || !s.inner || x % s.cols || (x / s.cols) % s.inner) return false;
        return s.count == (s.op == HE_LOG_SOFTMAX ? x : x / s.cols);
    }
    if (s.b >= i) return false;
    const uint64_t y = slots[s.b].spec.count;
    if (s.op >= HE_ADD && s.op <= HE_DIV)
        return fits(s, s.left, s.count, x) && fits(s, s.right, s.count, y);
    if (s.op != HE_MATMUL || !s.rows || !s.cols || !s.inner ||
        s.rows > INT_MAX || s.cols > INT_MAX || s.inner > INT_MAX) return false;
    const uint64_t a = s.rows * s.inner, b = s.inner * s.cols, c = s.rows * s.cols;
    if (x % a || y % b || s.count % c) return false;
    return fits(s, s.left, s.count / c, x / a) && fits(s, s.right, s.count / c, y / b);
}

// --- Eager reference runner ---

template <class Runtime>
inline int run_eager(Runtime &runtime, const Slot *slots, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const auto &s = slots[i].spec;
        if (s.op == HE_LEAF) continue;
        const float *rhs = s.op == HE_MATMUL || (s.op >= HE_ADD && s.op <= HE_DIV)
                             ? slots[s.b].data : nullptr;
        HE_TRY(runtime.compute(s, slots[s.a].data, rhs, slots[i].data));
    }
    return HE_OK;
}

// --- Backend protocol engine ---

// The command order, transfer contract, validation and atomic update protocol
// are also exercised by the host-only conformance test in ../tests.
template <class Runtime>
class Program {
    Runtime runtime{};
    size_t capacity = 0, size = 0, changes = 0;
    uint64_t lazy_count = 0;
    uint8_t phase = 0;
    std::unique_ptr<Slot[]> slots;
    std::unique_ptr<Update[]> updates;

    static int open(int32_t device, size_t capacity, void **out) {
        if (capacity > PTRDIFF_MAX / sizeof(Slot)) return HE_ALLOC;
        std::unique_ptr<Program> p(new (std::nothrow) Program);
        if (!p) return HE_ALLOC;
        HE_TRY(p->runtime.init(device));
        p->slots.reset(new (std::nothrow) Slot[capacity]);
        p->updates.reset(new (std::nothrow) Update[capacity]);
        if (!p->slots || !p->updates) return HE_ALLOC;
        p->capacity = capacity;
        *out = p.release();
        return HE_OK;
    }

    static void close(void *p) { delete static_cast<Program *>(p); }

    static int append(void *ctx, const HemeSpec *s, const float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        if (p.size >= p.capacity || !valid(*s, p.slots.get(), p.size, n)) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        float *buffer = nullptr;
        HE_TRY(p.runtime.allocate(&buffer, s->count));
        p.slots[p.size++] = Slot{*s, buffer};
        if (n) return p.runtime.write(buffer, data, n);
        return HE_OK;
    }

    static int update(void *ctx, uint64_t target, uint64_t source) {
        auto &p = *static_cast<Program *>(ctx);
        if (target >= p.size || source >= p.size || p.changes >= p.capacity ||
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
        if (i >= p.size || n != p.slots[i].spec.count) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        if (p.lazy_count > 0 && i < p.lazy_count &&
            p.runtime.slot_elided(p.lazy_count, p.phase, i)) {
            HE_TRY(p.runtime.execute_forward_full(p.slots.get(), p.lazy_count));
            HE_TRY(p.runtime.sync());
            p.lazy_count = 0;
        }
        return p.runtime.read(p.slots[i].data, data, n);
    }

public:
    ~Program() {
        if (size) {
            runtime.activate();
            runtime.sync();
            for (size_t i = 0; i < size; ++i) runtime.release(slots[i].data);
        }
    }

    static const HemeApi *api() {
        static const HemeApi table = {
            HEME_ABI, sizeof(HemeSpec), open, close, append, update, forward, train, write, read
        };
        return &table;
    }
};

} // namespace heme
