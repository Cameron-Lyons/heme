// Lifetime interval analysis and shared device arena planner for opt-in buffer pooling.
#pragma once

#include "math.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace heme {

struct PoolPlan {
    static constexpr uint64_t align_floats = 64; // 256-byte CUDA coalescing / float4 alignment
    static constexpr uint64_t no_offset = UINT64_MAX;

    uint64_t arena_floats = 0;
    uint64_t logical_floats = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> dedicated;
};

// Byte-granularity variant for ABI v4 typed slots (256-byte aligned for CUDA/FP16/BF16/FP8).
struct BytePoolPlan {
    static constexpr uint64_t align_bytes = 256;
    static constexpr uint64_t no_offset = UINT64_MAX;

    uint64_t arena_bytes = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> dedicated;
};

inline uint64_t pool_align_to(uint64_t n, uint64_t align) {
    const uint64_t mask = align - 1;
    if (n > UINT64_MAX - mask) return n;
    return (n + mask) & ~mask;
}

inline uint64_t pool_align_up(uint64_t n) { return pool_align_to(n, PoolPlan::align_floats); }
inline uint64_t pool_align_bytes(uint64_t n) { return pool_align_to(n, BytePoolPlan::align_bytes); }

namespace detail {

// Computes a single-arena linear-scan plan over a validated schedule.
// Pinned (dedicated) buffers: all leaves, all update targets/sources (swapped atomically
// during training), and an optional pinned objective slot. Unconsumed sinks stay live past
// the end of the schedule so final outputs are never overwritten.
template <class SlotT, class UpdateT, class SizeFn>
inline void plan_buffer_pool_core(const SlotT *slots, size_t count,
                                  const UpdateT *updates, size_t changes,
                                  uint64_t pinned_slot, uint64_t align, SizeFn &&size_fn,
                                  uint64_t &arena_out, uint64_t *logical_out,
                                  std::vector<uint64_t> &offsets,
                                  std::vector<uint8_t> &dedicated) {
    offsets.assign(count, UINT64_MAX);
    dedicated.assign(count, 0);
    arena_out = 0;
    if (logical_out) *logical_out = 0;
    if (count == 0) return;

    for (size_t i = 0; i < count; ++i) {
        if (slots[i].spec.op == HE_LEAF) dedicated[i] = 1;
    }
    for (size_t u = 0; u < changes; ++u) {
        if (updates[u].target < count) dedicated[updates[u].target] = 1;
        if (updates[u].source < count) dedicated[updates[u].source] = 1;
    }
    if (pinned_slot < count) dedicated[pinned_slot] = 1;

    std::vector<uint64_t> last_use(count, 0);
    std::vector<uint32_t> use_count(count, 0);
    for (size_t i = 0; i < count; ++i) last_use[i] = static_cast<uint64_t>(i);
    for (size_t j = 0; j < count; ++j) {
        const auto &sp = slots[j].spec;
        if (sp.op == HE_LEAF) continue;
        auto mark = [&](uint64_t src) {
            if (src < count) {
                if (j > last_use[src]) last_use[src] = static_cast<uint64_t>(j);
                ++use_count[src];
            }
        };
        if (has_a_operand(sp)) mark(sp.a);
        if (has_b_operand(sp)) mark(sp.b);
        if (has_c_operand(sp)) mark(sp.c);
    }
    for (size_t i = 0; i < count; ++i) {
        if (!dedicated[i] && use_count[i] == 0) last_use[i] = static_cast<uint64_t>(count);
    }

    struct LiveBlock {
        uint64_t offset;
        uint64_t size;
        uint64_t last_use;
    };
    struct FreeBlock {
        uint64_t offset;
        uint64_t size;
    };
    std::vector<LiveBlock> live;
    std::vector<FreeBlock> free_list;

    auto release_free = [&](uint64_t off, uint64_t sz) {
        free_list.push_back(FreeBlock{off, sz});
        std::sort(free_list.begin(), free_list.end(),
                  [](const FreeBlock &lhs, const FreeBlock &rhs) { return lhs.offset < rhs.offset; });
        size_t w = 0;
        for (size_t r = 0; r < free_list.size(); ++r) {
            if (w > 0 && free_list[w - 1].offset + free_list[w - 1].size == free_list[r].offset) {
                free_list[w - 1].size += free_list[r].size;
            } else {
                free_list[w++] = free_list[r];
            }
        }
        free_list.resize(w);
    };

    for (size_t i = 0; i < count; ++i) {
        size_t kept = 0;
        for (size_t k = 0; k < live.size(); ++k) {
            if (live[k].last_use < static_cast<uint64_t>(i)) {
                release_free(live[k].offset, live[k].size);
            } else {
                live[kept++] = live[k];
            }
        }
        live.resize(kept);

        if (dedicated[i]) continue;

        const uint64_t raw = size_fn(slots[i]);
        const uint64_t need = pool_align_to(raw, align);
        if (logical_out) *logical_out += raw;

        size_t best_idx = free_list.size();
        uint64_t best_size = UINT64_MAX;
        for (size_t f = 0; f < free_list.size(); ++f) {
            if (free_list[f].size >= need && free_list[f].size < best_size) {
                best_size = free_list[f].size;
                best_idx = f;
            }
        }

        uint64_t off = 0;
        if (best_idx < free_list.size()) {
            off = free_list[best_idx].offset;
            if (free_list[best_idx].size == need) {
                free_list.erase(free_list.begin() + static_cast<ptrdiff_t>(best_idx));
            } else {
                free_list[best_idx].offset += need;
                free_list[best_idx].size -= need;
            }
        } else {
            off = arena_out;
            arena_out += need;
        }

        offsets[i] = off;
        live.push_back(LiveBlock{off, need, last_use[i]});
    }
}

} // namespace detail

template <class SlotT, class UpdateT>
inline PoolPlan plan_buffer_pool(const SlotT *slots, size_t count,
                                 const UpdateT *updates, size_t changes,
                                 uint64_t pinned_slot = UINT64_MAX) {
    PoolPlan plan;
    detail::plan_buffer_pool_core(
        slots, count, updates, changes, pinned_slot, PoolPlan::align_floats,
        [](const SlotT &sl) { return sl.spec.count; },
        plan.arena_floats, &plan.logical_floats, plan.offsets, plan.dedicated);
    return plan;
}

template <class SlotT, class UpdateT>
inline BytePoolPlan plan_buffer_pool_bytes(const SlotT *slots, size_t count,
                                           const UpdateT *updates, size_t changes,
                                           uint64_t pinned_slot = UINT64_MAX) {
    BytePoolPlan plan;
    detail::plan_buffer_pool_core(
        slots, count, updates, changes, pinned_slot, BytePoolPlan::align_bytes,
        [](const SlotT &sl) {
            return sl.byte_size ? sl.byte_size : sl.spec.count * sizeof(float);
        },
        plan.arena_bytes, nullptr, plan.offsets, plan.dedicated);
    return plan;
}

} // namespace heme
