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
    uint64_t pooled_slots = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> dedicated;
};

inline uint64_t pool_align_up(uint64_t n) {
    const uint64_t mask = PoolPlan::align_floats - 1;
    if (n > UINT64_MAX - mask) return n;
    return (n + mask) & ~mask;
}

// Computes a single-arena memory plan over a validated schedule.
// Pinned (dedicated) buffers: all leaves, all update targets, all update sources
// (since train() swaps target/source pointers atomically), and an optional pinned
// objective slot (so its value is never overwritten by reverse-pass intermediates
// before stage_validation reads it). Graph sinks (slots with zero consumers) stay
// live through the end of the schedule so final outputs remain intact.
template <class SlotT, class UpdateT>
inline PoolPlan plan_buffer_pool(const SlotT *slots, size_t count,
                                 const UpdateT *updates, size_t changes,
                                 uint64_t pinned_slot = UINT64_MAX) {
    PoolPlan plan;
    plan.offsets.assign(count, PoolPlan::no_offset);
    plan.dedicated.assign(count, 0);
    if (count == 0) return plan;

    // 1. Pin leaves, update endpoints (swapped atomically during training), and objective.
    for (size_t i = 0; i < count; ++i) {
        if (slots[i].spec.op == HE_LEAF) plan.dedicated[i] = 1;
    }
    for (size_t u = 0; u < changes; ++u) {
        if (updates[u].target < count) plan.dedicated[updates[u].target] = 1;
        if (updates[u].source < count) plan.dedicated[updates[u].source] = 1;
    }
    if (pinned_slot < count) plan.dedicated[pinned_slot] = 1;

    // 2. Compute live interval [i, last_use[i]] for every slot.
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
    // Keep unconsumed sinks live past the end of the schedule so outputs are never overwritten.
    for (size_t i = 0; i < count; ++i) {
        if (!plan.dedicated[i] && use_count[i] == 0) {
            last_use[i] = static_cast<uint64_t>(count);
        }
    }

    // 3. Linear scan with best-fit coalescing free list.
    // A live block is released strictly AFTER its last consumer (last_use < i) so an
    // operation's output buffer can never alias any of its own inputs.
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
        // Reclaim blocks whose last consumer completed strictly before step i.
        size_t kept = 0;
        for (size_t k = 0; k < live.size(); ++k) {
            if (live[k].last_use < static_cast<uint64_t>(i)) {
                release_free(live[k].offset, live[k].size);
            } else {
                live[kept++] = live[k];
            }
        }
        live.resize(kept);

        if (plan.dedicated[i]) continue;

        const uint64_t need = pool_align_up(slots[i].spec.count);
        plan.logical_floats += slots[i].spec.count;
        ++plan.pooled_slots;

        // Best-fit search in coalesced free list.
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
            off = plan.arena_floats;
            plan.arena_floats += need;
        }

        plan.offsets[i] = off;
        live.push_back(LiveBlock{off, need, last_use[i]});
    }

    return plan;
}

// Byte-granularity variant for ABI v4 typed slots (256-byte aligned for CUDA/FP16/BF16/FP8).
struct BytePoolPlan {
    static constexpr uint64_t align_bytes = 256;
    static constexpr uint64_t no_offset = UINT64_MAX;

    uint64_t arena_bytes = 0;
    uint64_t logical_bytes = 0;
    uint64_t pooled_slots = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> dedicated;
};

inline uint64_t pool_align_bytes(uint64_t n) {
    const uint64_t mask = BytePoolPlan::align_bytes - 1;
    if (n > UINT64_MAX - mask) return n;
    return (n + mask) & ~mask;
}

template <class SlotT, class UpdateT>
inline BytePoolPlan plan_buffer_pool_bytes(const SlotT *slots, size_t count,
                                           const UpdateT *updates, size_t changes,
                                           uint64_t pinned_slot = UINT64_MAX) {
    BytePoolPlan plan;
    plan.offsets.assign(count, BytePoolPlan::no_offset);
    plan.dedicated.assign(count, 0);
    if (count == 0) return plan;

    for (size_t i = 0; i < count; ++i) {
        if (slots[i].spec.op == HE_LEAF) plan.dedicated[i] = 1;
    }
    for (size_t u = 0; u < changes; ++u) {
        if (updates[u].target < count) plan.dedicated[updates[u].target] = 1;
        if (updates[u].source < count) plan.dedicated[updates[u].source] = 1;
    }
    if (pinned_slot < count) plan.dedicated[pinned_slot] = 1;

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
        if (!plan.dedicated[i] && use_count[i] == 0) {
            last_use[i] = static_cast<uint64_t>(count);
        }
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

        if (plan.dedicated[i]) continue;

        const uint64_t raw_bytes = slots[i].byte_size ? slots[i].byte_size
                                                      : slots[i].spec.count * sizeof(float);
        const uint64_t need = pool_align_bytes(raw_bytes);
        plan.logical_bytes += raw_bytes;
        ++plan.pooled_slots;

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
            off = plan.arena_bytes;
            plan.arena_bytes += need;
        }

        plan.offsets[i] = off;
        live.push_back(LiveBlock{off, need, last_use[i]});
    }

    return plan;
}

} // namespace heme
