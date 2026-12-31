// Shared DLPack v1.0 <-> HemeDType conversion, capsule boxing, and pinned host memory utilities.
#pragma once

#include "../../cuda/api.h"
#include "dlpack.h"
#include "math.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

#if defined(_WIN32)
#include <malloc.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace heme {

inline bool heme_dtype_to_dlpack(uint32_t dt, DLDataType &out) {
    out.lanes = 1;
    switch (dt) {
    case HE_DTYPE_F32: out.code = kDLFloat; out.bits = 32; return true;
    case HE_DTYPE_F64: out.code = kDLFloat; out.bits = 64; return true;
    case HE_DTYPE_F16: out.code = kDLFloat; out.bits = 16; return true;
    case HE_DTYPE_BF16: out.code = kDLBfloat; out.bits = 16; return true;
    case HE_DTYPE_F8_E4M3: out.code = kDLFloat8_e4m3fn; out.bits = 8; return true;
    case HE_DTYPE_F8_E5M2: out.code = kDLFloat8_e5m2; out.bits = 8; return true;
    case HE_DTYPE_I8: out.code = kDLInt; out.bits = 8; return true;
    case HE_DTYPE_I16: out.code = kDLInt; out.bits = 16; return true;
    case HE_DTYPE_I32: out.code = kDLInt; out.bits = 32; return true;
    case HE_DTYPE_I64: out.code = kDLInt; out.bits = 64; return true;
    case HE_DTYPE_U8: out.code = kDLUInt; out.bits = 8; return true;
    case HE_DTYPE_U16: out.code = kDLUInt; out.bits = 16; return true;
    case HE_DTYPE_U32: out.code = kDLUInt; out.bits = 32; return true;
    case HE_DTYPE_U64: out.code = kDLUInt; out.bits = 64; return true;
    case HE_DTYPE_BOOL: out.code = kDLBool; out.bits = 8; return true;
    default: return false;
    }
}

inline bool dlpack_to_heme_dtype(DLDataType dt, uint32_t &out) {
    if (dt.lanes != 1) return false;
    switch (dt.code) {
    case kDLFloat:
        if (dt.bits == 16) { out = HE_DTYPE_F16; return true; }
        if (dt.bits == 32) { out = HE_DTYPE_F32; return true; }
        if (dt.bits == 64) { out = HE_DTYPE_F64; return true; }
        return false;
    case kDLBfloat:
        if (dt.bits == 16) { out = HE_DTYPE_BF16; return true; }
        return false;
    case kDLFloat8_e4m3:
    case kDLFloat8_e4m3fn:
        if (dt.bits == 8) { out = HE_DTYPE_F8_E4M3; return true; }
        return false;
    case kDLFloat8_e5m2:
        if (dt.bits == 8) { out = HE_DTYPE_F8_E5M2; return true; }
        return false;
    case kDLInt:
        if (dt.bits == 8) { out = HE_DTYPE_I8; return true; }
        if (dt.bits == 16) { out = HE_DTYPE_I16; return true; }
        if (dt.bits == 32) { out = HE_DTYPE_I32; return true; }
        if (dt.bits == 64) { out = HE_DTYPE_I64; return true; }
        return false;
    case kDLUInt:
        if (dt.bits == 8) { out = HE_DTYPE_U8; return true; }
        if (dt.bits == 16) { out = HE_DTYPE_U16; return true; }
        if (dt.bits == 32) { out = HE_DTYPE_U32; return true; }
        if (dt.bits == 64) { out = HE_DTYPE_U64; return true; }
        return false;
    case kDLBool:
        if (dt.bits == 8) { out = HE_DTYPE_BOOL; return true; }
        return false;
    default:
        return false;
    }
}

template <class StorageT>
struct DlpackBox {
    std::shared_ptr<StorageT> storage;
    int64_t shape[HEME_RANK]{};
    int64_t strides[HEME_RANK]{};
};

template <class StorageT>
inline void dlpack_box_deleter(DLManagedTensor *self) {
    if (!self) return;
    delete static_cast<DlpackBox<StorageT> *>(self->manager_ctx);
    delete self;
}

template <class StorageT>
inline int dlpack_export_box(const std::shared_ptr<StorageT> &storage, void *data_ptr,
                             DLDeviceType dev_type, int32_t dev_id,
                             uint32_t dtype, uint64_t count,
                             const int64_t *shape, int32_t ndim,
                             bool emit_strides, void **dl_managed_out,
                             int bad_dtype_rc = HE_UNSUPPORTED) {
    if (!storage || !dl_managed_out || ndim < 0 || ndim > HEME_RANK || (ndim > 0 && !shape)) {
        return HE_INVALID;
    }
    DLDataType dldt{};
    if (!heme_dtype_to_dlpack(dtype, dldt)) return bad_dtype_rc;
    uint64_t prod = 1;
    for (int32_t d = 0; d < ndim; ++d) {
        if (shape[d] <= 0) return HE_INVALID;
        const uint64_t dim = static_cast<uint64_t>(shape[d]);
        if (prod > UINT64_MAX / dim) return HE_INVALID;
        prod *= dim;
    }
    if (prod != count) return HE_INVALID;

    auto *box = new (std::nothrow) DlpackBox<StorageT>{};
    auto *mt = new (std::nothrow) DLManagedTensor{};
    if (!box || !mt) {
        delete box;
        delete mt;
        return HE_ALLOC;
    }
    box->storage = storage;
    int64_t st = 1;
    for (int32_t d = ndim - 1; d >= 0; --d) {
        box->shape[d] = shape[d];
        box->strides[d] = st;
        st *= shape[d];
    }
    mt->dl_tensor.data = data_ptr;
    mt->dl_tensor.device = DLDevice{dev_type, dev_id};
    mt->dl_tensor.ndim = ndim;
    mt->dl_tensor.dtype = dldt;
    mt->dl_tensor.shape = ndim > 0 ? box->shape : nullptr;
    mt->dl_tensor.strides = (emit_strides && ndim > 0) ? box->strides : nullptr;
    mt->dl_tensor.byte_offset = 0;
    mt->manager_ctx = box;
    mt->deleter = dlpack_box_deleter<StorageT>;
    *dl_managed_out = mt;
    return HE_OK;
}

inline int dlpack_parse_import(const DLManagedTensor *mt, uint32_t &dtype_out,
                               uint64_t &count_out, uint64_t &bytes_out,
                               bool check_strides = true,
                               int bad_dtype_rc = HE_UNSUPPORTED,
                               int noncontig_rc = HE_UNSUPPORTED) {
    if (!mt) return HE_INVALID;
    const DLTensor &t = mt->dl_tensor;
    if (t.ndim < 0 || t.ndim > HEME_RANK || (t.ndim > 0 && !t.shape)) return HE_INVALID;
    uint32_t dt = 0;
    if (!dlpack_to_heme_dtype(t.dtype, dt)) return bad_dtype_rc;
    uint64_t count = 1;
    for (int32_t d = 0; d < t.ndim; ++d) {
        if (t.shape[d] <= 0) return HE_INVALID;
        const uint64_t dim = static_cast<uint64_t>(t.shape[d]);
        if (count > UINT64_MAX / dim) return HE_INVALID;
        count *= dim;
    }
    if (check_strides && t.strides && t.ndim > 0) {
        int64_t expected = 1;
        for (int32_t d = t.ndim - 1; d >= 0; --d) {
            if (t.shape[d] > 1 && t.strides[d] != expected) return noncontig_rc;
            expected *= t.shape[d];
        }
    }
    uint64_t bytes = 0;
    if (!dtype_byte_size(dt, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
    if (!t.data && bytes > 0) return HE_INVALID;
    dtype_out = dt;
    count_out = count;
    bytes_out = bytes;
    return HE_OK;
}

struct PinnedHostAllocator {
    struct Rec { size_t bytes = 0; bool locked = false; };
    std::mutex mu;
    std::unordered_map<void *, Rec> map;

    static PinnedHostAllocator &instance() {
        // Never destroyed: cuda/bridge.c frees live pinned handles after C++ statics are gone.
        static PinnedHostAllocator &reg = *new PinnedHostAllocator;
        return reg;
    }

    static int alloc(size_t byte_len, void **ptr_out, bool zero_init = false) {
        if (!ptr_out) return HE_INVALID;
        if (byte_len > SIZE_MAX - 63u) return HE_ALLOC;
        const size_t aligned = ((byte_len + 63u) & ~size_t(63u));
        const size_t alloc_sz = aligned > 0 ? aligned : 64u;
        void *mem = nullptr;
        bool locked = false;
#if defined(_WIN32)
        mem = _aligned_malloc(alloc_sz, 64u);
#else
        if (posix_memalign(&mem, 64u, alloc_sz) != 0) mem = nullptr;
#if defined(__unix__) || defined(__APPLE__)
        if (mem && aligned > 0 && mlock(mem, aligned) == 0) locked = true;
#endif
#endif
        if (!mem) return HE_ALLOC;
        if (zero_init) std::memset(mem, 0, alloc_sz);
        {
            auto &reg = instance();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.map[mem] = Rec{aligned, locked};
        }
        *ptr_out = mem;
        return HE_OK;
    }

    static int free_ptr(void *ptr) {
        if (!ptr) return HE_OK;
        Rec rec{};
        {
            auto &reg = instance();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto it = reg.map.find(ptr);
            if (it != reg.map.end()) {
                rec = it->second;
                reg.map.erase(it);
            }
        }
#if defined(_WIN32)
        _aligned_free(ptr);
#else
#if defined(__unix__) || defined(__APPLE__)
        if (rec.locked && rec.bytes > 0) munlock(ptr, rec.bytes);
#endif
        std::free(ptr);
#endif
        return HE_OK;
    }
};

} // namespace heme
