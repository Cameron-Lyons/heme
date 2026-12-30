// Shared DLPack v1.0 <-> HemeDType conversion utilities for native backends.
#pragma once

#include "../../cuda/api.h"
#include "dlpack.h"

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

} // namespace heme
