// Shared host/device strided indexing, sliding-window arithmetic, bit/dtype helpers, and scalar math ops.
#pragma once

#include "../../cuda/api.h"
#include <math.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif
#if defined(__CUDACC__) || defined(__HIPCC__)
#define HE_INLINE __host__ __device__ inline
#else
#define HE_INLINE inline
#endif

namespace heme {

// Attention skips blocks of keys that the mask hides, if a check before it found Q, K and V finite. Each group of the
// check has one word of scratch memory. With fewer keys the check costs more than it saves, so nothing is skipped.
constexpr uint32_t kAttnChecks = 64;
constexpr uint32_t kAttnSkipMinKeys = 128;
constexpr uint32_t kAttnSkipMinKeysMetal = 256;  // measured on an M4
constexpr uint32_t kAttnSkipMinKeysTensor = 768; // for the tensor cores on CUDA, measured on a T4

// --- Op classification helpers ---

HE_INLINE bool is_basic_unary_op(uint64_t op) {
    return op >= HE_NEG && op <= HE_POSITIVE;
}

HE_INLINE bool is_ext_unary_op(uint64_t op) {
    return op >= HE_ABS && op <= HE_GELU;
}

HE_INLINE bool is_unary_op(uint64_t op) {
    return is_basic_unary_op(op) || is_ext_unary_op(op);
}

// Unary functions that map integers to integers. The others need floats, whatever the output type.
HE_INLINE bool is_int_unary_op(uint64_t op) {
    return op == HE_COPY || op == HE_GATHER || op == HE_NEG || op == HE_SQUARE || op == HE_RELU || op == HE_POSITIVE ||
           op == HE_ABS || op == HE_SIGN || op == HE_FLOOR || op == HE_CEIL || op == HE_ROUND;
}

HE_INLINE bool is_basic_binary_op(uint64_t op) {
    return op >= HE_ADD && op <= HE_DIV;
}

HE_INLINE bool is_ext_binary_op(uint64_t op) {
    return op >= HE_POW && op <= HE_GE;
}

HE_INLINE bool is_binary_op(uint64_t op) {
    return is_basic_binary_op(op) || is_ext_binary_op(op);
}

HE_INLINE bool is_reduce_op(uint64_t op) {
    return op == HE_SUM || op == HE_MEAN || (op >= HE_REDUCE_MAX && op <= HE_ARGMIN);
}

HE_INLINE bool has_a_operand(const HemeSpec &s) {
    if (s.op == HE_LEAF) return false;
    if (s.op == HE_CUSTOM) return s.left[0] == 0 || (s.left[0] & 1ULL) != 0;
    return true;
}

HE_INLINE bool has_b_operand(uint64_t op) {
    return op == HE_MATMUL || is_binary_op(op) ||
           op == HE_SELECT || op == HE_CONCAT || op == HE_RAND_UNIFORM ||
           op == HE_GATHER_AXIS || op == HE_SCATTER_ADD ||
           op == HE_INDEX_SELECT || op == HE_INDEX_ADD ||
           op == HE_QMATMUL || op == HE_CONV3D ||
           op == HE_GROUPED_GEMM || op == HE_PAGED_ATTN ||
           op == HE_OP_FLASH_ATTN_VARLEN;
}

HE_INLINE bool has_b_operand(const HemeSpec &s) {
    if (s.op == HE_CUSTOM) return (s.left[0] & 2ULL) != 0;
    return has_b_operand(s.op);
}

HE_INLINE bool has_c_operand(uint64_t op) {
    return op == HE_SELECT || op == HE_SCATTER_ADD || op == HE_INDEX_ADD ||
           op == HE_GROUPED_GEMM || op == HE_PAGED_ATTN ||
           op == HE_OP_FLASH_ATTN_VARLEN;
}

HE_INLINE bool has_c_operand(const HemeSpec &s) {
    if (s.op == HE_QMATMUL) {
        return s.flags == HE_QUANT_W4A16_INT4 || s.flags == HE_QUANT_W8A8;
    }
    if (s.op == HE_CONV3D) return (s.flags & 1ULL) != 0;
    if (s.op == HE_CUSTOM) return (s.left[0] & 4ULL) != 0;
    return has_c_operand(s.op);
}

// --- ABI v4 dtype metadata and byte-size helpers ---

HE_INLINE bool is_valid_dtype(uint32_t dt) {
    return dt <= HE_DTYPE_U64;
}

HE_INLINE bool is_float_dtype(uint32_t dt) {
    return dt <= HE_DTYPE_F8_E5M2 || dt == HE_DTYPE_F64;
}

HE_INLINE bool is_signed_int_dtype(uint32_t dt) {
    return dt == HE_DTYPE_I8 || dt == HE_DTYPE_I16 || dt == HE_DTYPE_I32 || dt == HE_DTYPE_I64;
}

HE_INLINE bool is_unsigned_int_dtype(uint32_t dt) {
    return dt == HE_DTYPE_U8 || dt == HE_DTYPE_U16 || dt == HE_DTYPE_U32 || dt == HE_DTYPE_U64;
}

HE_INLINE bool is_int_dtype(uint32_t dt) {
    return is_signed_int_dtype(dt) || is_unsigned_int_dtype(dt);
}

HE_INLINE bool is_scalar_dtype(uint32_t dt) {
    return dt <= HE_DTYPE_BOOL || (dt >= HE_DTYPE_F64 && dt <= HE_DTYPE_U64);
}

HE_INLINE bool is_quant_dtype(uint32_t dt) {
    return dt == HE_DTYPE_Q4_NF4 || dt == HE_DTYPE_Q4_0 || dt == HE_DTYPE_Q8_0;
}

HE_INLINE bool dtype_byte_size(uint32_t dtype, uint64_t count, uint64_t &bytes_out) {
    if (count == 0) {
        bytes_out = 0;
        return true;
    }
    switch (dtype) {
    case HE_DTYPE_F32:
    case HE_DTYPE_I32:
    case HE_DTYPE_U32:
        if (count > UINT64_MAX / 4ULL) return false;
        bytes_out = count * 4ULL;
        return true;
    case HE_DTYPE_F16:
    case HE_DTYPE_BF16:
    case HE_DTYPE_I16:
    case HE_DTYPE_U16:
        if (count > UINT64_MAX / 2ULL) return false;
        bytes_out = count * 2ULL;
        return true;
    case HE_DTYPE_F8_E4M3:
    case HE_DTYPE_F8_E5M2:
    case HE_DTYPE_I8:
    case HE_DTYPE_U8:
    case HE_DTYPE_BOOL:
        bytes_out = count;
        return true;
    case HE_DTYPE_F64:
    case HE_DTYPE_I64:
    case HE_DTYPE_U64:
        if (count > UINT64_MAX / 8ULL) return false;
        bytes_out = count * 8ULL;
        return true;
    case HE_DTYPE_Q4_NF4:
    case HE_DTYPE_Q4_0:
        if ((count & 31ULL) != 0) return false;
        if ((count >> 5) > UINT64_MAX / 18ULL) return false;
        bytes_out = (count >> 5) * 18ULL;
        return true;
    case HE_DTYPE_Q8_0:
        if ((count & 31ULL) != 0) return false;
        if ((count >> 5) > UINT64_MAX / 34ULL) return false;
        bytes_out = (count >> 5) * 34ULL;
        return true;
    default:
        return false;
    }
}

// --- Bit conversion and mixed-precision rounding helpers ---

HE_INLINE uint32_t float_to_bits(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__float_as_uint(v));
#else
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
#endif
}

HE_INLINE float bits_to_float(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

// Round-to-nearest-even FP32 -> BF16 (pure integer ops; compiles on sm_75..sm_120 and host).
HE_INLINE uint16_t f32_to_bf16_rne(float x) {
    const uint32_t bits = float_to_bits(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

HE_INLINE float bf16_to_f32(uint16_t h) {
    return bits_to_float(static_cast<uint32_t>(h) << 16);
}

// Round-to-nearest-even FP32 -> FP16 (hardware cvt on CUDA device, IEEE-754 RNE on host).
HE_INLINE uint16_t f32_to_f16_rne(float x) {
#ifdef __CUDA_ARCH__
    return __half_as_ushort(__float2half_rn(x));
#else
    const uint32_t bits = float_to_bits(x);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        const uint16_t payload = static_cast<uint16_t>((abs_bits >> 13) & 0x03ffu);
        return static_cast<uint16_t>(sign | 0x7e00u | payload);
    }
    if (abs_bits >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) return sign;
        const int exp = static_cast<int>(abs_bits >> 23) - 127;
        const uint32_t mant = (abs_bits & 0x007fffffu) | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(-14 - exp + 13);
        const uint32_t half_ulp = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t q = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t exp = ((abs_bits >> 23) - 127u + 15u);
    const uint32_t mant = abs_bits & 0x007fffffu;
    const uint32_t rounded = mant + 0x00000fffu + ((mant >> 13) & 1u);
    const uint32_t h_exp = exp + (rounded >> 23);
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | ((rounded >> 13) & 0x03ffu));
#endif
}

HE_INLINE float f16_to_f32(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_float(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return bits_to_float(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return bits_to_float(sign | 0x7f800000u);
        return bits_to_float(sign | 0x7fc00000u | (mant << 13));
    }
    return bits_to_float(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// Round FP32 to TF32 precision (10-bit mantissa, 8-bit exponent, RNE) for host reference simulation.
HE_INLINE float f32_round_tf32(float x) {
    const uint32_t bits = float_to_bits(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    const uint32_t bias = 0x00000fffu + ((bits >> 13) & 1u);
    return bits_to_float((bits + bias) & ~0x00001fffu);
}

// OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant; no Inf, 0x7F/0xFF = NaN, max = 448.0).
HE_INLINE uint8_t f32_to_f8_e4m3_rne(float x) {
    const uint32_t bits = float_to_bits(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu); // NaN / Inf -> NaN
    if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu); // Saturate to 448.0
    if (abs_bits < 0x3c800000u) {
        if (abs_bits < 0x3a800000u) return sign;
        const int exp = static_cast<int>(abs_bits >> 23) - 127;
        const uint32_t sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(14 - exp);
        const uint32_t half_ulp = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = sig & rem_mask;
        uint32_t q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t exp = (abs_bits >> 23) - 120u;
    const uint32_t mant = abs_bits & 0x007fffffu;
    const uint32_t rounded = mant + 0x0007ffffu + ((mant >> 20) & 1u);
    const uint32_t e_out = exp + (rounded >> 23);
    const uint32_t m_out = (rounded >> 20) & 0x07u;
    if (e_out > 15u || (e_out == 15u && m_out >= 7u)) return static_cast<uint8_t>(sign | 0x7eu);
    return static_cast<uint8_t>(sign | (e_out << 3) | m_out);
}

HE_INLINE float f8_e4m3_to_f32(uint8_t v) {
    const uint32_t sign = static_cast<uint32_t>(v & 0x80u) << 24;
    const uint32_t exp = (v >> 3) & 0x0fu;
    const uint32_t mant = v & 0x07u;
    if (exp == 0x0fu && mant == 0x07u) return bits_to_float(sign | 0x7fc00000u);
    if (exp == 0u) {
        if (mant == 0u) return bits_to_float(sign);
        uint32_t m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x07u;
        return bits_to_float(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 20));
    }
    return bits_to_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

// OCP FP8 E5M2 (1 sign, 5 exp bias 15, 2 mant; Inf = 0x7C/0xFC, NaN = 0x7D..0x7F, max = 57344.0).
HE_INLINE uint8_t f32_to_f8_e5m2_rne(float x) {
    const uint32_t bits = float_to_bits(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
    if (abs_bits >= 0x47800000u) return static_cast<uint8_t>(sign | 0x7cu);
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x37000000u) return sign;
        const int exp = static_cast<int>(abs_bits >> 23) - 127;
        const uint32_t sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(7 - exp);
        const uint32_t half_ulp = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = sig & rem_mask;
        uint32_t q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t exp = (abs_bits >> 23) - 112u;
    const uint32_t mant = abs_bits & 0x007fffffu;
    const uint32_t rounded = mant + 0x000fffffu + ((mant >> 21) & 1u);
    const uint32_t e_out = exp + (rounded >> 23);
    const uint32_t m_out = (rounded >> 21) & 0x03u;
    if (e_out >= 31u) return static_cast<uint8_t>(sign | 0x7cu);
    return static_cast<uint8_t>(sign | (e_out << 2) | m_out);
}

HE_INLINE float f8_e5m2_to_f32(uint8_t v) {
    const uint32_t sign = static_cast<uint32_t>(v & 0x80u) << 24;
    const uint32_t exp = (v >> 2) & 0x1fu;
    const uint32_t mant = v & 0x03u;
    if (exp == 31u) {
        if (mant == 0u) return bits_to_float(sign | 0x7f800000u);
        return bits_to_float(sign | 0x7fc00000u | (mant << 21));
    }
    if (exp == 0u) {
        if (mant == 0u) return bits_to_float(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x04u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03u;
        return bits_to_float(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 21));
    }
    return bits_to_float(sign | ((exp + 112u) << 23) | (mant << 21));
}

// QLoRA 4-bit NormalFloat codebook (pure constant switch -> zero local stack frame on CUDA).
HE_INLINE float nf4_dequant_nibble(uint8_t q) {
    switch (q & 0x0fu) {
    case 0:  return -1.0f;
    case 1:  return -0.6961928009986877f;
    case 2:  return -0.5250730514526367f;
    case 3:  return -0.39491748809814453f;
    case 4:  return -0.28444138169288635f;
    case 5:  return -0.18477343022823334f;
    case 6:  return -0.09105003625154495f;
    case 7:  return  0.0f;
    case 8:  return  0.07958029955625534f;
    case 9:  return  0.16093020141124725f;
    case 10: return  0.24611230194568634f;
    case 11: return  0.33791524171829224f;
    case 12: return  0.44070982933044434f;
    case 13: return  0.5626170039176941f;
    case 14: return  0.7229568362236023f;
    default: return  1.0f;
    }
}

HE_INLINE uint16_t load_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// Generic scalar dtype load/store helpers for host & device (with native f64/i64/u64 fidelity).
HE_INLINE float load_scalar_as_f32(const void *buf, uint32_t dtype, uint64_t idx) {
    switch (dtype) {
    case HE_DTYPE_F32: return static_cast<const float *>(buf)[idx];
    case HE_DTYPE_F64: return static_cast<float>(static_cast<const double *>(buf)[idx]);
    case HE_DTYPE_F16: return f16_to_f32(static_cast<const uint16_t *>(buf)[idx]);
    case HE_DTYPE_BF16: return bf16_to_f32(static_cast<const uint16_t *>(buf)[idx]);
    case HE_DTYPE_F8_E4M3: return f8_e4m3_to_f32(static_cast<const uint8_t *>(buf)[idx]);
    case HE_DTYPE_F8_E5M2: return f8_e5m2_to_f32(static_cast<const uint8_t *>(buf)[idx]);
    case HE_DTYPE_I32: return static_cast<float>(static_cast<const int32_t *>(buf)[idx]);
    case HE_DTYPE_I64: return static_cast<float>(static_cast<const int64_t *>(buf)[idx]);
    case HE_DTYPE_I16: return static_cast<float>(static_cast<const int16_t *>(buf)[idx]);
    case HE_DTYPE_I8: return static_cast<float>(static_cast<const int8_t *>(buf)[idx]);
    case HE_DTYPE_U8: return static_cast<float>(static_cast<const uint8_t *>(buf)[idx]);
    case HE_DTYPE_U16: return static_cast<float>(static_cast<const uint16_t *>(buf)[idx]);
    case HE_DTYPE_U32: return static_cast<float>(static_cast<const uint32_t *>(buf)[idx]);
    case HE_DTYPE_U64: return static_cast<float>(static_cast<const uint64_t *>(buf)[idx]);
    case HE_DTYPE_BOOL: return static_cast<const uint8_t *>(buf)[idx] ? 1.0f : 0.0f;
    default: return 0.0f;
    }
}

// A negative float gives 0, like in heme's own runtime. The plain conversion is undefined, and CPUs and GPUs differ.
template <typename T, typename F>
HE_INLINE T to_unsigned(F v) { return static_cast<T>(v > F(0) ? v : F(0)); }

HE_INLINE void store_f32_as_scalar(void *buf, uint32_t dtype, uint64_t idx, float v) {
    switch (dtype) {
    case HE_DTYPE_F32:
        static_cast<float *>(buf)[idx] = v;
        break;
    case HE_DTYPE_F64:
        static_cast<double *>(buf)[idx] = static_cast<double>(v);
        break;
    case HE_DTYPE_F16:
        static_cast<uint16_t *>(buf)[idx] = f32_to_f16_rne(v);
        break;
    case HE_DTYPE_BF16:
        static_cast<uint16_t *>(buf)[idx] = f32_to_bf16_rne(v);
        break;
    case HE_DTYPE_F8_E4M3:
        static_cast<uint8_t *>(buf)[idx] = f32_to_f8_e4m3_rne(v);
        break;
    case HE_DTYPE_F8_E5M2:
        static_cast<uint8_t *>(buf)[idx] = f32_to_f8_e5m2_rne(v);
        break;
    case HE_DTYPE_I32:
        static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(v);
        break;
    case HE_DTYPE_I64:
        static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(v);
        break;
    case HE_DTYPE_I16:
        static_cast<int16_t *>(buf)[idx] = static_cast<int16_t>(v);
        break;
    case HE_DTYPE_I8:
        static_cast<int8_t *>(buf)[idx] = static_cast<int8_t>(v);
        break;
    case HE_DTYPE_U8:
        static_cast<uint8_t *>(buf)[idx] = to_unsigned<uint8_t>(v);
        break;
    case HE_DTYPE_U16:
        static_cast<uint16_t *>(buf)[idx] = to_unsigned<uint16_t>(v);
        break;
    case HE_DTYPE_U32:
        static_cast<uint32_t *>(buf)[idx] = to_unsigned<uint32_t>(v);
        break;
    case HE_DTYPE_U64:
        static_cast<uint64_t *>(buf)[idx] = to_unsigned<uint64_t>(v);
        break;
    case HE_DTYPE_BOOL:
        static_cast<uint8_t *>(buf)[idx] = (v != 0.0f) ? 1u : 0u;
        break;
    default:
        break;
    }
}

HE_INLINE double load_scalar_as_f64(const void *buf, uint32_t dtype, uint64_t idx) {
    switch (dtype) {
    case HE_DTYPE_F64: return static_cast<const double *>(buf)[idx];
    case HE_DTYPE_F32: return static_cast<double>(static_cast<const float *>(buf)[idx]);
    case HE_DTYPE_I32: return static_cast<double>(static_cast<const int32_t *>(buf)[idx]);
    case HE_DTYPE_I64: return static_cast<double>(static_cast<const int64_t *>(buf)[idx]);
    case HE_DTYPE_U32: return static_cast<double>(static_cast<const uint32_t *>(buf)[idx]);
    case HE_DTYPE_U64: return static_cast<double>(static_cast<const uint64_t *>(buf)[idx]);
    default: return static_cast<double>(load_scalar_as_f32(buf, dtype, idx));
    }
}

HE_INLINE void store_f64_as_scalar(void *buf, uint32_t dtype, uint64_t idx, double v) {
    switch (dtype) {
    case HE_DTYPE_F64: static_cast<double *>(buf)[idx] = v; break;
    case HE_DTYPE_F32: static_cast<float *>(buf)[idx] = static_cast<float>(v); break;
    case HE_DTYPE_I64: static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(v); break;
    case HE_DTYPE_U64: static_cast<uint64_t *>(buf)[idx] = to_unsigned<uint64_t>(v); break;
    case HE_DTYPE_I32: static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(v); break;
    case HE_DTYPE_U32: static_cast<uint32_t *>(buf)[idx] = to_unsigned<uint32_t>(v); break;
    case HE_DTYPE_I16: static_cast<int16_t *>(buf)[idx] = static_cast<int16_t>(v); break;
    case HE_DTYPE_U16: static_cast<uint16_t *>(buf)[idx] = to_unsigned<uint16_t>(v); break;
    case HE_DTYPE_I8: static_cast<int8_t *>(buf)[idx] = static_cast<int8_t>(v); break;
    case HE_DTYPE_U8: static_cast<uint8_t *>(buf)[idx] = to_unsigned<uint8_t>(v); break;
    case HE_DTYPE_BOOL: static_cast<uint8_t *>(buf)[idx] = (v != 0.0) ? 1u : 0u; break;
    default: store_f32_as_scalar(buf, dtype, idx, static_cast<float>(v)); break;
    }
}

HE_INLINE int64_t load_scalar_as_i64(const void *buf, uint32_t dtype, uint64_t idx) {
    switch (dtype) {
    case HE_DTYPE_I64: return static_cast<const int64_t *>(buf)[idx];
    case HE_DTYPE_I32: return static_cast<int64_t>(static_cast<const int32_t *>(buf)[idx]);
    case HE_DTYPE_I16: return static_cast<int64_t>(static_cast<const int16_t *>(buf)[idx]);
    case HE_DTYPE_I8: return static_cast<int64_t>(static_cast<const int8_t *>(buf)[idx]);
    case HE_DTYPE_U64: return static_cast<int64_t>(static_cast<const uint64_t *>(buf)[idx]);
    case HE_DTYPE_U32: return static_cast<int64_t>(static_cast<const uint32_t *>(buf)[idx]);
    case HE_DTYPE_U16: return static_cast<int64_t>(static_cast<const uint16_t *>(buf)[idx]);
    case HE_DTYPE_U8: return static_cast<int64_t>(static_cast<const uint8_t *>(buf)[idx]);
    case HE_DTYPE_BOOL: return static_cast<const uint8_t *>(buf)[idx] ? 1LL : 0LL;
    case HE_DTYPE_F64: return static_cast<int64_t>(static_cast<const double *>(buf)[idx]);
    default: return static_cast<int64_t>(load_scalar_as_f32(buf, dtype, idx));
    }
}

HE_INLINE void store_i64_as_scalar(void *buf, uint32_t dtype, uint64_t idx, int64_t v) {
    switch (dtype) {
    case HE_DTYPE_I64: static_cast<int64_t *>(buf)[idx] = v; break;
    case HE_DTYPE_I32: static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(v); break;
    case HE_DTYPE_I16: static_cast<int16_t *>(buf)[idx] = static_cast<int16_t>(v); break;
    case HE_DTYPE_I8: static_cast<int8_t *>(buf)[idx] = static_cast<int8_t>(v); break;
    case HE_DTYPE_U64: static_cast<uint64_t *>(buf)[idx] = static_cast<uint64_t>(v); break;
    case HE_DTYPE_U32: static_cast<uint32_t *>(buf)[idx] = static_cast<uint32_t>(v); break;
    case HE_DTYPE_U16: static_cast<uint16_t *>(buf)[idx] = static_cast<uint16_t>(v); break;
    case HE_DTYPE_U8: static_cast<uint8_t *>(buf)[idx] = static_cast<uint8_t>(v); break;
    case HE_DTYPE_BOOL: static_cast<uint8_t *>(buf)[idx] = (v != 0) ? 1u : 0u; break;
    case HE_DTYPE_F64: static_cast<double *>(buf)[idx] = static_cast<double>(v); break;
    default: store_f32_as_scalar(buf, dtype, idx, static_cast<float>(v)); break;
    }
}

HE_INLINE uint64_t load_scalar_as_u64(const void *buf, uint32_t dtype, uint64_t idx) {
    switch (dtype) {
    case HE_DTYPE_U64: return static_cast<const uint64_t *>(buf)[idx];
    case HE_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(buf)[idx]);
    case HE_DTYPE_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(buf)[idx]);
    case HE_DTYPE_U8: return static_cast<uint64_t>(static_cast<const uint8_t *>(buf)[idx]);
    case HE_DTYPE_BOOL: return static_cast<const uint8_t *>(buf)[idx] ? 1ULL : 0ULL;
    default: return static_cast<uint64_t>(load_scalar_as_i64(buf, dtype, idx));
    }
}

HE_INLINE void store_u64_as_scalar(void *buf, uint32_t dtype, uint64_t idx, uint64_t v) {
    switch (dtype) {
    case HE_DTYPE_U64: static_cast<uint64_t *>(buf)[idx] = v; break;
    case HE_DTYPE_U32: static_cast<uint32_t *>(buf)[idx] = static_cast<uint32_t>(v); break;
    case HE_DTYPE_U16: static_cast<uint16_t *>(buf)[idx] = static_cast<uint16_t>(v); break;
    case HE_DTYPE_U8: static_cast<uint8_t *>(buf)[idx] = static_cast<uint8_t>(v); break;
    case HE_DTYPE_I64: static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(v); break;
    case HE_DTYPE_I32: static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(v); break;
    case HE_DTYPE_I16: static_cast<int16_t *>(buf)[idx] = static_cast<int16_t>(v); break;
    case HE_DTYPE_I8: static_cast<int8_t *>(buf)[idx] = static_cast<int8_t>(v); break;
    case HE_DTYPE_BOOL: static_cast<uint8_t *>(buf)[idx] = (v != 0) ? 1u : 0u; break;
    case HE_DTYPE_F64: static_cast<double *>(buf)[idx] = static_cast<double>(v); break;
    default: store_f32_as_scalar(buf, dtype, idx, static_cast<float>(v)); break;
    }
}

HE_INLINE int64_t load_index_i64(const void *buf, uint32_t dtype, uint64_t idx) {
    if (dtype == HE_DTYPE_I32) return static_cast<int64_t>(static_cast<const int32_t *>(buf)[idx]);
    if (dtype == HE_DTYPE_I64) return static_cast<const int64_t *>(buf)[idx];
    if (dtype == HE_DTYPE_U32) return static_cast<int64_t>(static_cast<const uint32_t *>(buf)[idx]);
    if (dtype == HE_DTYPE_U64) return static_cast<int64_t>(static_cast<const uint64_t *>(buf)[idx]);
    if (dtype == HE_DTYPE_I16) return static_cast<int64_t>(static_cast<const int16_t *>(buf)[idx]);
    if (dtype == HE_DTYPE_U16) return static_cast<int64_t>(static_cast<const uint16_t *>(buf)[idx]);
    if (dtype == HE_DTYPE_F64) return static_cast<int64_t>(static_cast<const double *>(buf)[idx]);
    return static_cast<int64_t>(static_cast<const float *>(buf)[idx]);
}

HE_INLINE bool decode_index_typed(const void *buf, uint32_t dtype, uint64_t elem_idx,
                                  uint64_t limit, uint64_t &out_idx) {
    if (dtype == HE_DTYPE_I64 || dtype == HE_DTYPE_I32 || dtype == HE_DTYPE_I16 ||
        dtype == HE_DTYPE_I8) {
        const int64_t v = load_scalar_as_i64(buf, dtype, elem_idx);
        if (v < 0 || static_cast<uint64_t>(v) >= limit) return false;
        out_idx = static_cast<uint64_t>(v);
        return true;
    }
    if (dtype == HE_DTYPE_U64 || dtype == HE_DTYPE_U32 || dtype == HE_DTYPE_U16 ||
        dtype == HE_DTYPE_U8) {
        const uint64_t v = load_scalar_as_u64(buf, dtype, elem_idx);
        if (v >= limit) return false;
        out_idx = v;
        return true;
    }
    const double v = load_scalar_as_f64(buf, dtype, elem_idx);
    if (!(v >= 0.0) || v > 9007199254740992.0) return false;
    const uint64_t idx = static_cast<uint64_t>(v);
    if (static_cast<double>(idx) != v || idx >= limit) return false;
    out_idx = idx;
    return true;
}

// Deterministic Philox-2x32-10 counter-based RNG in [0, 1) for in-kernel FlashAttention dropout.
HE_INLINE float philox_uniform(uint64_t seed, uint64_t subseq, uint64_t index) {
    uint32_t c0 = static_cast<uint32_t>(index);
    uint32_t c1 = static_cast<uint32_t>(index >> 32) ^ static_cast<uint32_t>(subseq);
    uint32_t k0 = static_cast<uint32_t>(seed);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32) ^ static_cast<uint32_t>(subseq >> 32);
    constexpr uint32_t M0 = 0xD256D193u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    for (int round = 0; round < 10; ++round) {
        const uint64_t prod = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
        const uint32_t hi = static_cast<uint32_t>(prod >> 32);
        const uint32_t lo = static_cast<uint32_t>(prod);
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += W0;
    }
    const uint32_t r = c0 ^ k1;
    return static_cast<float>(r >> 8) * 5.9604644775390625e-8f;
}

// --- Bounds-checked integer index decoding (f32 exact integer in [0, limit)) ---

HE_INLINE bool decode_index(float v, uint64_t limit, uint64_t &out_idx) {
    if (!(v >= 0.0f) || v > 16777216.0f) return false;
    const uint64_t idx = static_cast<uint64_t>(v);
    if (static_cast<float>(idx) != v || idx >= limit) return false;
    out_idx = idx;
    return true;
}

// --- Deterministic SplitMix64 counter-based uniform RNG (bit-exact with CPU) ---

HE_INLINE uint64_t rand_uniform_base(float seed, float counter) {
    const uint64_t s = static_cast<uint64_t>(float_to_bits(seed));
    const uint64_t c = static_cast<uint64_t>(float_to_bits(counter));
    return 0x9e3779b97f4a7c15ULL +
           s * 0xbf58476d1ce4e5b9ULL +
           c * 0x94d049bb133111ebULL;
}

HE_INLINE float rand_uniform_value(uint64_t base, uint64_t i) {
    uint64_t z = i + base;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>(static_cast<uint32_t>(z >> 40)) * 5.9604644775390625e-8f;
}

// --- Deterministic Top-K strict weak ordering (bit-exact with CPU) ---

HE_INLINE bool topk_better(float va, uint64_t ia, float vb, uint64_t ib, bool largest) {
    const bool a_nan = (va != va);
    const bool b_nan = (vb != vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

// --- Strided index arithmetic ---

HE_INLINE uint64_t offset(const HemeSpec &s, uint64_t i, const uint64_t *stride) {
    if (s.rank == 0) return i;
    uint64_t pos = 0;
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint64_t width = s.dims[d - 1];
        pos += (i % width) * stride[d - 1];
        i /= width;
    }
    return pos + i * stride[0];
}

HE_INLINE uint64_t offset32(const HemeSpec &s, uint32_t i, const uint64_t *stride) {
    if (s.rank == 0) return i;
    uint64_t pos = 0;
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint32_t width = static_cast<uint32_t>(s.dims[d - 1]);
        const uint32_t q = i / width;
        const uint32_t r = i - q * width;
        pos += static_cast<uint64_t>(r) * stride[d - 1];
        i = q;
    }
    return pos + static_cast<uint64_t>(i) * stride[0];
}

HE_INLINE void offsets(const HemeSpec &s, uint64_t i, uint64_t &la, uint64_t &lb) {
    if (s.rank == 0) {
        la = lb = i;
        return;
    }
    uint64_t pa = 0, pb = 0;
    if (s.count <= UINT32_MAX) {
        uint32_t idx = static_cast<uint32_t>(i);
        for (uint64_t d = s.rank; d > 1; --d) {
            const uint32_t width = static_cast<uint32_t>(s.dims[d - 1]);
            const uint32_t q = idx / width;
            const uint32_t r = idx - q * width;
            pa += static_cast<uint64_t>(r) * s.left[d - 1];
            pb += static_cast<uint64_t>(r) * s.right[d - 1];
            idx = q;
        }
        la = pa + static_cast<uint64_t>(idx) * s.left[0];
        lb = pb + static_cast<uint64_t>(idx) * s.right[0];
        return;
    }
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint64_t width = s.dims[d - 1];
        const uint64_t q = i / width;
        const uint64_t r = i - q * width;
        pa += r * s.left[d - 1];
        pb += r * s.right[d - 1];
        i = q;
    }
    la = pa + i * s.left[0];
    lb = pb + i * s.right[0];
}

// --- Sliding window operations (supporting symmetric, asymmetric, and dilated windows) ---

HE_INLINE void window_params(const HemeSpec &s, uint64_t &stride_h, uint64_t &pad_h,
                             uint64_t &stride_w, uint64_t &pad_w,
                             uint64_t &dil_h, uint64_t &dil_w) {
    stride_h = s.left[2];
    pad_h = s.left[3];
    if (s.left[6] != 0 || s.left[7] != 0 || s.left[4] != 0 || s.left[5] != 0) {
        stride_w = s.left[4] ? s.left[4] : stride_h;
        pad_w = s.left[5];
        dil_h = s.left[6] ? s.left[6] : 1;
        dil_w = s.left[7] ? s.left[7] : 1;
    } else {
        stride_w = stride_h;
        pad_w = pad_h;
        dil_h = 1;
        dil_w = 1;
    }
}

// NHWC input and [batch, rows, cols, kh, kw, channels] patches.
// Each fold thread owns one pixel, so overlapping windows need no atomics.
template <typename T, typename Idx, typename Src>
HE_INLINE T window_value_impl(const HemeSpec &s, Idx i, const Src &src) {
    const Idx h = static_cast<Idx>(s.dims[1]);
    const Idx w = static_cast<Idx>(s.dims[2]);
    const Idx channels = static_cast<Idx>(s.dims[3]);
    const Idx kh = static_cast<Idx>(s.left[0]);
    const Idx kw = static_cast<Idx>(s.left[1]);
    uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
    window_params(s, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);
    const Idx c = i % channels;
    i /= channels;
    if (s.op == HE_UNFOLD) {
        const Idx dx = i % kw;
        i /= kw;
        const Idx dy = i % kh;
        i /= kh;
        const Idx out_cols = static_cast<Idx>(s.cols);
        const Idx out_rows = static_cast<Idx>(s.rows);
        const uint64_t x = static_cast<uint64_t>(i % out_cols) * stride_w + static_cast<uint64_t>(dx) * dil_w;
        i /= out_cols;
        const uint64_t y = static_cast<uint64_t>(i % out_rows) * stride_h + static_cast<uint64_t>(dy) * dil_h;
        if (x < pad_w || y < pad_h || x - pad_w >= s.dims[2] || y - pad_h >= s.dims[1]) return 0;
        const uint64_t row = static_cast<uint64_t>(i / out_rows) * s.dims[1] + (y - pad_h);
        return src[(row * s.dims[2] + (x - pad_w)) * s.dims[3] + c];
    }
    const uint64_t x = static_cast<uint64_t>(i % w) + pad_w;
    i /= w;
    const uint64_t y = static_cast<uint64_t>(i % h) + pad_h;
    const uint64_t batch = static_cast<uint64_t>(i / h);
    T sum = 0;
    for (uint64_t dy = s.left[0]; dy-- > 0;) {
        const uint64_t dy_d = dy * dil_h;
        if (dy_d > y || (y - dy_d) % stride_h) continue;
        const uint64_t r = (y - dy_d) / stride_h;
        if (r >= s.rows) continue;
        for (uint64_t dx = s.left[1]; dx-- > 0;) {
            const uint64_t dx_d = dx * dil_w;
            if (dx_d > x || (x - dx_d) % stride_w) continue;
            const uint64_t col = (x - dx_d) / stride_w;
            if (col >= s.cols) continue;
            const uint64_t patch = (batch * s.rows + r) * s.cols + col;
            sum += src[((patch * s.left[0] + dy) * s.left[1] + dx) * s.dims[3] + c];
        }
    }
    return sum;
}

// `src[k]` is element `k` of the input: a pointer, or a `ScalarSrc` below.
template <typename T, typename Src>
HE_INLINE T window_value_as(const HemeSpec &s, uint64_t i, const Src &src) {
    if (s.count <= UINT32_MAX && s.dims[1] <= UINT32_MAX && s.dims[2] <= UINT32_MAX &&
        s.dims[3] <= UINT32_MAX && s.left[0] <= UINT32_MAX && s.left[1] <= UINT32_MAX &&
        s.rows <= UINT32_MAX && s.cols <= UINT32_MAX) {
        return window_value_impl<T, uint32_t>(s, static_cast<uint32_t>(i), src);
    }
    return window_value_impl<T, uint64_t>(s, i, src);
}

HE_INLINE float window_value(const HemeSpec &s, uint64_t i, const float *src) {
    return window_value_as<float>(s, i, src);
}

template <typename T>
struct ScalarSrc {
    const void *buf;
    uint32_t dtype;
    HE_INLINE T operator[](uint64_t k) const;
};
template <> HE_INLINE float ScalarSrc<float>::operator[](uint64_t k) const { return load_scalar_as_f32(buf, dtype, k); }
template <> HE_INLINE double ScalarSrc<double>::operator[](uint64_t k) const { return load_scalar_as_f64(buf, dtype, k); }
template <> HE_INLINE uint64_t ScalarSrc<uint64_t>::operator[](uint64_t k) const { return load_scalar_as_u64(buf, dtype, k); }

// Element `i` of an unfold or fold on any scalar types. Exact for integers and F64.
HE_INLINE void window_value_typed(const HemeSpec &s, uint64_t i, const void *src, uint32_t src_dt,
                                  void *dst, uint32_t dst_dt) {
    if (src_dt == HE_DTYPE_F64 || dst_dt == HE_DTYPE_F64) {
        store_f64_as_scalar(dst, dst_dt, i, window_value_as<double>(s, i, ScalarSrc<double>{src, src_dt}));
    } else if (is_float_dtype(src_dt) || is_float_dtype(dst_dt)) {
        store_f32_as_scalar(dst, dst_dt, i, window_value_as<float>(s, i, ScalarSrc<float>{src, src_dt}));
    } else {
        const uint64_t sum = window_value_as<uint64_t>(s, i, ScalarSrc<uint64_t>{src, src_dt});
        store_i64_as_scalar(dst, dst_dt, i, static_cast<int64_t>(sum));
    }
}

// --- Scalar pointwise operations (basic subset kept lean for zero-spill fused kernels) ---

HE_INLINE float apply_unary_basic(uint64_t op, float x) {
    switch (op) {
    case HE_COPY:
    case HE_GATHER: return x;
    case HE_NEG: return -x;
    case HE_SQUARE: return x * x;
    case HE_SQRT: return sqrtf(x);
    case HE_EXP: return expf(x);
    case HE_LOG: return logf(x);
    case HE_TANH: return tanhf(x);
    case HE_SIGMOID: {
        const float z = expf(-fabsf(x));
        return x >= 0 ? 1 / (1 + z) : z / (1 + z);
    }
    case HE_SOFTPLUS: return fmaxf(x, 0) + log1pf(expf(-fabsf(x)));
    case HE_RELU: return x < 0 ? 0 : x;
    case HE_POSITIVE: return x > 0 ? 1 : 0;
    default: return NAN;
    }
}

HE_INLINE float apply_unary_ext_simple(uint64_t op, float x) {
    switch (op) {
    case HE_ABS: return fabsf(x);
    case HE_SIGN:
        if (x > 0.0f) return 1.0f;
        if (x < 0.0f) return -1.0f;
        return x == 0.0f ? 0.0f : x;
    case HE_RSQRT: return 1.0f / sqrtf(x);
    case HE_FLOOR: return floorf(x);
    case HE_CEIL: return ceilf(x);
    case HE_ROUND: return roundf(x);
    case HE_SILU: {
        const float z = expf(-fabsf(x));
        const float s = x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
        return x * s;
    }
    default: return NAN;
    }
}

HE_INLINE float apply_unary_ext(uint64_t op, float x) {
    switch (op) {
    case HE_SIN: return sinf(x);
    case HE_COS: return cosf(x);
    case HE_ERF: return erff(x);
    case HE_GELU: {
        constexpr float inv_sqrt2 = 0.70710678118654752440f;
        return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
    }
    default: return apply_unary_ext_simple(op, x);
    }
}

HE_INLINE float apply_unary(uint64_t op, float x) {
    return is_ext_unary_op(op) ? apply_unary_ext(op, x) : apply_unary_basic(op, x);
}

HE_INLINE float apply_binary_basic(uint64_t op, float x, float y) {
    switch (op) {
    case HE_ADD: return x + y;
    case HE_SUB: return x - y;
    case HE_MUL: return x * y;
    case HE_DIV: return x / y;
    default: return NAN;
    }
}

HE_INLINE float apply_binary_ext_simple(uint64_t op, float x, float y) {
    switch (op) {
    case HE_MIN:
        if (x != x) return x;
        if (y != y) return y;
        return x < y ? x : y;
    case HE_MAX:
        if (x != x) return x;
        if (y != y) return y;
        return x > y ? x : y;
    case HE_EQ: return x == y ? 1.0f : 0.0f;
    case HE_NE: return x != y ? 1.0f : 0.0f;
    case HE_LT: return x < y ? 1.0f : 0.0f;
    case HE_LE: return x <= y ? 1.0f : 0.0f;
    case HE_GT: return x > y ? 1.0f : 0.0f;
    case HE_GE: return x >= y ? 1.0f : 0.0f;
    default: return NAN;
    }
}

HE_INLINE float apply_binary_ext(uint64_t op, float x, float y) {
    if (op == HE_POW) return powf(x, y);
    return apply_binary_ext_simple(op, x, y);
}

HE_INLINE float apply_binary(uint64_t op, float x, float y) {
    return is_ext_binary_op(op) ? apply_binary_ext(op, x, y) : apply_binary_basic(op, x, y);
}

HE_INLINE float pointwise_basic(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return window_value(s, i, a);
    if (is_basic_binary_op(s.op)) {
        uint64_t la = 0, lb = 0;
        offsets(s, i, la, lb);
        return apply_binary_basic(s.op, a[la], b[lb]);
    }
    const uint64_t la = s.count <= UINT32_MAX
                            ? offset32(s, static_cast<uint32_t>(i), s.left)
                            : offset(s, i, s.left);
    return apply_unary_basic(s.op, a[la]);
}

HE_INLINE float pointwise(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return window_value(s, i, a);
    if (is_binary_op(s.op)) {
        uint64_t la = 0, lb = 0;
        offsets(s, i, la, lb);
        return apply_binary(s.op, a[la], b[lb]);
    }
    const uint64_t la = s.count <= UINT32_MAX
                            ? offset32(s, static_cast<uint32_t>(i), s.left)
                            : offset(s, i, s.left);
    return apply_unary(s.op, a[la]);
}

// --- Native double-precision (F64) and exact integer (I64 / U64) arithmetic helpers ---

HE_INLINE double apply_unary_f64(uint64_t op, double x) {
    switch (op) {
    case HE_COPY:
    case HE_GATHER: return x;
    case HE_NEG: return -x;
    case HE_SQUARE: return x * x;
    case HE_SQRT: return sqrt(x);
    case HE_EXP: return exp(x);
    case HE_LOG: return log(x);
    case HE_TANH: return tanh(x);
    case HE_SIGMOID: {
        const double z = exp(-fabs(x));
        return x >= 0.0 ? 1.0 / (1.0 + z) : z / (1.0 + z);
    }
    case HE_SOFTPLUS: return fmax(x, 0.0) + log1p(exp(-fabs(x)));
    case HE_RELU: return x < 0.0 ? 0.0 : x;
    case HE_POSITIVE: return x > 0.0 ? 1.0 : 0.0;
    case HE_ABS: return fabs(x);
    case HE_SIGN:
        if (x > 0.0) return 1.0;
        if (x < 0.0) return -1.0;
        return x == 0.0 ? 0.0 : x;
    case HE_SIN: return sin(x);
    case HE_COS: return cos(x);
    case HE_ERF: return erf(x);
    case HE_RSQRT: return 1.0 / sqrt(x);
    case HE_FLOOR: return floor(x);
    case HE_CEIL: return ceil(x);
    case HE_ROUND: return round(x);
    case HE_SILU: {
        const double z = exp(-fabs(x));
        const double s = x >= 0.0 ? 1.0 / (1.0 + z) : z / (1.0 + z);
        return x * s;
    }
    case HE_GELU: {
        constexpr double inv_sqrt2 = 0.70710678118654752440;
        return 0.5 * x * (1.0 + erf(x * inv_sqrt2));
    }
    default: return static_cast<double>(NAN);
    }
}

HE_INLINE double apply_binary_f64(uint64_t op, double x, double y) {
    switch (op) {
    case HE_ADD: return x + y;
    case HE_SUB: return x - y;
    case HE_MUL: return x * y;
    case HE_DIV: return x / y;
    case HE_POW: return pow(x, y);
    case HE_MIN:
        if (x != x) return x;
        if (y != y) return y;
        return x < y ? x : y;
    case HE_MAX:
        if (x != x) return x;
        if (y != y) return y;
        return x > y ? x : y;
    case HE_EQ: return x == y ? 1.0 : 0.0;
    case HE_NE: return x != y ? 1.0 : 0.0;
    case HE_LT: return x < y ? 1.0 : 0.0;
    case HE_LE: return x <= y ? 1.0 : 0.0;
    case HE_GT: return x > y ? 1.0 : 0.0;
    case HE_GE: return x >= y ? 1.0 : 0.0;
    default: return static_cast<double>(NAN);
    }
}

HE_INLINE int64_t apply_unary_i64(uint64_t op, int64_t x) {
    switch (op) {
    case HE_COPY:
    case HE_GATHER:
    case HE_FLOOR:
    case HE_CEIL:
    case HE_ROUND: return x;
    case HE_NEG: return -x;
    case HE_SQUARE: return x * x;
    case HE_RELU: return x < 0 ? 0 : x;
    case HE_POSITIVE: return x > 0 ? 1 : 0;
    case HE_ABS: return x < 0 ? -x : x;
    case HE_SIGN: return x > 0 ? 1 : (x < 0 ? -1 : 0);
    default: return static_cast<int64_t>(apply_unary_f64(op, static_cast<double>(x)));
    }
}

HE_INLINE int64_t apply_binary_i64(uint64_t op, int64_t x, int64_t y) {
    switch (op) {
    case HE_ADD: return static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y));
    case HE_SUB: return static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(y));
    case HE_MUL: return static_cast<int64_t>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y));
    case HE_DIV: return y != 0 ? (x / y) : 0;
    case HE_MIN: return x < y ? x : y;
    case HE_MAX: return x > y ? x : y;
    case HE_EQ: return x == y ? 1 : 0;
    case HE_NE: return x != y ? 1 : 0;
    case HE_LT: return x < y ? 1 : 0;
    case HE_LE: return x <= y ? 1 : 0;
    case HE_GT: return x > y ? 1 : 0;
    case HE_GE: return x >= y ? 1 : 0;
    case HE_POW: {
        if (y < 0) return 0;
        uint64_t acc = 1, base = static_cast<uint64_t>(x), exp = static_cast<uint64_t>(y);
        while (exp > 0) {
            if (exp & 1ULL) acc *= base;
            base *= base;
            exp >>= 1;
        }
        return static_cast<int64_t>(acc);
    }
    default: return static_cast<int64_t>(apply_binary_f64(op, static_cast<double>(x), static_cast<double>(y)));
    }
}

HE_INLINE uint64_t apply_unary_u64(uint64_t op, uint64_t x) {
    switch (op) {
    case HE_COPY:
    case HE_GATHER:
    case HE_RELU:
    case HE_ABS:
    case HE_FLOOR:
    case HE_CEIL:
    case HE_ROUND: return x;
    case HE_NEG: return static_cast<uint64_t>(0ULL - x);
    case HE_SQUARE: return x * x;
    case HE_POSITIVE:
    case HE_SIGN: return x > 0 ? 1ULL : 0ULL;
    default: return static_cast<uint64_t>(apply_unary_f64(op, static_cast<double>(x)));
    }
}

HE_INLINE uint64_t apply_binary_u64(uint64_t op, uint64_t x, uint64_t y) {
    switch (op) {
    case HE_ADD: return x + y;
    case HE_SUB: return x - y;
    case HE_MUL: return x * y;
    case HE_DIV: return y != 0 ? (x / y) : 0ULL;
    case HE_MIN: return x < y ? x : y;
    case HE_MAX: return x > y ? x : y;
    case HE_EQ: return x == y ? 1ULL : 0ULL;
    case HE_NE: return x != y ? 1ULL : 0ULL;
    case HE_LT: return x < y ? 1ULL : 0ULL;
    case HE_LE: return x <= y ? 1ULL : 0ULL;
    case HE_GT: return x > y ? 1ULL : 0ULL;
    case HE_GE: return x >= y ? 1ULL : 0ULL;
    case HE_POW: {
        uint64_t acc = 1, base = x, exp = y;
        while (exp > 0) {
            if (exp & 1ULL) acc *= base;
            base *= base;
            exp >>= 1;
        }
        return acc;
    }
    default: return static_cast<uint64_t>(apply_binary_f64(op, static_cast<double>(x), static_cast<double>(y)));
    }
}

// --- Reduction row indexing ---

HE_INLINE uint64_t row_start(const HemeSpec &s, uint64_t row) {
    return (row / s.inner) * s.cols * s.inner + row % s.inner;
}

} // namespace heme
#undef HE_INLINE
