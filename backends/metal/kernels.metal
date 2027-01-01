// Metal Shading Language (MSL) compute kernels for Heme ABI v4.
// Compiled at runtime via MTLDevice::newLibraryWithSource with MTLMathModeSafe
// so IEEE NaN/Inf semantics and double-single (DS) compensated reductions match
// CPU and CUDA tightly. Optimized for Apple Silicon (M1-M4) with:
//   - Native hardware `half`, `float4`/`half4`/`ushort4` 128-bit vector loads/stores
//   - Zero/single-barrier simdgroup hardware reductions (`simd_sum`, `simd_shuffle_xor`, `simd_any`)
//   - Apple7+ `simdgroup_matrix` (`simdgroup_float8x8`/`simdgroup_half8x8`) tiled GEMM,
//     fused Bias+Activation epilogues, FlashAttention-2 fwd/bwd, Conv2d/Conv3d,
//     Grouped GEMM, and tiled in-register dequantization QMatmul
//   - Metal 3 Tier-2 `gpuAddress` multi-tensor Adam/AdamW/SGD & whole-graph MLP2 trainer
#include <metal_stdlib>
#if defined(HEME_HAS_SIMDGROUP_MATRIX) && HEME_HAS_SIMDGROUP_MATRIX
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

#ifndef HEME_HAS_SIMDGROUP_MATRIX
#define HEME_HAS_SIMDGROUP_MATRIX 0
#endif
#ifndef HEME_HAS_GPU_ADDR
#define HEME_HAS_GPU_ADDR 0
#endif

constant uint HEME_RANK_M = 16u;

// Opcodes mirroring HemeOp in cuda/api.h.
constant ulong OP_COPY          = 1ul;
constant ulong OP_GATHER        = 2ul;
constant ulong OP_UNFOLD        = 3ul;
constant ulong OP_SLICE         = 5ul;
constant ulong OP_CONCAT        = 6ul;
constant ulong OP_PAD           = 7ul;
constant ulong OP_SELECT        = 8ul;

constant ulong OP_NEG           = 10ul;
constant ulong OP_SQUARE        = 11ul;
constant ulong OP_SQRT          = 12ul;
constant ulong OP_EXP           = 13ul;
constant ulong OP_LOG           = 14ul;
constant ulong OP_TANH          = 15ul;
constant ulong OP_SIGMOID       = 16ul;
constant ulong OP_SOFTPLUS      = 17ul;
constant ulong OP_RELU          = 18ul;
constant ulong OP_POSITIVE      = 19ul;

constant ulong OP_ADD           = 20ul;
constant ulong OP_SUB           = 21ul;
constant ulong OP_MUL           = 22ul;
constant ulong OP_DIV           = 23ul;

constant ulong OP_SUM           = 30ul;
constant ulong OP_MEAN          = 31ul;

constant ulong OP_ABS           = 40ul;
constant ulong OP_SIGN          = 41ul;
constant ulong OP_SIN           = 42ul;
constant ulong OP_COS           = 43ul;
constant ulong OP_ERF           = 44ul;
constant ulong OP_RSQRT         = 45ul;
constant ulong OP_FLOOR         = 46ul;
constant ulong OP_CEIL          = 47ul;
constant ulong OP_ROUND         = 48ul;
constant ulong OP_SILU          = 49ul;
constant ulong OP_GELU          = 50ul;

constant ulong OP_POW           = 60ul;
constant ulong OP_MIN           = 61ul;
constant ulong OP_MAX           = 62ul;
constant ulong OP_EQ            = 63ul;
constant ulong OP_NE            = 64ul;
constant ulong OP_LT            = 65ul;
constant ulong OP_LE            = 66ul;
constant ulong OP_GT            = 67ul;
constant ulong OP_GE            = 68ul;

constant ulong OP_REDUCE_MAX    = 70ul;
constant ulong OP_REDUCE_MIN    = 71ul;
constant ulong OP_REDUCE_PROD   = 72ul;
constant ulong OP_ARGMAX        = 73ul;
constant ulong OP_ARGMIN        = 74ul;

constant ulong OP_GATHER_AXIS   = 80ul;
constant ulong OP_SCATTER_ADD   = 81ul;
constant ulong OP_INDEX_SELECT  = 82ul;

constant ulong PAD_CONSTANT     = 0ul;
constant ulong PAD_REFLECT      = 1ul;

// DType enum mirroring HemeDType in cuda/api.h.
constant uint DTYPE_F32         = 0u;
constant uint DTYPE_F16         = 1u;
constant uint DTYPE_BF16        = 2u;
constant uint DTYPE_F8_E4M3     = 3u;
constant uint DTYPE_F8_E5M2     = 4u;
constant uint DTYPE_I32         = 5u;
constant uint DTYPE_I64         = 6u;
constant uint DTYPE_I8          = 7u;
constant uint DTYPE_U8          = 8u;
constant uint DTYPE_BOOL        = 9u;
constant uint DTYPE_Q4_NF4      = 10u;
constant uint DTYPE_Q4_0        = 11u;
constant uint DTYPE_Q8_0        = 12u;
constant uint DTYPE_F64         = 13u;
constant uint DTYPE_I16         = 14u;
constant uint DTYPE_U16         = 15u;
constant uint DTYPE_U32         = 16u;
constant uint DTYPE_U64         = 17u;

// Quantization enum mirroring HemeQuantKind in cuda/api.h (block-quantized kinds).
constant uint QUANT_W4A16_NF4   = 1u;
constant uint QUANT_Q4_0        = 3u;
constant uint QUANT_Q8_0        = 4u;

// Epilogue enum for fused GEMM / Conv2d kernels.
#if HEME_HAS_SIMDGROUP_MATRIX
constant uint EPI_NONE          = 0u;
#endif
constant uint EPI_BIAS          = 1u;
constant uint EPI_RELU_BIAS     = 2u;
constant uint EPI_GELU_BIAS     = 3u;
constant uint EPI_SILU_BIAS     = 4u;
constant uint EPI_RELU          = 5u;
constant uint EPI_GELU          = 6u;
constant uint EPI_SILU          = 7u;

constant uint TG_SIZE = 256u;
#if HEME_HAS_GPU_ADDR
constant uint MAX_MULTI_OPT_BATCH = 16u;
#endif

// Pipeline specialization function constants (zero inner-loop branches).
constant bool FC_TRANS_A [[function_constant(0)]];
constant bool FC_TRANS_B [[function_constant(1)]];
constant uint FC_EPI     [[function_constant(2)]];
constant uint FC_A_DT    [[function_constant(3)]];
constant uint FC_B_DT    [[function_constant(4)]];
constant uint FC_OUT_DT  [[function_constant(5)]];
constant uint FC_ROUND   [[function_constant(6)]];

// Compile-time function constants for zero-switch specialized elementwise kernels.
constant uint FC_ELEM_OP1    [[function_constant(10)]];
constant uint FC_ELEM_OP2    [[function_constant(11)]];
constant uint FC_ELEM_DTYPE  [[function_constant(12)]];
constant uint FC_ELEM_MODE   [[function_constant(13)]];
constant uint FC_ELEM_DTYPE2 [[function_constant(14)]];

// --- Layout-verified parameter structs (checked with static_assert in backend.mm) ---

struct MetalSpec {
    ulong op;
    ulong a;
    ulong b;
    ulong c;
    ulong count;
    ulong rows;
    ulong cols;
    ulong inner;
    ulong rank;
    ulong flags;
    ulong dims[HEME_RANK_M];
    ulong left[HEME_RANK_M];
    ulong right[HEME_RANK_M];
    ulong dtype;
};

struct ReducePartParams {
    ulong rows;
    ulong cols;
    ulong parts;
    ulong is_mean;
};

struct CountParams {
    ulong count;
    ulong pad;
};

struct HostValidation {
    int failed;
    float loss;
};

struct CastParams {
    ulong count;
    uint src_dtype;
    uint dst_dtype;
};

struct GemmPrepParams {
    ulong count;
    uint src_dtype;
    uint round_mode;
};

struct FiniteTypedParams {
    ulong count;
    uint dtype;
    uint pad;
};

struct TypedIntParams {
    MetalSpec spec;
    uint a_dtype;
    uint b_dtype;
    uint c_dtype;
    uint out_dtype;
    uint flags;     // MATMUL: bit 0 trans_a, bit 1 trans_b; FOLD: 1 = F64 sums; other ops: 1 = unsigned arithmetic
    uint pad;
};

struct FlashVarlenParams {
    uint num_seqs;
    uint max_seqlen_q;
    uint Hq;
    uint Hkv;
    uint Dh;
    uint total_q;
    uint total_k;
    uint window_size;
    uint causal;
    float scale;
    uint q_dtype;
    uint kv_dtype;
    uint cu_dtype;
    uint out_dtype;
    float dropout_p;
    uint pad;
    ulong dropout_seed;
};

struct CrossEntropyRowsParams {
    ulong rows;
    ulong cols;
    uint write_log_probs;
    uint pad;
};

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint batches;
    ulong stride_a;
    ulong stride_b;
    ulong stride_c;
    uint flags;     // bit 0: has_bias, bits 1..7: split_k count (when split-K)
    uint split_k;
};

struct ElemOpParams {
    ulong count;
    uint op;
    uint dtype;
};

struct Bcast2DParams {
    ulong rows;
    ulong cols;
    uint op;
    uint op2;
    uint dtype;
    uint flags;     // bit 0: col_bcast, bit 1: write_mid
};

struct FlatPairParams {
    ulong count;
    uint mode;
    uint op1;
    uint op2;
    uint dtype;
};

constant uint MAX_ELEM_CHAIN_OPS = 64u;

struct ElemChainOp {
    uchar op;
    uchar kind;    // 0=unary, 1=bin(v,in), 2=bin(in,v), 3=bin(v,s), 4=bin(s,v), 5=bin(v,v)
    uchar arg_buf; // 0..7
    uchar pad;
};

struct ElemChainParams {
    ulong count;
    uint num_ops;
    uint num_inputs;
    uint vec_mask;
    uint pad;
    ElemChainOp ops[MAX_ELEM_CHAIN_OPS];
};

struct TransposeParams {
    uint batches;
    uint dst_rows;
    uint dst_cols;
    uint dtype;
};

struct Permute0213Params {
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint dtype;
    uint flags;     // bit 0: has_bias, bit 1: write_bias_out
};

struct ReduceStridedParams {
    ulong outer;
    ulong cols;
    ulong inner;
    uint is_mean;
    uint pad;
};

struct MseParams {
    ulong count;
    ulong parts;
};

struct SwiGluParams {
    ulong count;
    uint is_gelu;
    uint dtype;
};

struct QMatmulParams {
    ulong M;
    ulong N;
    ulong K;
    ulong group_size;
    uint quant_kind;
    uint a_dtype;
    uint out_dtype;
    uint per_channel;
};

struct Conv3dParams {
    uint N, D, H, W, C_in;
    uint out_D, out_H, out_W, C_out;
    uint kD, kH, kW;
    uint sd, sh, sw;
    uint pd, ph, pw;
    uint dd, dh, dw;
    uint groups;
    uint x_dtype, w_dtype, b_dtype, out_dtype;
    uint has_bias;
    uint pad;
};

struct Conv2dImplicitParams {
    ulong B, H, W, C_in;
    ulong out_h, out_w, C_out;
    ulong kh, kw;
    ulong stride_h, stride_w;
    ulong pad_h, pad_w;
    ulong dil_h, dil_w;
    uint has_bias;
    uint epi_act;   // 0=none, 1=relu, 2=gelu, 3=silu
};

struct GroupedGemmParams {
    ulong total_tokens;
    ulong N;
    ulong K;
    uint E;
    uint trans_b;
    uint x_dtype;
    uint w_dtype;
    uint off_dtype;
    uint out_dtype;
};

struct PagedAttnParams {
    uint num_seqs;
    uint Hq;
    uint Hkv;
    uint Dh;
    uint num_blocks;
    uint block_size;
    uint max_blocks_per_seq;
    uint sliding_window;
    float scale;
    uint q_dtype;
    uint kv_dtype;
    uint meta_dtype;
    uint out_dtype;
    uint pad;
};

struct FlashAttnParams {
    uint B;
    uint Hq;
    uint Hkv;
    uint Tq;
    uint Tk;
    uint Dh;
    uint mask_rows;
    uint flags;
    uint q_dtype;
    uint mask_dtype;
    uint out_dtype;
    uint pad;
};

struct NormParams {
    ulong rows;
    ulong cols;
    uint flags;     // bit 8: has_residual, bit 9: write_residual_sum, bits 16..19: dtype
    uint pad;
};

struct SoftmaxFusedParams {
    ulong rows;
    ulong cols;
    ulong mask_rows;
    uint flags;
    uint pad;
};

struct SoftmaxBwdParams {
    ulong rows;
    ulong cols;
    uint has_scale;
    uint pad;
};

struct AdamPowersParams {
    uint flags;
    uint pad;
};

struct OptStepParams {
    ulong count;
    uint flags;
    uint pad;
};

#if HEME_HAS_GPU_ADDR
struct AdamTensorDescMetal {
    ulong n;
    device const float *grad;
    device const float *m_in;
    device const float *v_in;
    device const float *w_in;
    device float *m_out;
    device float *v_out;
    device float *w_out;
    uint tg_start;
    ushort num_tgs;
    ushort flags;   // bit0: chk_m, bit1: chk_v, bit2: chk_w, bit3: vec4_ok
};

struct AdamMultiParamsMetal {
    uint count;
    uint has_powers;
    uint pow_flags;
    uint has_wd;
    device const float *p1;
    device const float *b1;
    device const float *one;
    device float *p1_out;
    device float *c1_out;
    device const float *p2;
    device const float *b2;
    device float *p2_out;
    device float *c2_out;
    device const float *a1;
    device const float *a2;
    device const float *c1_in;
    device const float *c2_in;
    device const float *eps;
    device const float *lr;
    device const float *wd;
    AdamTensorDescMetal t[MAX_MULTI_OPT_BATCH];
};

struct SgdTensorDescMetal {
    ulong n;
    device const float *grad;
    device const float *m_in;
    device const float *w_in;
    device float *m_out;
    device float *w_out;
    uint tg_start;
    ushort num_tgs;
    ushort flags;   // bit0: has_mom, bit1: chk_m, bit2: chk_w, bit3: has_wd, bit4: vec4_ok
};

struct SgdMultiParamsMetal {
    uint count;
    uint pad;
    device const float *beta;
    device const float *lr;
    device const float *wd;
    SgdTensorDescMetal t[MAX_MULTI_OPT_BATCH];
};

struct Mlp2TrainParamsMetal {
    uint B, In, Hid, Out;
    uint check_flags, has_wd;
    device const float *x;
    device const float *target;
    device const float *W1;
    device const float *b1;
    device const float *W2;
    device const float *b2;
    device const float *mW1;
    device const float *vW1;
    device const float *mb1;
    device const float *vb1;
    device const float *mW2;
    device const float *vW2;
    device const float *mb2;
    device const float *vb2;
    device float *W1_out;
    device float *b1_out;
    device float *W2_out;
    device float *b2_out;
    device float *mW1_out;
    device float *vW1_out;
    device float *mb1_out;
    device float *vb1_out;
    device float *mW2_out;
    device float *vW2_out;
    device float *mb2_out;
    device float *vb2_out;
    device const float *p1;
    device const float *b1c;
    device const float *one;
    device const float *p2;
    device const float *b2c;
    device float *p1_out;
    device float *c1_out;
    device float *p2_out;
    device float *c2_out;
    device const float *a1;
    device const float *a2;
    device const float *eps;
    device const float *lr;
    device const float *wd;
    device const float *seed;
    device const float *inv_n;
    device float *loss_out;
};
#endif

// --- Double-Single (48-bit mantissa) branchless compensated arithmetic ---

struct DS {
    float hi;
    float lo;
};

inline DS ds_add_f(DS a, float b) {
    float s = a.hi + b;
    float v = s - a.hi;
    float e = (a.hi - (s - v)) + (b - v);
    float t = a.lo + e;
    float hi = s + t;
    float lo = t - (hi - s);
    bool ok = isfinite(s) && isfinite(hi);
    return ok ? DS{hi, lo} : DS{isfinite(s) ? hi : s, 0.0f};
}

inline DS ds_add(DS a, DS b) {
    float s = a.hi + b.hi;
    float v = s - a.hi;
    float e = (a.hi - (s - v)) + (b.hi - v);
    float t = (a.lo + b.lo) + e;
    float hi = s + t;
    float lo = t - (hi - s);
    bool ok = isfinite(s) && isfinite(hi);
    return ok ? DS{hi, lo} : DS{isfinite(s) ? hi : s, 0.0f};
}

inline DS ds_mul_f(DS a, float b) {
    float p = a.hi * b;
    float e = fma(a.hi, b, -p) + a.lo * b;
    float hi = p + e;
    float lo = e - (hi - p);
    bool ok = isfinite(p) && isfinite(hi);
    return ok ? DS{hi, lo} : DS{isfinite(p) ? hi : p, 0.0f};
}

inline DS ds_mul(DS a, DS b) {
    float p = a.hi * b.hi;
    float e = fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
    float hi = p + e;
    float lo = e - (hi - p);
    bool ok = isfinite(p) && isfinite(hi);
    return ok ? DS{hi, lo} : DS{isfinite(p) ? hi : p, 0.0f};
}

inline float ds_to_float(DS a) {
    return a.hi + a.lo;
}

inline float ds_div_ulong(DS s, ulong denom) {
    if (!isfinite(s.hi)) return s.hi;
    float d = float(denom);
    float q1 = s.hi / d;
    float rem = fma(-q1, d, s.hi) + s.lo;
    return q1 + rem / d;
}

// --- Hardware FP16 & Portable BF16 / OCP FP8 / NF4 Bit Conversions ---

inline ushort f32_to_bf16_rne(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return ushort((bits >> 16) | 0x0040u);
    }
    uint rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return ushort((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

// Native single-cycle IEEE-754 binary16 hardware conversion on Apple GPU.
inline ushort f32_to_f16_rne(float x) {
    return as_type<ushort>(half(x));
}

inline float f16_to_f32(ushort h) {
    return float(as_type<half>(h));
}

// OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant; no Inf, 0x7F/0xFF = NaN, max = 448.0).
inline uchar f32_to_f8_e4m3_rne(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = uchar((bits >> 24) & 0x80u);
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) return uchar(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u) return uchar(sign | 0x7eu);
    if (abs_bits < 0x3c800000u) {
        if (abs_bits < 0x3a800000u) return sign;
        int exp = int(abs_bits >> 23) - 127;
        uint sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(14 - exp);
        uint half_ulp = 1u << (shift - 1u);
        uint rem_mask = (1u << shift) - 1u;
        uint rem = sig & rem_mask;
        uint q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return uchar(sign | uchar(q));
    }
    uint exp = (abs_bits >> 23) - 120u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x0007ffffu + ((mant >> 20) & 1u);
    uint e_out = exp + (rounded >> 23);
    uint m_out = (rounded >> 20) & 0x07u;
    if (e_out > 15u || (e_out == 15u && m_out >= 7u)) return uchar(sign | 0x7eu);
    return uchar(sign | uchar(e_out << 3) | uchar(m_out));
}

inline float f8_e4m3_to_f32(uchar v) {
    uint sign = uint(v & 0x80u) << 24;
    uint exp = (uint(v) >> 3) & 0x0fu;
    uint mant = uint(v) & 0x07u;
    if (exp == 0x0fu && mant == 0x07u) return as_type<float>(sign | 0x7fc00000u);
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        uint m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x07u;
        return as_type<float>(sign | (uint(e + 127) << 23) | (m << 20));
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

// OCP FP8 E5M2 (1 sign, 5 exp bias 15, 2 mant; Inf = 0x7C/0xFC, NaN = 0x7D..0x7F, max = 57344.0).
inline uchar f32_to_f8_e5m2_rne(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = uchar((bits >> 24) & 0x80u);
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return uchar(sign | 0x7fu);
    if (abs_bits >= 0x47800000u) return uchar(sign | 0x7cu);
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x37000000u) return sign;
        int exp = int(abs_bits >> 23) - 127;
        uint sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(7 - exp);
        uint half_ulp = 1u << (shift - 1u);
        uint rem_mask = (1u << shift) - 1u;
        uint rem = sig & rem_mask;
        uint q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return uchar(sign | uchar(q));
    }
    uint exp = (abs_bits >> 23) - 112u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x000fffffu + ((mant >> 21) & 1u);
    uint e_out = exp + (rounded >> 23);
    uint m_out = (rounded >> 21) & 0x03u;
    if (e_out >= 31u) return uchar(sign | 0x7cu);
    return uchar(sign | uchar(e_out << 2) | uchar(m_out));
}

inline float f8_e5m2_to_f32(uchar v) {
    uint sign = uint(v & 0x80u) << 24;
    uint exp = (uint(v) >> 2) & 0x1fu;
    uint mant = uint(v) & 0x03u;
    if (exp == 31u) {
        if (mant == 0u) return as_type<float>(sign | 0x7f800000u);
        return as_type<float>(sign | 0x7fc00000u | (mant << 21));
    }
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        uint m = mant;
        int e = -14;
        while ((m & 0x04u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03u;
        return as_type<float>(sign | (uint(e + 127) << 23) | (m << 21));
    }
    return as_type<float>(sign | ((exp + 112u) << 23) | (mant << 21));
}

constant float kNf4Lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f
};

inline float nf4_dequant_nibble(uchar q) {
    return kNf4Lut[q & 0x0fu];
}

inline ushort load_u16_le(device const uchar *p) {
    return ushort(p[0]) | ushort(ushort(p[1]) << 8u);
}

// IEEE-754 binary64 <-> binary32 bit-exact helpers (MSL has no native `double`).
inline bool f64_bits_is_finite(ulong bits) {
    return ((bits >> 52) & 0x7fful) != 0x7fful;
}

inline float f64_bits_to_f32(ulong bits) {
    uint sign = uint((bits >> 32) & 0x80000000ul);
    uint exp64 = uint((bits >> 52) & 0x7fful);
    ulong frac64 = bits & 0x000ffffffffffffful;
    if (exp64 == 0x7ffu) {
        if (frac64 == 0ul) return as_type<float>(sign | 0x7f800000u);
        return as_type<float>(sign | 0x7fc00000u | uint(frac64 >> 29));
    }
    if (exp64 == 0u) return as_type<float>(sign);
    int exp32 = int(exp64) - 1023 + 127;
    if (exp32 >= 255) return as_type<float>(sign | 0x7f800000u);
    uint shift = exp32 > 0 ? 29u : uint(30 - exp32); // subnormal results keep fewer bits
    if (shift > 53u) return as_type<float>(sign);
    ulong sig = (1ul << 52) | frac64;
    uint mant = uint(sig >> shift);
    ulong rem = sig & ((1ul << shift) - 1ul);
    ulong half_ulp = 1ul << (shift - 1u);
    if (rem > half_ulp || (rem == half_ulp && (mant & 1u) != 0u)) ++mant;
    // Added, not or-ed: the leading bit of `mant` and a carry both belong to the exponent.
    return as_type<float>(sign | ((uint(max(exp32, 1) - 1) << 23) + mant));
}

inline ulong f32_to_f64_bits(float v) {
    uint bits = as_type<uint>(v);
    ulong sign = ulong(bits & 0x80000000u) << 32;
    uint exp32 = (bits >> 23) & 0xffu;
    uint frac32 = bits & 0x007fffffu;
    if (exp32 == 0xffu) {
        if (frac32 == 0u) return sign | 0x7ff0000000000000ul;
        return sign | 0x7ff8000000000000ul | (ulong(frac32) << 29);
    }
    if (exp32 == 0u) {
        if (frac32 == 0u) return sign;
        uint m = frac32;
        int e = -126;
        while ((m & 0x00800000u) == 0u) { m <<= 1; --e; }
        m &= 0x007fffffu;
        return sign | (ulong(uint(e + 1023)) << 52) | (ulong(m) << 29);
    }
    return sign | (ulong(exp32 + 896u) << 52) | (ulong(frac32) << 29);
}

inline ulong u64_to_f64_bits(ulong v) {
    if (v == 0ul) return 0ul;
    ulong lz = clz(v);
    ulong m = v << lz;
    ulong bits = ((1085ul - lz) << 52) + (m >> 11); // the leading bit of `m` adds one to the exponent
    ulong rem = m & 0x7fful;
    if (rem > 0x400ul || (rem == 0x400ul && (bits & 1ul) != 0ul)) ++bits;
    return bits;
}

inline ulong i64_to_f64_bits(long v) {
    return v < 0l ? (1ul << 63) | u64_to_f64_bits(0ul - ulong(v)) : u64_to_f64_bits(ulong(v));
}

// Truncates. The result also holds U64 values.
inline long f64_bits_to_i64(ulong bits) {
    int e = int((bits >> 52) & 0x7fful) - 1075;
    ulong sig = (1ul << 52) | (bits & 0x000ffffffffffffful);
    ulong mag = 0ul;
    if (e >= 0 && e < 12) mag = sig << uint(e);
    else if (e < 0 && e > -53) mag = sig >> uint(-e);
    return long((bits >> 63) != 0ul ? 0ul - mag : mag);
}

inline bool is_int_dtype_m(uint dt) {
    return dt == DTYPE_I8 || dt == DTYPE_U8 || dt == DTYPE_I16 || dt == DTYPE_U16 ||
           dt == DTYPE_I32 || dt == DTYPE_U32 || dt == DTYPE_I64 || dt == DTYPE_U64 ||
           dt == DTYPE_BOOL;
}

inline bool is_unsigned_dtype_m(uint dt) {
    return dt == DTYPE_U8 || dt == DTYPE_U16 || dt == DTYPE_U32 || dt == DTYPE_U64 ||
           dt == DTYPE_BOOL;
}

inline float load_scalar_as_f32(device const uchar *buf, uint dtype, ulong idx) {
    switch (dtype) {
        case DTYPE_F32:     return ((device const float *)buf)[idx];
        case DTYPE_F16:     return float(((device const half *)buf)[idx]);
        case DTYPE_BF16:    return bf16_to_f32(((device const ushort *)buf)[idx]);
        case DTYPE_F8_E4M3: return f8_e4m3_to_f32(buf[idx]);
        case DTYPE_F8_E5M2: return f8_e5m2_to_f32(buf[idx]);
        case DTYPE_F64:     return f64_bits_to_f32(((device const ulong *)buf)[idx]);
        case DTYPE_I16:     return float(((device const short *)buf)[idx]);
        case DTYPE_U16:     return float(((device const ushort *)buf)[idx]);
        case DTYPE_I32:     return float(((device const int *)buf)[idx]);
        case DTYPE_U32:     return float(((device const uint *)buf)[idx]);
        case DTYPE_I64:     return float(((device const long *)buf)[idx]);
        case DTYPE_U64:     return float(((device const ulong *)buf)[idx]);
        case DTYPE_I8:      return float(((device const char *)buf)[idx]);
        case DTYPE_U8:      return float(buf[idx]);
        case DTYPE_BOOL:    return buf[idx] != 0 ? 1.0f : 0.0f;
        default:            return 0.0f;
    }
}

inline void store_f32_as_scalar(device uchar *buf, uint dtype, ulong idx, float v) {
    switch (dtype) {
        case DTYPE_F32:     ((device float *)buf)[idx] = v; break;
        case DTYPE_F16:     ((device half *)buf)[idx] = half(v); break;
        case DTYPE_BF16:    ((device ushort *)buf)[idx] = f32_to_bf16_rne(v); break;
        case DTYPE_F8_E4M3: buf[idx] = f32_to_f8_e4m3_rne(v); break;
        case DTYPE_F8_E5M2: buf[idx] = f32_to_f8_e5m2_rne(v); break;
        case DTYPE_F64:     ((device ulong *)buf)[idx] = f32_to_f64_bits(v); break;
        case DTYPE_I16:     ((device short *)buf)[idx] = short(v); break;
        case DTYPE_U16:     ((device ushort *)buf)[idx] = ushort(v); break;
        case DTYPE_I32:     ((device int *)buf)[idx] = int(v); break;
        case DTYPE_U32:     ((device uint *)buf)[idx] = uint(v); break;
        case DTYPE_I64:     ((device long *)buf)[idx] = v >= 0x1p63f ? long(~0ul >> 1) : long(v); break;
        case DTYPE_U64:     ((device ulong *)buf)[idx] = ulong(v); break;
        case DTYPE_I8:      ((device char *)buf)[idx] = char(v); break;
        case DTYPE_U8:      buf[idx] = uchar(v); break;
        case DTYPE_BOOL:    buf[idx] = (v != 0.0f) ? uchar(1u) : uchar(0u); break;
        default:            break;
    }
}

inline long load_scalar_as_i64(device const uchar *buf, uint dtype, ulong idx) {
    switch (dtype) {
        case DTYPE_I8:   return long(((device const char *)buf)[idx]);
        case DTYPE_U8:   return long(buf[idx]);
        case DTYPE_I16:  return long(((device const short *)buf)[idx]);
        case DTYPE_U16:  return long(((device const ushort *)buf)[idx]);
        case DTYPE_I32:  return long(((device const int *)buf)[idx]);
        case DTYPE_U32:  return long(((device const uint *)buf)[idx]);
        case DTYPE_I64:  return ((device const long *)buf)[idx];
        case DTYPE_U64:  return long(((device const ulong *)buf)[idx]);
        case DTYPE_BOOL: return buf[idx] != 0 ? 1l : 0l;
        default:         return long(load_scalar_as_f32(buf, dtype, idx));
    }
}

inline ulong load_scalar_as_u64(device const uchar *buf, uint dtype, ulong idx) {
    switch (dtype) {
        case DTYPE_U8:   return ulong(buf[idx]);
        case DTYPE_U16:  return ulong(((device const ushort *)buf)[idx]);
        case DTYPE_U32:  return ulong(((device const uint *)buf)[idx]);
        case DTYPE_U64:  return ((device const ulong *)buf)[idx];
        case DTYPE_BOOL: return buf[idx] != 0 ? 1ul : 0ul;
        default:         return ulong(load_scalar_as_i64(buf, dtype, idx));
    }
}

inline void store_i64_as_scalar(device uchar *buf, uint dtype, ulong idx, long v) {
    switch (dtype) {
        case DTYPE_I8:   ((device char *)buf)[idx] = char(v); break;
        case DTYPE_U8:   buf[idx] = uchar(v); break;
        case DTYPE_I16:  ((device short *)buf)[idx] = short(v); break;
        case DTYPE_U16:  ((device ushort *)buf)[idx] = ushort(v); break;
        case DTYPE_I32:  ((device int *)buf)[idx] = int(v); break;
        case DTYPE_U32:  ((device uint *)buf)[idx] = uint(v); break;
        case DTYPE_I64:  ((device long *)buf)[idx] = v; break;
        case DTYPE_U64:  ((device ulong *)buf)[idx] = ulong(v); break;
        case DTYPE_BOOL: buf[idx] = (v != 0l) ? uchar(1u) : uchar(0u); break;
        case DTYPE_F64:  ((device ulong *)buf)[idx] = i64_to_f64_bits(v); break;
        default:         store_f32_as_scalar(buf, dtype, idx, float(v)); break;
    }
}

inline ulong load_scalar_as_f64_bits(device const uchar *buf, uint dtype, ulong idx) {
    if (dtype == DTYPE_F64) return ((device const ulong *)buf)[idx];
    if (is_unsigned_dtype_m(dtype)) return u64_to_f64_bits(load_scalar_as_u64(buf, dtype, idx));
    if (is_int_dtype_m(dtype)) return i64_to_f64_bits(load_scalar_as_i64(buf, dtype, idx));
    return f32_to_f64_bits(load_scalar_as_f32(buf, dtype, idx));
}

inline void store_f64_bits_as_scalar(device uchar *buf, uint dtype, ulong idx, ulong bits) {
    if (dtype == DTYPE_F64) ((device ulong *)buf)[idx] = bits;
    else if (dtype == DTYPE_BOOL) buf[idx] = (bits << 1) != 0ul ? uchar(1u) : uchar(0u);
    // 2^63 and 2^64, which the largest integers round up to in F64, go back to the largest integer.
    else if (dtype == DTYPE_I64 && bits == 0x43e0000000000000ul) ((device ulong *)buf)[idx] = ~0ul >> 1;
    else if (dtype == DTYPE_U64 && bits == 0x43f0000000000000ul) ((device ulong *)buf)[idx] = ~0ul;
    else if (is_int_dtype_m(dtype)) store_i64_as_scalar(buf, dtype, idx, f64_bits_to_i64(bits));
    else store_f32_as_scalar(buf, dtype, idx, f64_bits_to_f32(bits));
}

inline float4 load_f4_typed(device const uchar *buf, uint dtype, ulong quad_idx) {
    if (dtype == DTYPE_F32) {
        return ((device const float4 *)buf)[quad_idx];
    } else if (dtype == DTYPE_F16) {
        return float4(((device const half4 *)buf)[quad_idx]);
    } else if (dtype == DTYPE_BF16) {
        ushort4 h = ((device const ushort4 *)buf)[quad_idx];
        return float4(bf16_to_f32(h.x), bf16_to_f32(h.y), bf16_to_f32(h.z), bf16_to_f32(h.w));
    }
    ulong base = quad_idx << 2;
    return float4(load_scalar_as_f32(buf, dtype, base),
                  load_scalar_as_f32(buf, dtype, base + 1ul),
                  load_scalar_as_f32(buf, dtype, base + 2ul),
                  load_scalar_as_f32(buf, dtype, base + 3ul));
}

inline void store_f4_typed(device uchar *buf, uint dtype, ulong quad_idx, float4 v) {
    if (dtype == DTYPE_F32) {
        ((device float4 *)buf)[quad_idx] = v;
    } else if (dtype == DTYPE_F16) {
        ((device half4 *)buf)[quad_idx] = half4(v);
    } else if (dtype == DTYPE_BF16) {
        ((device ushort4 *)buf)[quad_idx] = ushort4(
            f32_to_bf16_rne(v.x), f32_to_bf16_rne(v.y),
            f32_to_bf16_rne(v.z), f32_to_bf16_rne(v.w));
    } else {
        ulong base = quad_idx << 2;
        store_f32_as_scalar(buf, dtype, base, v.x);
        store_f32_as_scalar(buf, dtype, base + 1ul, v.y);
        store_f32_as_scalar(buf, dtype, base + 2ul, v.z);
        store_f32_as_scalar(buf, dtype, base + 3ul, v.w);
    }
}

inline float apply_gemm_round(float v, uint round_mode) {
    if (round_mode == 1u) return float(half(v));
    if (round_mode == 2u) return bf16_to_f32(f32_to_bf16_rne(v));
    if (round_mode == 3u) return f8_e4m3_to_f32(f32_to_f8_e4m3_rne(v));
    if (round_mode == 4u) return f8_e5m2_to_f32(f32_to_f8_e5m2_rne(v));
    return v;
}

inline float4 apply_gemm_round4(float4 v, uint round_mode) {
    if (round_mode == 0u) return v;
    if (round_mode == 1u) return float4(half4(v));
    return float4(apply_gemm_round(v.x, round_mode), apply_gemm_round(v.y, round_mode),
                  apply_gemm_round(v.z, round_mode), apply_gemm_round(v.w, round_mode));
}

inline long load_index_i64(device const uchar *buf, uint dtype, ulong idx) {
    if (dtype == DTYPE_I32) return long(((device const int *)buf)[idx]);
    if (dtype == DTYPE_I64) return ((device const long *)buf)[idx];
    return long(((device const float *)buf)[idx]);
}

// --- Accurate IEEE-safe scalar math ---

inline float erff_approx(float x) {
    if (isnan(x)) return x;
    float a = fabs(x);
    if (a == 0.0f) return x;
    if (a <= 1.0f) {
        float t = a * a;
        float p = -9.667044651e-06f;
        p = fma(p, t,  1.126595889e-04f);
        p = fma(p, t, -8.484080317e-04f);
        p = fma(p, t,  5.221031606e-03f);
        p = fma(p, t, -2.686543018e-02f);
        p = fma(p, t,  1.128378212e-01f);
        p = fma(p, t, -3.761263788e-01f);
        p = fma(p, t,  1.283791661e-01f);
        return fma(x, p, x);
    }
    if (a >= 4.0f) {
        return copysign(1.0f, x);
    }
    float u = 1.0f / fma(0.5f, a, 1.0f);
    float q =  1.276843622e-02f;
    q = fma(q, u,  6.918569654e-02f);
    q = fma(q, u, -3.857789636e-01f);
    q = fma(q, u,  4.809263647e-01f);
    q = fma(q, u, -5.446764454e-02f);
    q = fma(q, u,  3.292060792e-01f);
    q = fma(q, u,  2.640456557e-01f);
    q = fma(q, u,  2.843341827e-01f);
    q = fma(q, u, -1.208947579e-04f);
    float a2_hi = a * a;
    float a2_lo = fma(a, a, -a2_hi);
    float e = exp(-a2_hi) * (1.0f - a2_lo);
    float r = fma(-e, q, 1.0f);
    return copysign(r, x);
}

inline float heme_sigmoid(float x) {
    float z = exp(-fabs(x));
    return x >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
}

inline float4 heme_sigmoid4(float4 x) {
    float4 z = exp(-fabs(x));
    float4 inv = 1.0f / (1.0f + z);
    return select(z * inv, inv, x >= float4(0.0f));
}

inline float heme_log1p(float x) {
    if (x == 0.0f) return 0.0f;
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

inline float heme_powf(float x, float y) {
    if (y == 0.0f || x == 1.0f) return 1.0f;
    if (isnan(x) || isnan(y)) return NAN;
    if (x == -1.0f && isinf(y)) return 1.0f;
    if (x == 0.0f) {
        bool neg_zero = signbit(x);
        bool odd_int = (y == floor(y)) && (fabs(y) < 16777216.0f) && ((int(y) & 1) != 0);
        if (y < 0.0f) return (neg_zero && odd_int) ? -INFINITY : INFINITY;
        return (neg_zero && odd_int) ? -0.0f : 0.0f;
    }
    if (isinf(y)) {
        float ax = fabs(x);
        if (ax > 1.0f) return y > 0.0f ? INFINITY : 0.0f;
        return y > 0.0f ? 0.0f : INFINITY;
    }
    if (isinf(x)) {
        if (x > 0.0f) return y > 0.0f ? INFINITY : 0.0f;
        bool odd_int = (y == floor(y)) && (fabs(y) < 16777216.0f) && ((int(y) & 1) != 0);
        float mag = y > 0.0f ? INFINITY : 0.0f;
        return odd_int ? -mag : mag;
    }
    if (x > 0.0f) {
        return pow(x, y);
    }
    if (y != floor(y)) return NAN;
    float mag = pow(-x, y);
    bool odd_int = (fabs(y) < 16777216.0f) && ((int(y) & 1) != 0);
    return odd_int ? -mag : mag;
}

inline float heme_min_nan(float x, float y) {
    if (isnan(x)) return x;
    if (isnan(y)) return y;
    return x < y ? x : y;
}

inline float heme_max_nan(float x, float y) {
    if (isnan(x)) return x;
    if (isnan(y)) return y;
    return x > y ? x : y;
}

inline float apply_unary(ulong op, float x) {
    switch (op) {
        case OP_COPY:
        case OP_GATHER:   return x;
        case OP_NEG:      return -x;
        case OP_SQUARE:   return x * x;
        case OP_SQRT:     return sqrt(x);
        case OP_EXP:      return exp(x);
        case OP_LOG:      return log(x);
        case OP_TANH:     return tanh(x);
        case OP_SIGMOID:  return heme_sigmoid(x);
        case OP_SOFTPLUS: return fmax(x, 0.0f) + heme_log1p(exp(-fabs(x)));
        case OP_RELU:     return x < 0.0f ? 0.0f : x;
        case OP_POSITIVE: return x > 0.0f ? 1.0f : 0.0f;
        case OP_ABS:      return fabs(x);
        case OP_SIGN:     return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : (x == 0.0f ? 0.0f : x));
        case OP_SIN:      return sin(x);
        case OP_COS:      return cos(x);
        case OP_ERF:      return erff_approx(x);
        case OP_RSQRT:    return 1.0f / sqrt(x);
        case OP_FLOOR:    return floor(x);
        case OP_CEIL:     return ceil(x);
        case OP_ROUND:    return round(x);
        case OP_SILU:     return x * heme_sigmoid(x);
        case OP_GELU:     return 0.5f * x * (1.0f + erff_approx(x * 0.70710678118654752440f));
        default:          return NAN;
    }
}

inline float apply_binary(ulong op, float x, float y) {
    switch (op) {
        case OP_ADD: return x + y;
        case OP_SUB: return x - y;
        case OP_MUL: return x * y;
        case OP_DIV: return x / y;
        case OP_POW: return heme_powf(x, y);
        case OP_MIN: return heme_min_nan(x, y);
        case OP_MAX: return heme_max_nan(x, y);
        case OP_EQ:  return x == y ? 1.0f : 0.0f;
        case OP_NE:  return x != y ? 1.0f : 0.0f;
        case OP_LT:  return x < y  ? 1.0f : 0.0f;
        case OP_LE:  return x <= y ? 1.0f : 0.0f;
        case OP_GT:  return x > y  ? 1.0f : 0.0f;
        case OP_GE:  return x >= y ? 1.0f : 0.0f;
        default:     return NAN;
    }
}

inline float4 apply_unary4(uint op, float4 x) {
    switch (ulong(op)) {
        case OP_COPY:
        case OP_GATHER:   return x;
        case OP_NEG:      return -x;
        case OP_SQUARE:   return x * x;
        case OP_SQRT:     return sqrt(x);
        case OP_EXP:      return exp(x);
        case OP_LOG:      return log(x);
        case OP_TANH:     return tanh(x);
        case OP_SIGMOID:  return heme_sigmoid4(x);
        case OP_SOFTPLUS: {
            float4 ax = exp(-fabs(x));
            return fmax(x, float4(0.0f)) + float4(
                heme_log1p(ax.x), heme_log1p(ax.y), heme_log1p(ax.z), heme_log1p(ax.w));
        }
        case OP_RELU:     return select(x, float4(0.0f), x < float4(0.0f));
        case OP_POSITIVE: return select(float4(0.0f), float4(1.0f), x > float4(0.0f));
        case OP_ABS:      return fabs(x);
        case OP_SIGN:     return float4(
            x.x > 0.0f ? 1.0f : (x.x < 0.0f ? -1.0f : (x.x == 0.0f ? 0.0f : x.x)),
            x.y > 0.0f ? 1.0f : (x.y < 0.0f ? -1.0f : (x.y == 0.0f ? 0.0f : x.y)),
            x.z > 0.0f ? 1.0f : (x.z < 0.0f ? -1.0f : (x.z == 0.0f ? 0.0f : x.z)),
            x.w > 0.0f ? 1.0f : (x.w < 0.0f ? -1.0f : (x.w == 0.0f ? 0.0f : x.w)));
        case OP_SIN:      return sin(x);
        case OP_COS:      return cos(x);
        case OP_ERF:      return float4(
            erff_approx(x.x), erff_approx(x.y), erff_approx(x.z), erff_approx(x.w));
        case OP_RSQRT:    return 1.0f / sqrt(x);
        case OP_FLOOR:    return floor(x);
        case OP_CEIL:     return ceil(x);
        case OP_ROUND:    return round(x);
        case OP_SILU:     return x * heme_sigmoid4(x);
        case OP_GELU: {
            float4 s = x * 0.70710678118654752440f;
            float4 e = float4(erff_approx(s.x), erff_approx(s.y), erff_approx(s.z), erff_approx(s.w));
            return 0.5f * x * (1.0f + e);
        }
        default:          return float4(NAN);
    }
}

inline float4 apply_binary4(uint op, float4 x, float4 y) {
    switch (ulong(op)) {
        case OP_ADD: return x + y;
        case OP_SUB: return x - y;
        case OP_MUL: return x * y;
        case OP_DIV: return x / y;
        case OP_POW: return float4(heme_powf(x.x, y.x), heme_powf(x.y, y.y),
                                   heme_powf(x.z, y.z), heme_powf(x.w, y.w));
        case OP_MIN: return float4(heme_min_nan(x.x, y.x), heme_min_nan(x.y, y.y),
                                   heme_min_nan(x.z, y.z), heme_min_nan(x.w, y.w));
        case OP_MAX: return float4(heme_max_nan(x.x, y.x), heme_max_nan(x.y, y.y),
                                   heme_max_nan(x.z, y.z), heme_max_nan(x.w, y.w));
        case OP_EQ:  return select(float4(0.0f), float4(1.0f), x == y);
        case OP_NE:  return select(float4(0.0f), float4(1.0f), x != y);
        case OP_LT:  return select(float4(0.0f), float4(1.0f), x < y);
        case OP_LE:  return select(float4(0.0f), float4(1.0f), x <= y);
        case OP_GT:  return select(float4(0.0f), float4(1.0f), x > y);
        case OP_GE:  return select(float4(0.0f), float4(1.0f), x >= y);
        default:     return float4(NAN);
    }
}

inline float apply_epi_act(uint epi, float v) {
    if (epi == EPI_RELU_BIAS || epi == EPI_RELU) return v < 0.0f ? 0.0f : v;
    if (epi == EPI_GELU_BIAS || epi == EPI_GELU) return 0.5f * v * (1.0f + erff_approx(v * 0.70710678118654752440f));
    if (epi == EPI_SILU_BIAS || epi == EPI_SILU) return v * heme_sigmoid(v);
    return v;
}

// --- Zero-barrier & Single-barrier Hardware Simdgroup Reductions ---

inline DS simd_sum_ds(DS val) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        DS o = { simd_shuffle_xor(val.hi, off), simd_shuffle_xor(val.lo, off) };
        val = ds_add(val, o);
    }
    return val;
}

inline DS simd_mul_ds(DS val) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        DS o = { simd_shuffle_xor(val.hi, off), simd_shuffle_xor(val.lo, off) };
        val = ds_mul(val, o);
    }
    return val;
}

// NaN-propagating 32-lane simdgroup max (0 barriers).
inline float simd_max_nan(float val) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        val = heme_max_nan(val, simd_shuffle_xor(val, off));
    }
    return val;
}

// NaN-propagating 32-lane simdgroup max with active mask (0 barriers).
inline float simd_max_nan_valid(float val, bool has_val, thread bool &out_valid) {
    uint v_u = has_val ? 1u : 0u;
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(val, off);
        uint ovalid = simd_shuffle_xor(v_u, off);
        if (ovalid != 0u) {
            if (v_u == 0u) {
                val = ov;
                v_u = 1u;
            } else {
                val = heme_max_nan(val, ov);
            }
        }
    }
    out_valid = (v_u != 0u);
    return val;
}

inline float simd_min_nan_valid(float val, bool has_val, thread bool &out_valid) {
    uint v_u = has_val ? 1u : 0u;
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(val, off);
        uint ovalid = simd_shuffle_xor(v_u, off);
        if (ovalid != 0u) {
            if (v_u == 0u) {
                val = ov;
                v_u = 1u;
            } else {
                val = heme_min_nan(val, ov);
            }
        }
    }
    out_valid = (v_u != 0u);
    return val;
}

inline long simd_sum_i64(long val) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        uint2 parts = as_type<uint2>(val);
        uint2 other = uint2(simd_shuffle_xor(parts.x, off), simd_shuffle_xor(parts.y, off));
        val += as_type<long>(other);
    }
    return val;
}

// 1-barrier 256-thread (8 simdgroups) DS sum; caller passes 8-element `s_warps`.
inline DS tg256_sum_ds(DS val, uint simd_lane, uint simd_id, threadgroup DS *s_warps) {
    val = simd_sum_ds(val);
    if (simd_lane == 0u) s_warps[simd_id] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    DS w = (simd_lane < 8u) ? s_warps[simd_lane] : DS{0.0f, 0.0f};
    for (ushort off = 4u; off > 0u; off >>= 1u) {
        DS o = { simd_shuffle_xor(w.hi, off), simd_shuffle_xor(w.lo, off) };
        w = ds_add(w, o);
    }
    return DS{ simd_broadcast(w.hi, 0u), simd_broadcast(w.lo, 0u) };
}

// 1-barrier 256-thread (8 simdgroups) FP32 sum using hardware `simd_sum`.
inline float tg256_sum_f32(float val, uint simd_lane, uint simd_id, threadgroup float *s_warps) {
    val = simd_sum(val);
    if (simd_lane == 0u) s_warps[simd_id] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = (simd_lane < 8u) ? s_warps[simd_lane] : 0.0f;
    float total = simd_sum(w);
    return total;
}

// 1-barrier 256-thread (8 simdgroups) NaN-propagating max.
inline float tg256_max_nan(float val, bool has_val, uint simd_lane, uint simd_id,
                           threadgroup float *s_m, threadgroup uchar *s_v) {
    bool sv = false;
    val = simd_max_nan_valid(val, has_val, sv);
    if (simd_lane == 0u) {
        s_m[simd_id] = val;
        s_v[simd_id] = sv ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = (simd_lane < 8u) ? s_m[simd_lane] : -INFINITY;
    uint wv = (simd_lane < 8u) ? uint(s_v[simd_lane]) : 0u;
    for (ushort off = 4u; off > 0u; off >>= 1u) {
        float ow = simd_shuffle_xor(w, off);
        uint owv = simd_shuffle_xor(wv, off);
        if (owv != 0u) {
            if (wv == 0u) {
                w = ow;
                wv = 1u;
            } else {
                w = heme_max_nan(w, ow);
            }
        }
    }
    return simd_broadcast(w, 0u);
}

// 1-barrier 128-thread (4 simdgroups) OR-reduction using hardware `simd_any`.
inline bool tg_any_sgs(bool cond, uint simd_lane, uint simd_id, uint num_sgs, threadgroup uint *s_any) {
    bool a = simd_any(cond);
    if (simd_lane == 0u) s_any[simd_id] = a ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint any_v = 0u;
    for (uint s = 0u; s < num_sgs; ++s) any_v |= s_any[s];
    return any_v != 0u;
}

// --- Indexing, Strided Arithmetic, Ordering & Atomic Helpers ---

inline bool decode_index(float v, ulong limit, thread ulong &out_idx) {
    if (!(v >= 0.0f) || v > 16777216.0f) return false;
    ulong idx = ulong(v);
    if (float(idx) != v || idx >= limit) return false;
    out_idx = idx;
    return true;
}

// Any index dtype, without the 2^24 limit of F32 indices.
inline bool load_index(device const uchar *buf, uint dtype, ulong i, ulong limit, thread ulong &out_idx) {
    if (is_int_dtype_m(dtype)) {
        out_idx = load_scalar_as_u64(buf, dtype, i); // negative values end up above any limit
        return out_idx < limit;
    }
    ulong bits = load_scalar_as_f64_bits(buf, dtype, i);
    out_idx = ulong(f64_bits_to_i64(bits));
    return ((bits << 1) == 0ul || u64_to_f64_bits(out_idx) == bits) && out_idx < limit;
}

inline ulong strided_offset(constant MetalSpec &s, ulong i, constant ulong *stride) {
    if (s.rank == 0ul) return i;
    if (s.count <= 0xfffffffful) {
        uint iu = uint(i);
        ulong pos = 0ul;
        for (uint d = uint(s.rank); d > 1u; --d) {
            uint width = uint(s.dims[d - 1u]);
            uint q = iu / width;
            uint r = iu - q * width;
            pos += ulong(r) * stride[d - 1u];
            iu = q;
        }
        return pos + ulong(iu) * stride[0];
    }
    ulong pos = 0ul;
    for (ulong d = s.rank; d > 1ul; --d) {
        ulong width = s.dims[d - 1ul];
        ulong q = i / width;
        ulong r = i - q * width;
        pos += r * stride[d - 1ul];
        i = q;
    }
    return pos + i * stride[0];
}

inline void strided_offsets(constant MetalSpec &s, ulong i, thread ulong &la, thread ulong &lb) {
    if (s.rank == 0ul) {
        la = i;
        lb = i;
        return;
    }
    if (s.count <= 0xfffffffful) {
        uint iu = uint(i);
        ulong pa = 0ul;
        ulong pb = 0ul;
        for (uint d = uint(s.rank); d > 1u; --d) {
            uint width = uint(s.dims[d - 1u]);
            uint q = iu / width;
            uint r = iu - q * width;
            pa += ulong(r) * s.left[d - 1u];
            pb += ulong(r) * s.right[d - 1u];
            iu = q;
        }
        la = pa + ulong(iu) * s.left[0];
        lb = pb + ulong(iu) * s.right[0];
        return;
    }
    ulong pa = 0ul;
    ulong pb = 0ul;
    for (ulong d = s.rank; d > 1ul; --d) {
        ulong width = s.dims[d - 1ul];
        ulong q = i / width;
        ulong r = i - q * width;
        pa += r * s.left[d - 1ul];
        pb += r * s.right[d - 1ul];
        i = q;
    }
    la = pa + i * s.left[0];
    lb = pb + i * s.right[0];
}

inline ulong row_start(ulong row, ulong cols, ulong inner) {
    return (row / inner) * cols * inner + (row % inner);
}

inline bool topk_better(float va, ulong ia, float vb, ulong ib, bool largest) {
    bool a_nan = isnan(va);
    bool b_nan = isnan(vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

// Integers and F64 compare as 64-bit keys: a larger key is better, and NaN gets the worst one.
inline bool topk_better(ulong ka, ulong ia, ulong kb, ulong ib, bool) {
    return ka != kb ? ka > kb : ia < ib;
}

inline void load_topk(device const uchar *x, constant TypedIntParams &, ulong idx, bool, thread float &v) {
    v = ((device const float *)x)[idx];
}

inline void load_topk(device const uchar *x, constant TypedIntParams &p, ulong idx, bool largest, thread ulong &key) {
    const ulong top = 1ul << 63;
    if (p.a_dtype == DTYPE_F64) {
        ulong bits = ((device const ulong *)x)[idx];
        ulong mag = bits & ~top;
        if (mag > 0x7ff0000000000000ul) { key = 0ul; return; }
        key = mag == bits ? top + mag : top - mag; // -0 equals 0
    } else {
        key = ulong(load_scalar_as_i64(x, p.a_dtype, idx)) ^ (p.flags != 0u ? 0ul : top);
    }
    if (!largest) key = ~key;
}

inline float shuffle_xor(float v, ushort off) { return simd_shuffle_xor(v, off); }
inline ulong shuffle_xor(ulong v, ushort off) { return as_type<ulong>(simd_shuffle_xor(as_type<uint2>(v), off)); }

inline int arg_rank(float v, ulong idx) {
    if (isnan(v)) return idx == 0ul ? 2 : 0;
    return 1;
}

inline bool arg_better(float va, ulong ia, float vb, ulong ib, bool is_max) {
    int ra = arg_rank(va, ia);
    int rb = arg_rank(vb, ib);
    if (ra != rb) return ra > rb;
    if (ra == 1 && va != vb) return is_max ? (va > vb) : (va < vb);
    return ia < ib;
}

inline void atomic_add_f32(device atomic_uint *addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    for (;;) {
        float next_f = as_type<float>(expected) + val;
        uint desired = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// --- Vectorized Byte Copy/Zero (16B/thread), Cast, Dequant, and GEMM Prep ---

kernel void copy_bytes_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong base = ulong(gid) * 16ul;
    if (base >= p.count) return;
    if (base + 16ul <= p.count && ((p.pad & 1ul) != 0ul)) {
        ((device uint4 *)dst)[gid] = ((device const uint4 *)src)[gid];
        return;
    }
    for (ulong k = 0ul; k < 16ul && base + k < p.count; ++k) {
        dst[base + k] = src[base + k];
    }
}

kernel void zero_bytes_kernel(
    device uchar *dst [[buffer(0)]],
    constant CountParams &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    ulong base = ulong(gid) * 16ul;
    if (base >= p.count) return;
    if (base + 16ul <= p.count && ((p.pad & 1ul) != 0ul)) {
        ((device uint4 *)dst)[gid] = uint4(0u);
        return;
    }
    for (ulong k = 0ul; k < 16ul && base + k < p.count; ++k) {
        dst[base + k] = 0;
    }
}

kernel void cast_scalar_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    if (p.src_dtype == DTYPE_F64 || p.dst_dtype == DTYPE_F64) {
        store_f64_bits_as_scalar(dst, p.dst_dtype, i, load_scalar_as_f64_bits(src, p.src_dtype, i));
    } else if (is_int_dtype_m(p.src_dtype) && is_int_dtype_m(p.dst_dtype)) {
        store_i64_as_scalar(dst, p.dst_dtype, i, long(load_scalar_as_u64(src, p.src_dtype, i)));
    } else {
        float v = load_scalar_as_f32(src, p.src_dtype, i);
        store_f32_as_scalar(dst, p.dst_dtype, i, v);
    }
}

// 4-element vectorized float-to-float cast (F32/F16/BF16).
kernel void cast_vec4_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads) {
        float4 v = load_f4_typed(src, p.src_dtype, q);
        store_f4_typed(dst, p.dst_dtype, q, v);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float v = load_scalar_as_f32(src, p.src_dtype, i);
            store_f32_as_scalar(dst, p.dst_dtype, i, v);
        }
    }
}

kernel void dequant_block_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    ulong blk = i >> 5;
    uint lane = uint(i & 31ul);
    float val = 0.0f;
    if (p.src_dtype == DTYPE_Q4_0) {
        device const uchar *bp = src + blk * 18ul;
        float d = f16_to_f32(load_u16_le(bp));
        uchar packed = bp[2u + (lane & 15u)];
        int nib = int((lane < 16u) ? (packed & 0x0fu) : (packed >> 4)) - 8;
        val = float(nib) * d;
    } else if (p.src_dtype == DTYPE_Q4_NF4) {
        device const uchar *bp = src + blk * 18ul;
        float d = f16_to_f32(load_u16_le(bp));
        uchar packed = bp[2u + (lane >> 1)];
        uint nib = ((lane & 1u) == 0u) ? (uint(packed) & 0x0fu) : (uint(packed) >> 4);
        val = kNf4Lut[nib] * d;
    } else if (p.src_dtype == DTYPE_Q8_0) {
        device const uchar *bp = src + blk * 34ul;
        float d = f16_to_f32(load_u16_le(bp));
        val = float(char(bp[2u + lane])) * d;
    }
    store_f32_as_scalar(dst, p.dst_dtype, i, val);
}

kernel void prepare_gemm_f32_kernel(
    device const uchar *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant GemmPrepParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads && (p.src_dtype == DTYPE_F32 || p.src_dtype == DTYPE_F16 || p.src_dtype == DTYPE_BF16)) {
        float4 v = load_f4_typed(src, p.src_dtype, q);
        ((device float4 *)dst)[q] = apply_gemm_round4(v, p.round_mode);
        return;
    }
    ulong base = q << 2;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        dst[base + k] = apply_gemm_round(load_scalar_as_f32(src, p.src_dtype, base + k), p.round_mode);
    }
}

// --- Vectorized Elementwise, Broadcast, Structural, Transpose & Indexing Kernels ---

kernel void copy_kernel(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    out[i] = a[i];
}

kernel void copy_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant ElemOpParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads) {
        if (p.dtype == DTYPE_F32) {
            ((device float4 *)out)[q] = ((device const float4 *)a)[q];
        } else if (p.dtype == DTYPE_F16 || p.dtype == DTYPE_BF16) {
            ((device ushort4 *)out)[q] = ((device const ushort4 *)a)[q];
        }
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            if (p.dtype == DTYPE_F32) ((device float *)out)[i] = ((device const float *)a)[i];
            else ((device ushort *)out)[i] = ((device const ushort *)a)[i];
        }
    }
}

kernel void unary_kernel(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    out[i] = apply_unary(spec.op, a[i]);
}

// Vectorized native F32 / F16 / BF16 unary kernel (4 elements/thread, 16B params).
kernel void unary_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant ElemOpParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    ulong op = ulong(p.op);
    if (q < quads) {
        float4 x = load_f4_typed(a, p.dtype, q);
        float4 r = float4(apply_unary(op, x.x), apply_unary(op, x.y),
                          apply_unary(op, x.z), apply_unary(op, x.w));
        store_f4_typed(out, p.dtype, q, r);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float v = apply_unary(op, load_scalar_as_f32(a, p.dtype, i));
            store_f32_as_scalar(out, p.dtype, i, v);
        }
    }
}

kernel void binary_flat_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    out[i] = apply_binary(spec.op, a[i], b[i]);
}

// Vectorized native F32 / F16 / BF16 flat binary kernel (4 elements/thread, 16B params).
kernel void binary_flat_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant ElemOpParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    ulong op = ulong(p.op);
    if (q < quads) {
        float4 x = load_f4_typed(a, p.dtype, q);
        float4 y = load_f4_typed(b, p.dtype, q);
        float4 r = float4(apply_binary(op, x.x, y.x), apply_binary(op, x.y, y.y),
                          apply_binary(op, x.z, y.z), apply_binary(op, x.w, y.w));
        store_f4_typed(out, p.dtype, q, r);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float v = apply_binary(op, load_scalar_as_f32(a, p.dtype, i),
                                   load_scalar_as_f32(b, p.dtype, i));
            store_f32_as_scalar(out, p.dtype, i, v);
        }
    }
}

// Vectorized right-scalar binary op: out[i] = a[i] op b[0] (F32 / F16 / BF16).
kernel void binary_right_scalar_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Bcast2DParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong count = p.rows;
    ulong q = ulong(gid);
    ulong quads = count >> 2;
    ulong op = ulong(p.op);
    float s = load_scalar_as_f32(b, p.op2, 0ul);
    if (q < quads) {
        float4 x = load_f4_typed(a, p.dtype, q);
        float4 r = float4(apply_binary(op, x.x, s), apply_binary(op, x.y, s),
                          apply_binary(op, x.z, s), apply_binary(op, x.w, s));
        store_f4_typed(out, p.dtype, q, r);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < count; ++i) {
            float v = apply_binary(op, load_scalar_as_f32(a, p.dtype, i), s);
            store_f32_as_scalar(out, p.dtype, i, v);
        }
    }
}

// Vectorized 2D row/col broadcast binary op (eliminates 64-bit div in binary_strided_kernel).
// p.flags bit 0 = col_bcast; p.cols is in elements (must be multiple of 4 for vec4).
kernel void binary_bcast2d_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Bcast2DParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    ulong quads = p.cols >> 2;
    ulong q = ulong(gid.x);
    ulong r = ulong(gid.y);
    if (q >= quads || r >= p.rows) return;
    ulong idx = r * quads + q;
    ulong op = ulong(p.op);
    float4 x = load_f4_typed(a, p.dtype, idx);
    float4 res;
    if ((p.flags & 1u) == 0u) {
        float4 y = load_f4_typed(b, p.dtype, q);
        res = float4(apply_binary(op, x.x, y.x), apply_binary(op, x.y, y.y),
                     apply_binary(op, x.z, y.z), apply_binary(op, x.w, y.w));
    } else {
        float s = load_scalar_as_f32(b, p.dtype, r);
        res = float4(apply_binary(op, x.x, s), apply_binary(op, x.y, s),
                     apply_binary(op, x.z, s), apply_binary(op, x.w, s));
    }
    store_f4_typed(out, p.dtype, idx, res);
}

// Function-constant specialized zero-switch float4/half4/bf16x4 elementwise kernels!
kernel void unary_vec4_fc_kernel(
    device const uchar *a [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant ElemOpParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads) {
        float4 x = load_f4_typed(a, FC_ELEM_DTYPE, q);
        store_f4_typed(out, FC_ELEM_DTYPE, q, apply_unary4(FC_ELEM_OP1, x));
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float v = apply_unary(ulong(FC_ELEM_OP1), load_scalar_as_f32(a, FC_ELEM_DTYPE, i));
            store_f32_as_scalar(out, FC_ELEM_DTYPE, i, v);
        }
    }
}

kernel void binary_flat_vec4_fc_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant ElemOpParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads) {
        float4 x = load_f4_typed(a, FC_ELEM_DTYPE, q);
        float4 y = load_f4_typed(b, FC_ELEM_DTYPE, q);
        store_f4_typed(out, FC_ELEM_DTYPE, q, apply_binary4(FC_ELEM_OP1, x, y));
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float v = apply_binary(ulong(FC_ELEM_OP1),
                                   load_scalar_as_f32(a, FC_ELEM_DTYPE, i),
                                   load_scalar_as_f32(b, FC_ELEM_DTYPE, i));
            store_f32_as_scalar(out, FC_ELEM_DTYPE, i, v);
        }
    }
}

kernel void binary_right_scalar_vec4_fc_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Bcast2DParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong count = p.rows;
    ulong q = ulong(gid);
    ulong quads = count >> 2;
    float s = load_scalar_as_f32(b, FC_ELEM_DTYPE2, 0ul);
    if (q < quads) {
        float4 x = load_f4_typed(a, FC_ELEM_DTYPE, q);
        store_f4_typed(out, FC_ELEM_DTYPE, q, apply_binary4(FC_ELEM_OP1, x, float4(s)));
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < count; ++i) {
            float v = apply_binary(ulong(FC_ELEM_OP1), load_scalar_as_f32(a, FC_ELEM_DTYPE, i), s);
            store_f32_as_scalar(out, FC_ELEM_DTYPE, i, v);
        }
    }
}

kernel void binary_bcast2d_vec4_fc_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Bcast2DParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    ulong quads = p.cols >> 2;
    ulong q = ulong(gid.x);
    ulong r = ulong(gid.y);
    if (q >= quads || r >= p.rows) return;
    ulong idx = r * quads + q;
    float4 x = load_f4_typed(a, FC_ELEM_DTYPE, idx);
    float4 y = ((FC_ELEM_MODE & 1u) == 0u)
        ? load_f4_typed(b, FC_ELEM_DTYPE, q)
        : float4(load_scalar_as_f32(b, FC_ELEM_DTYPE, r));
    store_f4_typed(out, FC_ELEM_DTYPE, idx, apply_binary4(FC_ELEM_OP1, x, y));
}

kernel void broadcast2d_unary_vec4_fc_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *mid_out [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant Bcast2DParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    ulong quads = p.cols >> 2;
    ulong q = ulong(gid.x);
    ulong r = ulong(gid.y);
    if (q >= quads || r >= p.rows) return;
    ulong idx = r * quads + q;
    float4 x = load_f4_typed(a, FC_ELEM_DTYPE, idx);
    float4 y = ((FC_ELEM_MODE & 1u) == 0u)
        ? load_f4_typed(b, FC_ELEM_DTYPE, q)
        : float4(load_scalar_as_f32(b, FC_ELEM_DTYPE, r));
    float4 m = apply_binary4(FC_ELEM_OP1, x, y);
    if ((FC_ELEM_MODE & 2u) != 0u) store_f4_typed(mid_out, FC_ELEM_DTYPE, idx, m);
    store_f4_typed(out, FC_ELEM_DTYPE, idx, apply_unary4(FC_ELEM_OP2, m));
}

kernel void flat_pair_vec4_fc_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device const uchar *c [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant FlatPairParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    float sc = (FC_ELEM_MODE == 5u) ? load_scalar_as_f32(c, FC_ELEM_DTYPE, 0ul) : 0.0f;
    if (q < quads) {
        float4 xa = load_f4_typed(a, FC_ELEM_DTYPE, q);
        float4 xb = load_f4_typed(b, FC_ELEM_DTYPE, q);
        float4 res;
        if (FC_ELEM_MODE == 0u) {
            res = apply_unary4(FC_ELEM_OP2, apply_binary4(FC_ELEM_OP1, xa, xb));
        } else if (FC_ELEM_MODE == 1u) {
            res = apply_binary4(FC_ELEM_OP2, apply_unary4(FC_ELEM_OP1, xa), xb);
        } else if (FC_ELEM_MODE == 2u) {
            res = apply_binary4(FC_ELEM_OP2, xb, apply_unary4(FC_ELEM_OP1, xa));
        } else if (FC_ELEM_MODE == 3u) {
            float4 xc = load_f4_typed(c, FC_ELEM_DTYPE, q);
            res = apply_binary4(FC_ELEM_OP2, apply_binary4(FC_ELEM_OP1, xa, xb), xc);
        } else if (FC_ELEM_MODE == 4u) {
            float4 xc = load_f4_typed(c, FC_ELEM_DTYPE, q);
            res = apply_binary4(FC_ELEM_OP2, xc, apply_binary4(FC_ELEM_OP1, xa, xb));
        } else {
            res = apply_binary4(FC_ELEM_OP2, apply_binary4(FC_ELEM_OP1, xa, xb), float4(sc));
        }
        store_f4_typed(out, FC_ELEM_DTYPE, q, res);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float va = load_scalar_as_f32(a, FC_ELEM_DTYPE, i);
            float vb = load_scalar_as_f32(b, FC_ELEM_DTYPE, i);
            float vc = (FC_ELEM_MODE == 3u || FC_ELEM_MODE == 4u)
                ? load_scalar_as_f32(c, FC_ELEM_DTYPE, i) : 0.0f;
            float r;
            if (FC_ELEM_MODE == 0u)      r = apply_unary(ulong(FC_ELEM_OP2), apply_binary(ulong(FC_ELEM_OP1), va, vb));
            else if (FC_ELEM_MODE == 1u) r = apply_binary(ulong(FC_ELEM_OP2), apply_unary(ulong(FC_ELEM_OP1), va), vb);
            else if (FC_ELEM_MODE == 2u) r = apply_binary(ulong(FC_ELEM_OP2), vb, apply_unary(ulong(FC_ELEM_OP1), va));
            else if (FC_ELEM_MODE == 3u) r = apply_binary(ulong(FC_ELEM_OP2), apply_binary(ulong(FC_ELEM_OP1), va, vb), vc);
            else if (FC_ELEM_MODE == 4u) r = apply_binary(ulong(FC_ELEM_OP2), vc, apply_binary(ulong(FC_ELEM_OP1), va, vb));
            else                         r = apply_binary(ulong(FC_ELEM_OP2), apply_binary(ulong(FC_ELEM_OP1), va, vb), sc);
            store_f32_as_scalar(out, FC_ELEM_DTYPE, i, r);
        }
    }
}

// General fused multi-op flat elementwise chain kernel (up to 64 consecutive ops -> 1 dispatch!).
inline float4 chain_load_f4(
    uint idx, ulong q,
    device const uchar *in0, device const uchar *in1, device const uchar *in2, device const uchar *in3,
    device const uchar *in4, device const uchar *in5, device const uchar *in6, device const uchar *in7)
{
    switch (idx) {
        case 0u: return load_f4_typed(in0, FC_ELEM_DTYPE, q);
        case 1u: return load_f4_typed(in1, FC_ELEM_DTYPE, q);
        case 2u: return load_f4_typed(in2, FC_ELEM_DTYPE, q);
        case 3u: return load_f4_typed(in3, FC_ELEM_DTYPE, q);
        case 4u: return load_f4_typed(in4, FC_ELEM_DTYPE, q);
        case 5u: return load_f4_typed(in5, FC_ELEM_DTYPE, q);
        case 6u: return load_f4_typed(in6, FC_ELEM_DTYPE, q);
        default: return load_f4_typed(in7, FC_ELEM_DTYPE, q);
    }
}

inline float chain_load_scalar(
    uint idx, ulong i,
    device const uchar *in0, device const uchar *in1, device const uchar *in2, device const uchar *in3,
    device const uchar *in4, device const uchar *in5, device const uchar *in6, device const uchar *in7)
{
    switch (idx) {
        case 0u: return load_scalar_as_f32(in0, FC_ELEM_DTYPE, i);
        case 1u: return load_scalar_as_f32(in1, FC_ELEM_DTYPE, i);
        case 2u: return load_scalar_as_f32(in2, FC_ELEM_DTYPE, i);
        case 3u: return load_scalar_as_f32(in3, FC_ELEM_DTYPE, i);
        case 4u: return load_scalar_as_f32(in4, FC_ELEM_DTYPE, i);
        case 5u: return load_scalar_as_f32(in5, FC_ELEM_DTYPE, i);
        case 6u: return load_scalar_as_f32(in6, FC_ELEM_DTYPE, i);
        default: return load_scalar_as_f32(in7, FC_ELEM_DTYPE, i);
    }
}

kernel void elem_chain_vec4_fc_kernel(
    device const uchar *in0 [[buffer(0)]],
    device const uchar *in1 [[buffer(1)]],
    device const uchar *in2 [[buffer(2)]],
    device const uchar *in3 [[buffer(3)]],
    device const uchar *in4 [[buffer(4)]],
    device const uchar *in5 [[buffer(5)]],
    device const uchar *in6 [[buffer(6)]],
    device const uchar *in7 [[buffer(7)]],
    device uchar *out [[buffer(8)]],
    constant ElemChainParams &p [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads) {
        float4 v = load_f4_typed(in0, FC_ELEM_DTYPE, q);
        for (uint k = 0u; k < p.num_ops; ++k) {
            ElemChainOp e = p.ops[k];
            uint op = uint(e.op);
            uint kd = uint(e.kind);
            if (kd == 0u) {
                v = apply_unary4(op, v);
            } else if (kd == 1u) {
                v = apply_binary4(op, v, chain_load_f4(uint(e.arg_buf), q, in0, in1, in2, in3, in4, in5, in6, in7));
            } else if (kd == 2u) {
                v = apply_binary4(op, chain_load_f4(uint(e.arg_buf), q, in0, in1, in2, in3, in4, in5, in6, in7), v);
            } else if (kd == 3u) {
                v = apply_binary4(op, v, float4(chain_load_scalar(uint(e.arg_buf), 0ul, in0, in1, in2, in3, in4, in5, in6, in7)));
            } else if (kd == 4u) {
                v = apply_binary4(op, float4(chain_load_scalar(uint(e.arg_buf), 0ul, in0, in1, in2, in3, in4, in5, in6, in7)), v);
            } else {
                v = apply_binary4(op, v, v);
            }
        }
        store_f4_typed(out, FC_ELEM_DTYPE, q, v);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float v = load_scalar_as_f32(in0, FC_ELEM_DTYPE, i);
            for (uint k = 0u; k < p.num_ops; ++k) {
                ElemChainOp e = p.ops[k];
                ulong op = ulong(e.op);
                uint kd = uint(e.kind);
                if (kd == 0u) {
                    v = apply_unary(op, v);
                } else if (kd == 1u) {
                    v = apply_binary(op, v, chain_load_scalar(uint(e.arg_buf), i, in0, in1, in2, in3, in4, in5, in6, in7));
                } else if (kd == 2u) {
                    v = apply_binary(op, chain_load_scalar(uint(e.arg_buf), i, in0, in1, in2, in3, in4, in5, in6, in7), v);
                } else if (kd == 3u) {
                    v = apply_binary(op, v, chain_load_scalar(uint(e.arg_buf), 0ul, in0, in1, in2, in3, in4, in5, in6, in7));
                } else if (kd == 4u) {
                    v = apply_binary(op, chain_load_scalar(uint(e.arg_buf), 0ul, in0, in1, in2, in3, in4, in5, in6, in7), v);
                } else {
                    v = apply_binary(op, v, v);
                }
            }
            store_f32_as_scalar(out, FC_ELEM_DTYPE, i, v);
        }
    }
}

kernel void binary_strided_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong la = 0ul, lb = 0ul;
    strided_offsets(spec, i, la, lb);
    out[i] = apply_binary(spec.op, a[la], b[lb]);
}

kernel void gather_strided_kernel(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong la = strided_offset(spec, i, spec.left);
    out[i] = a[la];
}

// Vectorized broadcast scalar fill: out[0..count-1] = src[0].
kernel void fill_vec4_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant ElemOpParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    float v = load_scalar_as_f32(src, p.dtype, 0ul);
    if (q < quads) {
        store_f4_typed(out, p.dtype, q, float4(v));
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            store_f32_as_scalar(out, p.dtype, i, v);
        }
    }
}

// Bank-conflict-free 32x32 threadgroup-tiled 2D / batched transpose (F32 / F16 / BF16).
// src: [batches, dst_cols, dst_rows] -> dst: [batches, dst_rows, dst_cols].
// Threadgroup = (32, 8, 1); each thread handles 4 rows.
kernel void transpose_2d_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant TransposeParams &p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float tile[32][33];
    uint tx = tid.x;
    uint ty = tid.y;
    uint batch = tgid.z;
    if (batch >= p.batches) return;

    ulong src_rows = ulong(p.dst_cols);
    ulong src_cols = ulong(p.dst_rows);
    ulong plane = src_rows * src_cols;
    ulong base = ulong(batch) * plane;

    uint x_in = tgid.x * 32u + tx;
    uint y_in0 = tgid.y * 32u + ty;
    for (uint k = 0u; k < 32u; k += 8u) {
        uint y = y_in0 + k;
        if (y < p.dst_cols && x_in < p.dst_rows) {
            tile[ty + k][tx] = load_scalar_as_f32(src, p.dtype, base + ulong(y) * src_cols + ulong(x_in));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint x_out = tgid.y * 32u + tx;
    uint y_out0 = tgid.x * 32u + ty;
    for (uint k = 0u; k < 32u; k += 8u) {
        uint y = y_out0 + k;
        if (y < p.dst_rows && x_out < p.dst_cols) {
            store_f32_as_scalar(dst, p.dtype, base + ulong(y) * src_rows + ulong(x_out), tile[tx][ty + k]);
        }
    }
}

// Vectorized [0, 2, 1, 3] permute (+ optional fused row bias for Q/K/V head split).
// d3 must be a multiple of 4.
// flags: bit 0 = has_bias, bit 1 = write_bias_out.
kernel void permute_0213_vec4_kernel(
    device const uchar *x [[buffer(0)]],
    device const uchar *bias [[buffer(1)]],
    device uchar *bias_out [[buffer(2)]],
    device uchar *perm_out [[buffer(3)]],
    constant Permute0213Params &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint q3 = p.d3 >> 2;
    uint q = gid.x;
    uint i2 = gid.y;
    uint b_h = gid.z;
    uint i0 = b_h / p.d1;
    uint i1 = b_h - i0 * p.d1;
    if (q >= q3 || i2 >= p.d2 || i0 >= p.d0) return;

    ulong src_idx = ((ulong(i0) * ulong(p.d2) + ulong(i2)) * ulong(p.d1) + ulong(i1)) * ulong(q3) + ulong(q);
    ulong dst_idx = ((ulong(i0) * ulong(p.d1) + ulong(i1)) * ulong(p.d2) + ulong(i2)) * ulong(q3) + ulong(q);
    float4 v = load_f4_typed(x, p.dtype, src_idx);
    if ((p.flags & 1u) != 0u) {
        float4 b = load_f4_typed(bias, p.dtype, ulong(i1) * ulong(q3) + ulong(q));
        v += b;
        if ((p.flags & 2u) != 0u) store_f4_typed(bias_out, p.dtype, src_idx, v);
    }
    store_f4_typed(perm_out, p.dtype, dst_idx, v);
}

// Fast 32-bit float4 NHWC unfold (C % 4 == 0, aligned16): amortizes patch coords across kh*kw!
kernel void window_unfold_vec4_kernel(
    device const float4 *src [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint h = uint(spec.dims[1]);
    uint w = uint(spec.dims[2]);
    uint qC = uint(spec.dims[3]) >> 2;
    uint out_h = uint(spec.rows);
    uint out_w = uint(spec.cols);
    uint kh = uint(spec.left[0]);
    uint kw = uint(spec.left[1]);
    uint stride_h = uint(spec.left[2]);
    uint pad_h = uint(spec.left[3]);
    uint stride_w = stride_h;
    uint pad_w = pad_h;
    uint dil_h = 1u;
    uint dil_w = 1u;
    if (spec.left[6] != 0ul || spec.left[7] != 0ul ||
        spec.left[4] != 0ul || spec.left[5] != 0ul) {
        stride_w = spec.left[4] != 0ul ? uint(spec.left[4]) : stride_h;
        pad_w = uint(spec.left[5]);
        dil_h = spec.left[6] != 0ul ? uint(spec.left[6]) : 1u;
        dil_w = spec.left[7] != 0ul ? uint(spec.left[7]) : 1u;
    }

    uint total_work = uint(spec.dims[0]) * out_h * out_w * qC;
    if (gid >= total_work) return;

    uint patch = gid / qC;
    uint cq = gid - patch * qC;
    uint t = patch / out_w;
    uint col = patch - t * out_w;
    uint batch = t / out_h;
    uint row = t - batch * out_h;

    uint out_base = patch * (kh * kw * qC) + cq;
    uint x0 = col * stride_w;
    uint y0 = row * stride_h;
    uint bh = batch * h;

    for (uint dy = 0u; dy < kh; ++dy) {
        uint y = y0 + dy * dil_h;
        bool y_ok = (y >= pad_h) && ((y - pad_h) < h);
        uint row_base = y_ok ? ((bh + (y - pad_h)) * w) : 0u;
        uint dy_off = out_base + dy * kw * qC;
        for (uint dx = 0u; dx < kw; ++dx) {
            uint x = x0 + dx * dil_w;
            float4 val = float4(0.0f);
            if (y_ok && x >= pad_w && (x - pad_w) < w) {
                val = src[(row_base + (x - pad_w)) * qC + cq];
            }
            out[dy_off + dx * qC] = val;
        }
    }
}

// Fast 32-bit float4 NHWC fold (C % 4 == 0, aligned16).
kernel void window_fold_vec4_kernel(
    device const float4 *src [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint h = uint(spec.dims[1]);
    uint w = uint(spec.dims[2]);
    uint qC = uint(spec.dims[3]) >> 2;
    uint out_h = uint(spec.rows);
    uint out_w = uint(spec.cols);
    uint kh = uint(spec.left[0]);
    uint kw = uint(spec.left[1]);
    uint stride_h = uint(spec.left[2]);
    uint pad_h = uint(spec.left[3]);
    uint stride_w = stride_h;
    uint pad_w = pad_h;
    uint dil_h = 1u;
    uint dil_w = 1u;
    if (spec.left[6] != 0ul || spec.left[7] != 0ul ||
        spec.left[4] != 0ul || spec.left[5] != 0ul) {
        stride_w = spec.left[4] != 0ul ? uint(spec.left[4]) : stride_h;
        pad_w = uint(spec.left[5]);
        dil_h = spec.left[6] != 0ul ? uint(spec.left[6]) : 1u;
        dil_w = spec.left[7] != 0ul ? uint(spec.left[7]) : 1u;
    }

    uint total_q = uint(spec.count >> 2);
    if (gid >= total_q) return;

    uint t = gid / qC;
    uint cq = gid - t * qC;
    uint tx = t / w;
    uint x = (t - tx * w) + pad_w;
    uint batch = tx / h;
    uint y = (tx - batch * h) + pad_h;

    uint b_off = batch * out_h;
    uint k_stride = kh * kw * qC;
    float4 sum = float4(0.0f);
    for (uint dy = kh; dy-- > 0u;) {
        uint oy = dy * dil_h;
        if (oy > y) continue;
        uint ry = y - oy;
        if (ry % stride_h != 0u) continue;
        uint r = ry / stride_h;
        if (r >= out_h) continue;
        uint p_row = (b_off + r) * out_w;
        uint dy_off = dy * kw * qC + cq;
        for (uint dx = kw; dx-- > 0u;) {
            uint ox = dx * dil_w;
            if (ox > x) continue;
            uint rx = x - ox;
            if (rx % stride_w != 0u) continue;
            uint col = rx / stride_w;
            if (col >= out_w) continue;
            sum += src[(p_row + col) * k_stride + dy_off + dx * qC];
        }
    }
    out[gid] = sum;
}

template <typename T> inline T window_load(device const uchar *src, constant TypedIntParams &p, ulong idx);
template <> inline float window_load<float>(device const uchar *src, constant TypedIntParams &, ulong idx) {
    return ((device const float *)src)[idx];
}
template <> inline ulong window_load<ulong>(device const uchar *src, constant TypedIntParams &p, ulong idx) {
    return load_scalar_as_u64(src, p.a_dtype, idx);
}

inline void window_store(device uchar *out, constant TypedIntParams &, ulong idx, float v) {
    ((device float *)out)[idx] = v;
}
inline void window_store(device uchar *out, constant TypedIntParams &p, ulong idx, ulong v) {
    store_i64_as_scalar(out, p.out_dtype, idx, long(v));
}

inline float window_sum(constant TypedIntParams &, float x, float y) { return x + y; }
inline ulong window_sum(constant TypedIntParams &p, ulong x, ulong y) {
    if (p.flags == 0u) return x + y;
    // F64 bits add up in F32, but a value that is alone keeps all its bits.
    if ((y << 1) == 0ul) return x;
    if ((x << 1) == 0ul) return y;
    return f32_to_f64_bits(f64_bits_to_f32(x) + f64_bits_to_f32(y));
}

// NHWC sliding-window unfold/fold matching heme::window_params in backends/common/math.hpp.
template <typename T>
kernel void window_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant TypedIntParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    constant MetalSpec &spec = p.spec;
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    uint h = uint(spec.dims[1]);
    uint w = uint(spec.dims[2]);
    uint channels = uint(spec.dims[3]);
    uint kh = uint(spec.left[0]);
    uint kw = uint(spec.left[1]);
    uint stride_h = uint(spec.left[2]);
    uint pad_h = uint(spec.left[3]);
    uint stride_w = stride_h;
    uint pad_w = pad_h;
    uint dil_h = 1u;
    uint dil_w = 1u;
    if (spec.left[6] != 0ul || spec.left[7] != 0ul ||
        spec.left[4] != 0ul || spec.left[5] != 0ul) {
        stride_w = spec.left[4] != 0ul ? uint(spec.left[4]) : stride_h;
        pad_w = uint(spec.left[5]);
        dil_h = spec.left[6] != 0ul ? uint(spec.left[6]) : 1u;
        dil_w = spec.left[7] != 0ul ? uint(spec.left[7]) : 1u;
    }

    // 32-bit coordinate fast path (avoids slow 64-bit software division on Apple GPU!).
    if (spec.count <= 0xfffffffful) {
        uint ui = gid;
        uint t = ui / channels;
        uint c = ui - t * channels;
        uint out_h = uint(spec.rows);
        uint out_w = uint(spec.cols);
        if (spec.op == OP_UNFOLD) {
            uint t1 = t / kw; uint dx = t - t1 * kw;
            uint t2 = t1 / kh; uint dy = t1 - t2 * kh;
            uint t3 = t2 / out_w; uint col = t2 - t3 * out_w;
            uint batch = t3 / out_h; uint row = t3 - batch * out_h;
            uint x = col * stride_w + dx * dil_w;
            uint y = row * stride_h + dy * dil_h;
            if (x < pad_w || y < pad_h || (x - pad_w) >= w || (y - pad_h) >= h) {
                window_store(out, p, ui, T(0));
                return;
            }
            ulong r = ulong(batch) * ulong(h) + ulong(y - pad_h);
            ulong at = (r * ulong(w) + ulong(x - pad_w)) * ulong(channels) + ulong(c);
            window_store(out, p, ui, window_load<T>(src, p, at));
        } else {
            uint t1 = t / w; uint x = (t - t1 * w) + pad_w;
            uint batch = t1 / h; uint y = (t1 - batch * h) + pad_h;
            T sum = T(0);
            for (uint dy = kh; dy-- > 0u;) {
                uint oy = dy * dil_h;
                if (oy > y || (y - oy) % stride_h != 0u) continue;
                uint r = (y - oy) / stride_h;
                if (r >= out_h) continue;
                for (uint dx = kw; dx-- > 0u;) {
                    uint ox = dx * dil_w;
                    if (ox > x || (x - ox) % stride_w != 0u) continue;
                    uint col = (x - ox) / stride_w;
                    if (col >= out_w) continue;
                    ulong patch = (ulong(batch) * ulong(out_h) + ulong(r)) * ulong(out_w) + ulong(col);
                    ulong at = ((patch * ulong(kh) + ulong(dy)) * ulong(kw) + ulong(dx)) * ulong(channels) + ulong(c);
                    sum = window_sum(p, sum, window_load<T>(src, p, at));
                }
            }
            window_store(out, p, ui, sum);
        }
        return;
    }

    ulong idx_orig = i;
    uint c = uint(i % ulong(channels));
    ulong t = i / ulong(channels);
    if (spec.op == OP_UNFOLD) {
        uint dx = uint(t % ulong(kw));
        t /= ulong(kw);
        uint dy = uint(t % ulong(kh));
        t /= ulong(kh);
        uint col = uint(t % spec.cols);
        t /= spec.cols;
        uint row = uint(t % spec.rows);
        ulong batch = t / spec.rows;
        uint x = col * stride_w + dx * dil_w;
        uint y = row * stride_h + dy * dil_h;
        if (x < pad_w || y < pad_h || (x - pad_w) >= w || (y - pad_h) >= h) {
            window_store(out, p, idx_orig, T(0));
            return;
        }
        ulong r = batch * ulong(h) + ulong(y - pad_h);
        ulong at = (r * ulong(w) + ulong(x - pad_w)) * ulong(channels) + ulong(c);
        window_store(out, p, idx_orig, window_load<T>(src, p, at));
    } else {
        uint x = uint(t % ulong(w)) + pad_w;
        t /= ulong(w);
        uint y = uint(t % ulong(h)) + pad_h;
        ulong batch = t / ulong(h);
        T sum = T(0);
        for (uint dy = kh; dy-- > 0u;) {
            uint oy = dy * dil_h;
            if (oy > y || (y - oy) % stride_h != 0u) continue;
            uint r = (y - oy) / stride_h;
            if (ulong(r) >= spec.rows) continue;
            for (uint dx = kw; dx-- > 0u;) {
                uint ox = dx * dil_w;
                if (ox > x || (x - ox) % stride_w != 0u) continue;
                uint col = (x - ox) / stride_w;
                if (ulong(col) >= spec.cols) continue;
                ulong patch = (batch * spec.rows + ulong(r)) * spec.cols + ulong(col);
                ulong at = ((patch * ulong(kh) + ulong(dy)) * ulong(kw) + ulong(dx)) * ulong(channels) + ulong(c);
                sum = window_sum(p, sum, window_load<T>(src, p, at));
            }
        }
        window_store(out, p, idx_orig, sum);
    }
}

template [[host_name("window_kernel")]] kernel decltype(window_kernel<float>) window_kernel<float>;
template [[host_name("window_typed_kernel")]] kernel decltype(window_kernel<ulong>) window_kernel<ulong>;

kernel void slice_kernel(
    device const float *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong src_axis = spec.left[0];
    ulong start = spec.left[1];
    ulong stride = spec.left[2];
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % spec.cols;
    ulong o = t / spec.cols;
    out[i] = src[(o * src_axis + start + j * stride) * inner + k];
}

kernel void concat_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong a_axis = spec.left[0];
    ulong b_axis = spec.left[1];
    ulong out_axis = spec.cols;
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % out_axis;
    ulong o = t / out_axis;
    if (j < a_axis) {
        out[i] = a[(o * a_axis + j) * inner + k];
    } else {
        out[i] = b[(o * b_axis + (j - a_axis)) * inner + k];
    }
}

kernel void pad_kernel(
    device const float *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong src_axis = spec.cols;
    ulong before = spec.left[0];
    ulong after = spec.left[1];
    ulong mode = spec.left[2];
    ulong inner = spec.inner;
    ulong out_axis = src_axis + before + after;
    float fill = as_type<float>(uint(spec.flags));
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % out_axis;
    ulong o = t / out_axis;
    if (j >= before && j < before + src_axis) {
        out[i] = src[(o * src_axis + (j - before)) * inner + k];
    } else if (mode == PAD_CONSTANT) {
        out[i] = fill;
    } else if (mode == PAD_REFLECT) {
        ulong sj = (j < before) ? (before - j) : (src_axis - 2ul - (j - before - src_axis));
        out[i] = src[(o * src_axis + sj) * inner + k];
    } else {
        ulong sj = (j < before) ? 0ul : (src_axis - 1ul);
        out[i] = src[(o * src_axis + sj) * inner + k];
    }
}

kernel void select_kernel(
    device const float *cond [[buffer(0)]],
    device const float *t_val [[buffer(1)]],
    device const float *f_val [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MetalSpec &spec [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    out[i] = (cond[i] != 0.0f) ? t_val[i] : f_val[i];
}

kernel void select_vec4_kernel(
    device const float4 *cond [[buffer(0)]],
    device const float4 *t_val [[buffer(1)]],
    device const float4 *f_val [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    constant CountParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    if (q < quads) {
        float4 c = cond[q];
        float4 tv = t_val[q];
        float4 fv = f_val[q];
        out[q] = select(fv, tv, c != float4(0.0f));
        return;
    }
    if (q == quads) {
        device const float *cs = (device const float *)cond;
        device const float *ts = (device const float *)t_val;
        device const float *fs = (device const float *)f_val;
        device float *os = (device float *)out;
        for (ulong i = quads << 2; i < p.count; ++i) {
            os[i] = (cs[i] != 0.0f) ? ts[i] : fs[i];
        }
    }
}

inline float splitmix64_f32(ulong z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    z ^= z >> 31;
    return float(uint(z >> 40)) * 5.9604644775390625e-8f;
}

kernel void rand_uniform_kernel(
    device const float *seed_ptr [[buffer(0)]],
    device const float *counter_ptr [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant CountParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    ulong s = ulong(as_type<uint>(seed_ptr[0]));
    ulong c = ulong(as_type<uint>(counter_ptr[0]));
    ulong base = 0x9e3779b97f4a7c15ul
               + s * 0xbf58476d1ce4e5b9ul
               + c * 0x94d049bb133111ebul;
    if (q < quads && ((p.pad & 1ul) != 0ul)) {
        ulong i0 = q << 2;
        ((device float4 *)out)[q] = float4(
            splitmix64_f32(i0 + base),
            splitmix64_f32(i0 + 1ul + base),
            splitmix64_f32(i0 + 2ul + base),
            splitmix64_f32(i0 + 3ul + base));
        return;
    }
    ulong i0 = q << 2;
    for (ulong k = 0ul; k < 4ul && i0 + k < p.count; ++k) {
        out[i0 + k] = splitmix64_f32(i0 + k + base);
    }
}

// --- Reductions (Zero/1-barrier Simdgroup Shuffle + float4 + Coalesced Strided) ---

// Zero-barrier 4-simdgroup (4 rows/TG) float4 4-way ILP DS reduction for inner==1, cols%4==0.
kernel void reduce_warp_vec4_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ReduceStridedParams &p [[buffer(2)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.outer) return;
    ulong quads = p.cols >> 2;
    device const float4 *src = (device const float4 *)(x + row * p.cols);
    DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
    for (ulong j = ulong(tid.x); j < quads; j += 32ul) {
        float4 v = src[j];
        s0 = ds_add_f(s0, v.x);
        s1 = ds_add_f(s1, v.y);
        s2 = ds_add_f(s2, v.z);
        s3 = ds_add_f(s3, v.w);
    }
    DS sum = simd_sum_ds(ds_add(ds_add(s0, s1), ds_add(s2, s3)));
    if (tid.x == 0u) {
        out[row] = (p.is_mean != 0u) ? ds_div_ulong(sum, p.cols) : ds_to_float(sum);
    }
}

kernel void reduce_sum_mean_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_warps[8];
    ulong row = ulong(tgid);
    if (row >= spec.count) return;
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    DS acc = {0.0f, 0.0f};
    if (inner == 1ul) {
        device const float *src = x + row * cols;
        if ((cols & 3ul) == 0ul && ((spec.flags & 1ul) != 0ul)) {
            device const float4 *src4 = (device const float4 *)src;
            ulong quads = cols >> 2;
            DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
            for (ulong j = ulong(tid); j < quads; j += ulong(TG_SIZE)) {
                float4 v = src4[j];
                s0 = ds_add_f(s0, v.x);
                s1 = ds_add_f(s1, v.y);
                s2 = ds_add_f(s2, v.z);
                s3 = ds_add_f(s3, v.w);
            }
            acc = ds_add(ds_add(s0, s1), ds_add(s2, s3));
        } else {
            for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
                acc = ds_add_f(acc, src[j]);
            }
        }
    } else {
        ulong start = row_start(row, cols, inner);
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            acc = ds_add_f(acc, x[start + j * inner]);
        }
    }
    DS sum = tg256_sum_ds(acc, simd_lane, simd_id, s_warps);
    if (tid == 0u) {
        out[row] = (spec.op == OP_MEAN) ? ds_div_ulong(sum, cols) : ds_to_float(sum);
    }
}

kernel void reduce_part_kernel(
    device const float *x [[buffer(0)]],
    device DS *partial [[buffer(1)]],
    constant ReducePartParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_warps[8];
    uint tid = tid2.x;
    ulong part = ulong(tgid.x);
    ulong row = ulong(tgid.y);
    if (row >= p.rows || part >= p.parts) return;
    device const float *src = x + row * p.cols;
    DS acc = {0.0f, 0.0f};
    if ((p.cols & 3ul) == 0ul && ((p.is_mean & 2ul) != 0ul)) {
        device const float4 *src4 = (device const float4 *)src;
        ulong quads = p.cols >> 2;
        ulong stride = p.parts * ulong(TG_SIZE);
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
        for (ulong j = part * ulong(TG_SIZE) + ulong(tid); j < quads; j += stride) {
            float4 v = src4[j];
            s0 = ds_add_f(s0, v.x);
            s1 = ds_add_f(s1, v.y);
            s2 = ds_add_f(s2, v.z);
            s3 = ds_add_f(s3, v.w);
        }
        acc = ds_add(ds_add(s0, s1), ds_add(s2, s3));
    } else {
        ulong stride = p.parts * ulong(TG_SIZE);
        for (ulong j = part * ulong(TG_SIZE) + ulong(tid); j < p.cols; j += stride) {
            acc = ds_add_f(acc, src[j]);
        }
    }
    DS sum = tg256_sum_ds(acc, simd_lane, simd_id, s_warps);
    if (tid == 0u) {
        partial[row * p.parts + part] = sum;
    }
}

kernel void reduce_finish_kernel(
    device const DS *partial [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ReducePartParams &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_warps[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    device const DS *src = partial + row * p.parts;
    DS acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < p.parts; j += ulong(TG_SIZE)) {
        acc = ds_add(acc, src[j]);
    }
    DS sum = tg256_sum_ds(acc, simd_lane, simd_id, s_warps);
    if (tid == 0u) {
        out[row] = ((p.is_mean & 1ul) != 0ul) ? ds_div_ulong(sum, p.cols) : ds_to_float(sum);
    }
}

// Coalesced float4 strided reduction (inner % 4 == 0, e.g. d_bias in Linear/Conv2d).
// Threadgroup = (16, 16, 1) = 256 threads; tx reads adjacent float4 columns, ty reduces along cols.
kernel void reduce_strided_vec4_kernel(
    device const float4 *x [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant ReduceStridedParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup DS s0[16][16];
    threadgroup DS s1[16][16];
    threadgroup DS s2[16][16];
    threadgroup DS s3[16][16];

    ulong quads = p.inner >> 2;
    ulong outer = ulong(tgid.y);
    ulong q = ulong(tgid.x) * 16ul + ulong(tid.x);
    if (outer >= p.outer) return;

    device const float4 *plane = x + outer * p.cols * quads;
    DS a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
    if (q < quads) {
        for (ulong j = ulong(tid.y); j < p.cols; j += 16ul) {
            float4 v = plane[j * quads + q];
            a0 = ds_add_f(a0, v.x);
            a1 = ds_add_f(a1, v.y);
            a2 = ds_add_f(a2, v.z);
            a3 = ds_add_f(a3, v.w);
        }
    }
    s0[tid.y][tid.x] = a0;
    s1[tid.y][tid.x] = a1;
    s2[tid.y][tid.x] = a2;
    s3[tid.y][tid.x] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 8u; st > 0u; st >>= 1u) {
        if (tid.y < st) {
            s0[tid.y][tid.x] = ds_add(s0[tid.y][tid.x], s0[tid.y + st][tid.x]);
            s1[tid.y][tid.x] = ds_add(s1[tid.y][tid.x], s1[tid.y + st][tid.x]);
            s2[tid.y][tid.x] = ds_add(s2[tid.y][tid.x], s2[tid.y + st][tid.x]);
            s3[tid.y][tid.x] = ds_add(s3[tid.y][tid.x], s3[tid.y + st][tid.x]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid.y == 0u && q < quads) {
        float4 res;
        if (p.is_mean != 0u) {
            res = float4(ds_div_ulong(s0[0][tid.x], p.cols),
                         ds_div_ulong(s1[0][tid.x], p.cols),
                         ds_div_ulong(s2[0][tid.x], p.cols),
                         ds_div_ulong(s3[0][tid.x], p.cols));
        } else {
            res = float4(ds_to_float(s0[0][tid.x]),
                         ds_to_float(s1[0][tid.x]),
                         ds_to_float(s2[0][tid.x]),
                         ds_to_float(s3[0][tid.x]));
        }
        out[outer * quads + q] = res;
    }
}

// Coalesced scalar strided reduction (inner >= 16, arbitrary inner).
// Threadgroup = (32, 8, 1) = 256 threads.
kernel void reduce_strided_2d_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ReduceStridedParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup DS smem[8][32];
    ulong outer = ulong(tgid.y);
    ulong col = ulong(tgid.x) * 32ul + ulong(tid.x);
    if (outer >= p.outer) return;

    device const float *plane = x + outer * p.cols * p.inner;
    DS acc = {0.0f, 0.0f};
    if (col < p.inner) {
        for (ulong j = ulong(tid.y); j < p.cols; j += 8ul) {
            acc = ds_add_f(acc, plane[j * p.inner + col]);
        }
    }
    smem[tid.y][tid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && col < p.inner) {
        DS sum = smem[0][tid.x];
        for (uint k = 1u; k < 8u; ++k) sum = ds_add(sum, smem[k][tid.x]);
        out[outer * p.inner + col] =
            (p.is_mean != 0u) ? ds_div_ulong(sum, p.cols) : ds_to_float(sum);
    }
}

kernel void reduce_small_rows_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong row = ulong(gid);
    if (row >= spec.count) return;
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    ulong start = (inner == 1ul) ? (row * cols) : row_start(row, cols, inner);
    if (spec.op == OP_SUM || spec.op == OP_MEAN) {
        DS acc = {0.0f, 0.0f};
        for (ulong j = 0ul; j < cols; ++j) acc = ds_add_f(acc, x[start + j * inner]);
        out[row] = (spec.op == OP_MEAN) ? ds_div_ulong(acc, cols) : ds_to_float(acc);
    } else if (spec.op == OP_REDUCE_PROD) {
        DS acc = {1.0f, 0.0f};
        for (ulong j = 0ul; j < cols; ++j) acc = ds_mul_f(acc, x[start + j * inner]);
        out[row] = ds_to_float(acc);
    } else if (spec.op == OP_REDUCE_MAX) {
        float best = x[start];
        for (ulong j = 1ul; j < cols; ++j) best = heme_max_nan(best, x[start + j * inner]);
        out[row] = best;
    } else if (spec.op == OP_REDUCE_MIN) {
        float best = x[start];
        for (ulong j = 1ul; j < cols; ++j) best = heme_min_nan(best, x[start + j * inner]);
        out[row] = best;
    } else if (spec.op == OP_ARGMAX || spec.op == OP_ARGMIN) {
        bool is_max = (spec.op == OP_ARGMAX);
        float best_v = x[start];
        ulong best_i = 0ul;
        for (ulong j = 1ul; j < cols; ++j) {
            float v = x[start + j * inner];
            if (arg_better(v, j, best_v, best_i, is_max)) {
                best_v = v;
                best_i = j;
            }
        }
        store_i64_as_scalar((device uchar *)out, uint(spec.dtype), row, long(best_i));
    }
}

// Zero-barrier register-cached float4 log_softmax for inner==1, cols%4==0, cols<=256.
// Threadgroup = (32, 4, 1) -> 4 rows per threadgroup.
kernel void log_softmax_warp_kernel(
    device const float4 *x [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant NormParams &p [[buffer(2)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;

    float4 vals[2];
    float lmax = -INFINITY;
    bool has_val = false;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 v = x[rbase + q];
            vals[k] = v;
            float m0 = heme_max_nan(heme_max_nan(v.x, v.y), heme_max_nan(v.z, v.w));
            lmax = has_val ? heme_max_nan(lmax, m0) : m0;
            has_val = true;
        }
    }
    bool valid = false;
    float peak = simd_max_nan_valid(lmax, has_val, valid);

    DS lsum = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 v = vals[k] - peak;
            vals[k] = v;
            lsum = ds_add_f(lsum, exp(v.x));
            lsum = ds_add_f(lsum, exp(v.y));
            lsum = ds_add_f(lsum, exp(v.z));
            lsum = ds_add_f(lsum, exp(v.w));
        }
    }
    float shift = log(ds_to_float(simd_sum_ds(lsum)));
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            out[rbase + q] = vals[k] - shift;
        }
    }
}

// 2-barrier register-cached float4 log_softmax for inner==1, cols%4==0, 256<cols<=2048.
kernel void log_softmax_block_kernel(
    device const float4 *x [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant NormParams &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8];
    threadgroup uchar s_v[8];
    threadgroup DS s_w[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;

    float4 vals[2];
    float lmax = -INFINITY;
    bool has_val = false;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 v = x[rbase + q];
            vals[k] = v;
            float m0 = heme_max_nan(heme_max_nan(v.x, v.y), heme_max_nan(v.z, v.w));
            lmax = has_val ? heme_max_nan(lmax, m0) : m0;
            has_val = true;
        }
    }
    float peak = tg256_max_nan(lmax, has_val, simd_lane, simd_id, s_m, s_v);

    DS lsum = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 v = vals[k] - peak;
            vals[k] = v;
            lsum = ds_add_f(lsum, exp(v.x));
            lsum = ds_add_f(lsum, exp(v.y));
            lsum = ds_add_f(lsum, exp(v.z));
            lsum = ds_add_f(lsum, exp(v.w));
        }
    }
    float shift = log(ds_to_float(tg256_sum_ds(lsum, simd_lane, simd_id, s_w)));
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            out[rbase + q] = vals[k] - shift;
        }
    }
}

kernel void log_softmax_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8];
    threadgroup uchar s_v[8];
    threadgroup DS s_w[8];
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    ulong rows = spec.count / cols;
    ulong row = ulong(tgid);
    if (row >= rows) return;
    ulong start = (inner == 1ul) ? (row * cols) : row_start(row, cols, inner);

    float local_max = -INFINITY;
    bool has_val = false;
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        float v = x[start + j * inner];
        local_max = has_val ? heme_max_nan(local_max, v) : v;
        has_val = true;
    }
    float peak = tg256_max_nan(local_max, has_val, simd_lane, simd_id, s_m, s_v);

    DS local_sum = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        float v = x[start + j * inner];
        local_sum = ds_add_f(local_sum, exp(v - peak));
    }
    float shift = log(ds_to_float(tg256_sum_ds(local_sum, simd_lane, simd_id, s_w)));
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = start + j * inner;
        out[idx] = (x[idx] - peak) - shift;
    }
}

// Coalesced strided max/min reduction (inner >= 16, exact NaN propagation).
// p.is_mean != 0 -> MAX, == 0 -> MIN. Threadgroup = (32, 8, 1).
kernel void reduce_ext_strided_2d_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ReduceStridedParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[8][32];
    threadgroup uchar svalid[8][32];
    ulong outer = ulong(tgid.y);
    ulong col = ulong(tgid.x) * 32ul + ulong(tid.x);
    if (outer >= p.outer) return;

    bool is_max = (p.is_mean != 0u);
    device const float *plane = x + outer * p.cols * p.inner;
    float best = 0.0f;
    bool has_v = false;
    if (col < p.inner) {
        for (ulong j = ulong(tid.y); j < p.cols; j += 8ul) {
            float v = plane[j * p.inner + col];
            best = has_v ? (is_max ? heme_max_nan(best, v) : heme_min_nan(best, v)) : v;
            has_v = true;
        }
    }
    smem[tid.y][tid.x] = best;
    svalid[tid.y][tid.x] = uchar(has_v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && col < p.inner) {
        float rb = 0.0f;
        bool rh = false;
        for (uint k = 0u; k < 8u; ++k) {
            if (svalid[k][tid.x] != 0u) {
                float v = smem[k][tid.x];
                rb = rh ? (is_max ? heme_max_nan(rb, v) : heme_min_nan(rb, v)) : v;
                rh = true;
            }
        }
        out[outer * p.inner + col] = rb;
    }
}

kernel void reduce_ext_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_f[8];
    threadgroup DS s_d[8];
    threadgroup ulong s_i[8];
    threadgroup uchar s_v[8];

    ulong row = ulong(tgid);
    if (row >= spec.count) return;
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    ulong start = (inner == 1ul) ? (row * cols) : row_start(row, cols, inner);

    if (spec.op == OP_REDUCE_PROD) {
        DS acc = {1.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            acc = ds_mul_f(acc, x[start + j * inner]);
        }
        acc = simd_mul_ds(acc);
        if (simd_lane == 0u) s_d[simd_id] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            DS tot = s_d[0];
            for (uint w = 1u; w < 8u; ++w) tot = ds_mul(tot, s_d[w]);
            out[row] = ds_to_float(tot);
        }
    } else if (spec.op == OP_REDUCE_MAX || spec.op == OP_REDUCE_MIN) {
        bool is_max = (spec.op == OP_REDUCE_MAX);
        float best = 0.0f;
        bool has_val = false;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            float v = x[start + j * inner];
            if (!has_val) { best = v; has_val = true; }
            else best = is_max ? heme_max_nan(best, v) : heme_min_nan(best, v);
        }
        bool sv = false;
        best = is_max ? simd_max_nan_valid(best, has_val, sv)
                      : simd_min_nan_valid(best, has_val, sv);
        if (simd_lane == 0u) {
            s_f[simd_id] = best;
            s_v[simd_id] = sv ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float res = 0.0f;
            bool rv = false;
            for (uint w = 0u; w < 8u; ++w) {
                if (s_v[w] != 0u) {
                    if (!rv) { res = s_f[w]; rv = true; }
                    else res = is_max ? heme_max_nan(res, s_f[w]) : heme_min_nan(res, s_f[w]);
                }
            }
            out[row] = res;
        }
    } else if (spec.op == OP_ARGMAX || spec.op == OP_ARGMIN) {
        bool is_max = (spec.op == OP_ARGMAX);
        float best_v = 0.0f;
        ulong best_i = 0ul;
        uint has_u = 0u;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            float v = x[start + j * inner];
            if (has_u == 0u || arg_better(v, j, best_v, best_i, is_max)) {
                best_v = v;
                best_i = j;
                has_u = 1u;
            }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(best_v, off);
            uint2 ip = as_type<uint2>(best_i);
            ulong oi = as_type<ulong>(uint2(simd_shuffle_xor(ip.x, off), simd_shuffle_xor(ip.y, off)));
            uint oh = simd_shuffle_xor(has_u, off);
            if (oh != 0u && (has_u == 0u || arg_better(ov, oi, best_v, best_i, is_max))) {
                best_v = ov;
                best_i = oi;
                has_u = 1u;
            }
        }
        if (simd_lane == 0u) {
            s_f[simd_id] = best_v;
            s_i[simd_id] = best_i;
            s_v[simd_id] = uchar(has_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float rv = 0.0f;
            ulong ri = 0ul;
            bool rh = false;
            for (uint w = 0u; w < 8u; ++w) {
                if (s_v[w] != 0u && (!rh || arg_better(s_f[w], s_i[w], rv, ri, is_max))) {
                    rv = s_f[w];
                    ri = s_i[w];
                    rh = true;
                }
            }
            store_i64_as_scalar((device uchar *)out, uint(spec.dtype), row, long(ri));
        }
    }
}

// --- Indexing & Top-K Kernels ---

kernel void gather_axis_kernel(
    device const float *src [[buffer(0)]],
    device const float *index [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong src_axis = spec.left[0];
    ulong idx_axis = spec.cols;
    ulong k = i % inner;
    ulong o = (i / inner) / idx_axis;
    ulong idx = 0ul;
    if (decode_index(index[i], src_axis, idx)) {
        out[i] = src[(o * src_axis + idx) * inner + k];
    } else {
        out[i] = 0.0f;
    }
}

kernel void scatter_add_kernel(
    device const float *index [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device atomic_uint *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    constant CountParams &work [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= work.count) return;
    ulong inner = spec.inner;
    ulong dst_axis = spec.left[0];
    ulong idx_axis = spec.cols;
    ulong k = i % inner;
    ulong o = (i / inner) / idx_axis;
    ulong idx = 0ul;
    if (decode_index(index[i], dst_axis, idx)) {
        atomic_add_f32(&out[(o * dst_axis + idx) * inner + k], src[i]);
    }
}

kernel void index_select_kernel(
    device const float *src [[buffer(0)]],
    device const float *indices [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong src_axis = spec.left[0];
    ulong idx_n = spec.cols;
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % idx_n;
    ulong o = t / idx_n;
    ulong idx = 0ul;
    if (decode_index(indices[j], src_axis, idx)) {
        out[i] = src[(o * src_axis + idx) * inner + k];
    } else {
        out[i] = 0.0f;
    }
}

kernel void index_add_kernel(
    device const float *indices [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device atomic_uint *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    constant CountParams &work [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= work.count) return;
    ulong inner = spec.inner;
    ulong dst_axis = spec.left[0];
    ulong idx_n = spec.cols;
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % idx_n;
    ulong o = t / idx_n;
    ulong idx = 0ul;
    if (decode_index(indices[j], dst_axis, idx)) {
        atomic_add_f32(&out[(o * dst_axis + idx) * inner + k], src[i]);
    }
}

template <typename T>
kernel void topk_indices_kernel(
    device const uchar *x [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant TypedIntParams &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup T s_f[8];
    threadgroup ulong s_i[8];
    threadgroup uchar s_v[8];
    threadgroup T prev_v_shared;
    threadgroup ulong prev_i_shared;

    constant MetalSpec &spec = p.spec;
    ulong outer = spec.rows;
    ulong cols = spec.cols;
    ulong k_val = spec.left[0];
    ulong inner = spec.inner;
    ulong slices = outer * inner;
    ulong slice_id = ulong(tgid);
    if (slice_id >= slices) return;

    bool largest = (spec.flags != 0ul);
    ulong o = slice_id / inner;
    ulong m = slice_id % inner;
    ulong src_start = o * cols * inner + m;
    ulong dst_start = o * k_val * inner + m;

    for (ulong r = 0ul; r < k_val; ++r) {
        T best_v = T(0);
        ulong best_i = 0ul;
        uint has_u = 0u;
        T pv = (r > 0ul) ? prev_v_shared : T(0);
        ulong pi = (r > 0ul) ? prev_i_shared : 0ul;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            T v;
            load_topk(x, p, src_start + j * inner, largest, v);
            if (r > 0ul && !topk_better(pv, pi, v, j, largest)) continue;
            if (has_u == 0u || topk_better(v, j, best_v, best_i, largest)) {
                best_v = v;
                best_i = j;
                has_u = 1u;
            }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            T ov = shuffle_xor(best_v, off);
            ulong oi = shuffle_xor(best_i, off);
            uint oh = simd_shuffle_xor(has_u, off);
            if (oh != 0u && (has_u == 0u || topk_better(ov, oi, best_v, best_i, largest))) {
                best_v = ov;
                best_i = oi;
                has_u = 1u;
            }
        }
        if (simd_lane == 0u) {
            s_f[simd_id] = best_v;
            s_i[simd_id] = best_i;
            s_v[simd_id] = uchar(has_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            T rv = T(0);
            ulong ri = 0ul;
            bool rh = false;
            for (uint w = 0u; w < 8u; ++w) {
                if (s_v[w] != 0u && (!rh || topk_better(s_f[w], s_i[w], rv, ri, largest))) {
                    rv = s_f[w];
                    ri = s_i[w];
                    rh = true;
                }
            }
            prev_v_shared = rv;
            prev_i_shared = ri;
            store_i64_as_scalar(out, p.out_dtype, dst_start + r * inner, long(ri));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("topk_indices_kernel")]]
kernel decltype(topk_indices_kernel<float>) topk_indices_kernel<float>;
template [[host_name("topk_indices_typed_kernel")]]
kernel decltype(topk_indices_kernel<ulong>) topk_indices_kernel<ulong>;

// --- Apple Silicon Metal 3 simdgroup_matrix Tiled GEMM, Split-K & GEMV ---

inline float load_gemm_elem(device const uchar *buf, uint dt, uint round_mode, ulong idx) {
    float v = load_scalar_as_f32(buf, dt, idx);
    if (round_mode != 0u) v = apply_gemm_round(v, round_mode);
    return v;
}

#if HEME_HAS_SIMDGROUP_MATRIX

// Shared helper: cooperatively load 64x16 (or 16x64) tile into `dst` (stride 20 or 68).
// Uses function constants FC_* so compiler eliminates all non-taken dtype/transpose branches.
inline void load_tile_64x16_f32(
    device const uchar *mat, ulong batch_off,
    uint rows_total, uint cols_total,
    uint r_base, uint c_base,
    uint lid, uint dt, uint round_mode, bool aligned16_buf,
    threadgroup float *dst)
{
    // dst layout: [64][20], 128 threads x 8 elems = 1024 elems.
    uint r = lid >> 1;
    uint c0 = (lid & 1u) * 8u;
    uint gr = r_base + r;
    uint gc = c_base + c0;
    threadgroup float *out = dst + r * 20u + c0;

    if (gr < rows_total && gc + 8u <= cols_total) {
        ulong base_idx = batch_off + ulong(gr) * ulong(cols_total) + ulong(gc);
        if (dt == DTYPE_F32 && round_mode == 0u && aligned16_buf && ((cols_total & 3u) == 0u) && ((batch_off & 3ul) == 0ul)) {
            ulong q = base_idx >> 2;
            float4 v0 = ((device const float4 *)mat)[q];
            float4 v1 = ((device const float4 *)mat)[q + 1ul];
            out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
            out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
            return;
        }
        if (dt == DTYPE_F16 && round_mode <= 1u && aligned16_buf && ((cols_total & 3u) == 0u) && ((batch_off & 3ul) == 0ul)) {
            ulong q = base_idx >> 2;
            float4 v0 = float4(((device const half4 *)mat)[q]);
            float4 v1 = float4(((device const half4 *)mat)[q + 1ul]);
            out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
            out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
            return;
        }
        if (dt == DTYPE_BF16 && (round_mode == 0u || round_mode == 2u) && aligned16_buf && ((cols_total & 3u) == 0u) && ((batch_off & 3ul) == 0ul)) {
            ulong q = base_idx >> 2;
            ushort4 h0 = ((device const ushort4 *)mat)[q];
            ushort4 h1 = ((device const ushort4 *)mat)[q + 1ul];
            out[0] = bf16_to_f32(h0.x); out[1] = bf16_to_f32(h0.y);
            out[2] = bf16_to_f32(h0.z); out[3] = bf16_to_f32(h0.w);
            out[4] = bf16_to_f32(h1.x); out[5] = bf16_to_f32(h1.y);
            out[6] = bf16_to_f32(h1.z); out[7] = bf16_to_f32(h1.w);
            return;
        }
        for (uint u = 0u; u < 8u; ++u) {
            out[u] = load_gemm_elem(mat, dt, round_mode, base_idx + ulong(u));
        }
        return;
    }
    for (uint u = 0u; u < 8u; ++u) {
        if (gr < rows_total && gc + u < cols_total) {
            out[u] = load_gemm_elem(mat, dt, round_mode,
                                    batch_off + ulong(gr) * ulong(cols_total) + ulong(gc + u));
        } else {
            out[u] = 0.0f;
        }
    }
}

inline void load_tile_16x64_f32(
    device const uchar *mat, ulong batch_off,
    uint rows_total, uint cols_total,
    uint r_base, uint c_base,
    uint lid, uint dt, uint round_mode, bool aligned16_buf,
    threadgroup float *dst)
{
    // dst layout: [16][68], 128 threads x 8 elems = 1024 elems.
    uint r = lid >> 3;
    uint c0 = (lid & 7u) * 8u;
    uint gr = r_base + r;
    uint gc = c_base + c0;
    threadgroup float *out = dst + r * 68u + c0;

    if (gr < rows_total && gc + 8u <= cols_total) {
        ulong base_idx = batch_off + ulong(gr) * ulong(cols_total) + ulong(gc);
        if (dt == DTYPE_F32 && round_mode == 0u && aligned16_buf && ((cols_total & 3u) == 0u) && ((batch_off & 3ul) == 0ul)) {
            ulong q = base_idx >> 2;
            float4 v0 = ((device const float4 *)mat)[q];
            float4 v1 = ((device const float4 *)mat)[q + 1ul];
            out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
            out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
            return;
        }
        if (dt == DTYPE_F16 && round_mode <= 1u && aligned16_buf && ((cols_total & 3u) == 0u) && ((batch_off & 3ul) == 0ul)) {
            ulong q = base_idx >> 2;
            float4 v0 = float4(((device const half4 *)mat)[q]);
            float4 v1 = float4(((device const half4 *)mat)[q + 1ul]);
            out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
            out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
            return;
        }
        if (dt == DTYPE_BF16 && (round_mode == 0u || round_mode == 2u) && aligned16_buf && ((cols_total & 3u) == 0u) && ((batch_off & 3ul) == 0ul)) {
            ulong q = base_idx >> 2;
            ushort4 h0 = ((device const ushort4 *)mat)[q];
            ushort4 h1 = ((device const ushort4 *)mat)[q + 1ul];
            out[0] = bf16_to_f32(h0.x); out[1] = bf16_to_f32(h0.y);
            out[2] = bf16_to_f32(h0.z); out[3] = bf16_to_f32(h0.w);
            out[4] = bf16_to_f32(h1.x); out[5] = bf16_to_f32(h1.y);
            out[6] = bf16_to_f32(h1.z); out[7] = bf16_to_f32(h1.w);
            return;
        }
        for (uint u = 0u; u < 8u; ++u) {
            out[u] = load_gemm_elem(mat, dt, round_mode, base_idx + ulong(u));
        }
        return;
    }
    for (uint u = 0u; u < 8u; ++u) {
        if (gr < rows_total && gc + u < cols_total) {
            out[u] = load_gemm_elem(mat, dt, round_mode,
                                    batch_off + ulong(gr) * ulong(cols_total) + ulong(gc + u));
        } else {
            out[u] = 0.0f;
        }
    }
}

// 64x64x16 simdgroup_float8x8 tiled GEMM with hardware transpose_matrix, batched support,
// native F32/F16/BF16/FP8 inputs & outputs, and fused Bias + ReLU/GELU/SiLU epilogues.
// Threadgroup = (32, 4, 1) = 128 threads (2x2 simdgroups, each 32x32 = 4x4 of 8x8 tiles).
kernel void gemm_sg_64_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *C [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[4096]; // 16 KB: sA (1280) + sB (1280) in K-loop; sC (64x64) in epilogue
    threadgroup float *sA = smem;
    threadgroup float *sB = smem + 1280u;

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    uint m_base = tgid.y * 64u;
    uint n_base = tgid.x * 64u;
    uint batch = tgid.z;
    if (m_base >= p.M || n_base >= p.N || batch >= p.batches) return;

    ulong a_batch = ulong(batch) * p.stride_a;
    ulong b_batch = ulong(batch) * p.stride_b;
    ulong c_batch = ulong(batch) * p.stride_c;
    bool a_al16 = (p.flags & 4u) != 0u;
    bool b_al16 = (p.flags & 8u) != 0u;
    bool c_al16 = (p.flags & 16u) != 0u;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k_base = 0u; k_base < p.K; k_base += 16u) {
        if (!FC_TRANS_A) {
            load_tile_64x16_f32(A, a_batch, p.M, p.K, m_base, k_base, lid, FC_A_DT, FC_ROUND, a_al16, sA);
        } else {
            load_tile_16x64_f32(A, a_batch, p.K, p.M, k_base, m_base, lid, FC_A_DT, FC_ROUND, a_al16, sA);
        }
        if (!FC_TRANS_B) {
            load_tile_16x64_f32(B, b_batch, p.K, p.N, k_base, n_base, lid, FC_B_DT, FC_ROUND, b_al16, sB);
        } else {
            load_tile_64x16_f32(B, b_batch, p.N, p.K, n_base, k_base, lid, FC_B_DT, FC_ROUND, b_al16, sB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 fragA[4];
            simdgroup_float8x8 fragB[4];
            for (uint i = 0u; i < 4u; ++i) {
                uint m_off = sg_m * 32u + i * 8u;
                if (!FC_TRANS_A) {
                    simdgroup_load(fragA[i], sA + m_off * 20u + kk, 20ul, ulong2(0ul, 0ul), false);
                } else {
                    simdgroup_load(fragA[i], sA + kk * 68u + m_off, 68ul, ulong2(0ul, 0ul), true);
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint n_off = sg_n * 32u + j * 8u;
                if (!FC_TRANS_B) {
                    simdgroup_load(fragB[j], sB + kk * 68u + n_off, 68ul, ulong2(0ul, 0ul), false);
                } else {
                    simdgroup_load(fragB[j], sB + n_off * 20u + kk, 20ul, ulong2(0ul, 0ul), true);
                }
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct global store fast path for interior F32 tiles with no epilogue.
    if (FC_EPI == EPI_NONE && FC_OUT_DT == DTYPE_F32 &&
        (m_base + 64u <= p.M) && (n_base + 64u <= p.N)) {
        device float *c_base = ((device float *)C) + c_batch;
        for (uint i = 0u; i < 4u; ++i) {
            uint mr = m_base + sg_m * 32u + i * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                uint nc = n_base + sg_n * 32u + j * 8u;
                simdgroup_store(acc[i][j], c_base + ulong(mr) * ulong(p.N) + ulong(nc), ulong(p.N));
            }
        }
        return;
    }

    // Epilogue / edge / typed output via 64x64 smem reuse.
    for (uint i = 0u; i < 4u; ++i) {
        uint mr = sg_m * 32u + i * 8u;
        for (uint j = 0u; j < 4u; ++j) {
            uint nc = sg_n * 32u + j * 8u;
            simdgroup_store(acc[i][j], smem + mr * 64u + nc, 64ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col4 = (lid & 15u) * 4u;
    uint row0 = lid >> 4;
    uint gn0 = n_base + col4;
    bool has_bias = (FC_EPI >= EPI_BIAS && FC_EPI <= EPI_SILU_BIAS);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (has_bias) {
        if (gn0 < p.N)      b0 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0));
        if (gn0 + 1u < p.N) b1 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 1u));
        if (gn0 + 2u < p.N) b2 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 2u));
        if (gn0 + 3u < p.N) b3 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 3u));
    }
    bool vec4_out = c_al16 && (gn0 + 4u <= p.N) && ((p.N & 3u) == 0u) && ((c_batch & 3ul) == 0ul) &&
                    (FC_OUT_DT == DTYPE_F32 || FC_OUT_DT == DTYPE_F16 || FC_OUT_DT == DTYPE_BF16);

    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = row0 + rr * 8u;
        uint gm = m_base + mr;
        if (gm >= p.M) continue;
        uint s_off = mr * 64u + col4;
        float v0 = apply_epi_act(FC_EPI, smem[s_off + 0u] + b0);
        float v1 = apply_epi_act(FC_EPI, smem[s_off + 1u] + b1);
        float v2 = apply_epi_act(FC_EPI, smem[s_off + 2u] + b2);
        float v3 = apply_epi_act(FC_EPI, smem[s_off + 3u] + b3);
        ulong out_idx = c_batch + ulong(gm) * ulong(p.N) + ulong(gn0);
        if (vec4_out) {
            store_f4_typed(C, FC_OUT_DT, out_idx >> 2, float4(v0, v1, v2, v3));
        } else {
            if (gn0 < p.N)      store_f32_as_scalar(C, FC_OUT_DT, out_idx, v0);
            if (gn0 + 1u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 1ul, v1);
            if (gn0 + 2u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 2ul, v2);
            if (gn0 + 3u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 3ul, v3);
        }
    }
}

// 32x32x16 simdgroup_float8x8 tiled GEMM (high occupancy for small/medium/batched matrices).
// Threadgroup = (32, 4, 1) = 128 threads (2x2 simdgroups, each 16x16 = 2x2 of 8x8 tiles).
kernel void gemm_sg_32_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *C [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[1280]; // sA (32x20=640 or 16x36=576) + sB (640); epilogue sC (32x32=1024)
    threadgroup float *sA = smem;
    threadgroup float *sB = smem + 640u;

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    uint m_base = tgid.y * 32u;
    uint n_base = tgid.x * 32u;
    uint batch = tgid.z;
    if (m_base >= p.M || n_base >= p.N || batch >= p.batches) return;

    ulong a_batch = ulong(batch) * p.stride_a;
    ulong b_batch = ulong(batch) * p.stride_b;
    ulong c_batch = ulong(batch) * p.stride_c;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.K; k_base += 16u) {
        // 32x16 = 512 elements -> 4 elements per thread.
        if (!FC_TRANS_A) {
            uint r = lid >> 2;
            uint c0 = (lid & 3u) * 4u;
            uint gr = m_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = k_base + c0 + u;
                sA[r * 20u + c0 + u] = (gr < p.M && gc < p.K)
                    ? load_gemm_elem(A, FC_A_DT, FC_ROUND, a_batch + ulong(gr) * ulong(p.K) + ulong(gc))
                    : 0.0f;
            }
        } else {
            uint r = lid >> 3;
            uint c0 = (lid & 7u) * 4u;
            uint gr = k_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = m_base + c0 + u;
                sA[r * 36u + c0 + u] = (gr < p.K && gc < p.M)
                    ? load_gemm_elem(A, FC_A_DT, FC_ROUND, a_batch + ulong(gr) * ulong(p.M) + ulong(gc))
                    : 0.0f;
            }
        }
        if (!FC_TRANS_B) {
            uint r = lid >> 3;
            uint c0 = (lid & 7u) * 4u;
            uint gr = k_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = n_base + c0 + u;
                sB[r * 36u + c0 + u] = (gr < p.K && gc < p.N)
                    ? load_gemm_elem(B, FC_B_DT, FC_ROUND, b_batch + ulong(gr) * ulong(p.N) + ulong(gc))
                    : 0.0f;
            }
        } else {
            uint r = lid >> 2;
            uint c0 = (lid & 3u) * 4u;
            uint gr = n_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = k_base + c0 + u;
                sB[r * 20u + c0 + u] = (gr < p.N && gc < p.K)
                    ? load_gemm_elem(B, FC_B_DT, FC_ROUND, b_batch + ulong(gr) * ulong(p.K) + ulong(gc))
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 fragA[2], fragB[2];
            for (uint i = 0u; i < 2u; ++i) {
                uint m_off = sg_m * 16u + i * 8u;
                if (!FC_TRANS_A) simdgroup_load(fragA[i], sA + m_off * 20u + kk, 20ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragA[i], sA + kk * 36u + m_off, 36ul, ulong2(0ul, 0ul), true);
            }
            for (uint j = 0u; j < 2u; ++j) {
                uint n_off = sg_n * 16u + j * 8u;
                if (!FC_TRANS_B) simdgroup_load(fragB[j], sB + kk * 36u + n_off, 36ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragB[j], sB + n_off * 20u + kk, 20ul, ulong2(0ul, 0ul), true);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FC_EPI == EPI_NONE && FC_OUT_DT == DTYPE_F32 &&
        (m_base + 32u <= p.M) && (n_base + 32u <= p.N)) {
        device float *c_base = ((device float *)C) + c_batch;
        for (uint i = 0u; i < 2u; ++i) {
            uint mr = m_base + sg_m * 16u + i * 8u;
            for (uint j = 0u; j < 2u; ++j) {
                uint nc = n_base + sg_n * 16u + j * 8u;
                simdgroup_store(acc[i][j], c_base + ulong(mr) * ulong(p.N) + ulong(nc), ulong(p.N));
            }
        }
        return;
    }

    for (uint i = 0u; i < 2u; ++i) {
        uint mr = sg_m * 16u + i * 8u;
        for (uint j = 0u; j < 2u; ++j) {
            uint nc = sg_n * 16u + j * 8u;
            simdgroup_store(acc[i][j], smem + mr * 32u + nc, 32ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool has_bias = (FC_EPI >= EPI_BIAS && FC_EPI <= EPI_SILU_BIAS);
    uint c_local = lid & 31u;
    uint gn = n_base + c_local;
    float bv = (has_bias && gn < p.N) ? load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn)) : 0.0f;
    uint r0 = lid >> 5;
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = r0 + rr * 4u;
        uint gm = m_base + mr;
        if (gm < p.M && gn < p.N) {
            float v = apply_epi_act(FC_EPI, smem[mr * 32u + c_local] + bv);
            store_f32_as_scalar(C, FC_OUT_DT, c_batch + ulong(gm) * ulong(p.N) + ulong(gn), v);
        }
    }
}

inline void load_tile_h16(
    device const uchar *mat, ulong b_off, uint rows_t, uint cols_t,
    uint rb, uint cb, uint r, uint c0, uint stride_s, uint dt, bool aligned16_buf,
    threadgroup half *dst)
{
    uint gr = rb + r;
    uint gc = cb + c0;
    threadgroup half *out = dst + r * stride_s + c0;
    if (gr < rows_t && gc + 16u <= cols_t && aligned16_buf &&
        ((cols_t & 3u) == 0u) && ((b_off & 3ul) == 0ul)) {
        if (dt == DTYPE_F16) {
            ulong q = (b_off + ulong(gr) * ulong(cols_t) + ulong(gc)) >> 2;
            device const half4 *mh = (device const half4 *)mat;
            half4 h0 = mh[q + 0ul], h1 = mh[q + 1ul], h2 = mh[q + 2ul], h3 = mh[q + 3ul];
            out[0]  = h0.x; out[1]  = h0.y; out[2]  = h0.z; out[3]  = h0.w;
            out[4]  = h1.x; out[5]  = h1.y; out[6]  = h1.z; out[7]  = h1.w;
            out[8]  = h2.x; out[9]  = h2.y; out[10] = h2.z; out[11] = h2.w;
            out[12] = h3.x; out[13] = h3.y; out[14] = h3.z; out[15] = h3.w;
            return;
        }
        if (dt == DTYPE_F32) {
            ulong q = (b_off + ulong(gr) * ulong(cols_t) + ulong(gc)) >> 2;
            device const float4 *mf = (device const float4 *)mat;
            half4 h0 = half4(mf[q + 0ul]), h1 = half4(mf[q + 1ul]);
            half4 h2 = half4(mf[q + 2ul]), h3 = half4(mf[q + 3ul]);
            out[0]  = h0.x; out[1]  = h0.y; out[2]  = h0.z; out[3]  = h0.w;
            out[4]  = h1.x; out[5]  = h1.y; out[6]  = h1.z; out[7]  = h1.w;
            out[8]  = h2.x; out[9]  = h2.y; out[10] = h2.z; out[11] = h2.w;
            out[12] = h3.x; out[13] = h3.y; out[14] = h3.z; out[15] = h3.w;
            return;
        }
    }
    for (uint u = 0u; u < 16u; ++u) {
        if (gr < rows_t && gc + u < cols_t) {
            ulong idx = b_off + ulong(gr) * ulong(cols_t) + ulong(gc + u);
            out[u] = (dt == DTYPE_F16) ? ((device const half *)mat)[idx]
                                       : half(load_scalar_as_f32(mat, dt, idx));
        } else {
            out[u] = half(0.0f);
        }
    }
}

// Native FP16 64x64x32 simdgroup_half8x8 -> FP32 accumulate GEMM (2x FP16 throughput + fused epilogues).
kernel void gemm_sg_f16_64_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *C [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[4096]; // 16 KB = 8192 halfs: sA_h (2560) + sB_h (2560) in K-loop; sC_f (4096) in epilogue
    threadgroup half *sA = (threadgroup half *)smem;
    threadgroup half *sB = sA + 2560u;

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    uint m_base = tgid.y * 64u;
    uint n_base = tgid.x * 64u;
    uint batch = tgid.z;
    if (m_base >= p.M || n_base >= p.N || batch >= p.batches) return;

    ulong a_batch = ulong(batch) * p.stride_a;
    ulong b_batch = ulong(batch) * p.stride_b;
    ulong c_batch = ulong(batch) * p.stride_c;
    bool a_al16 = (p.flags & 4u) != 0u;
    bool b_al16 = (p.flags & 8u) != 0u;
    bool c_al16 = (p.flags & 16u) != 0u;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k_base = 0u; k_base < p.K; k_base += 32u) {
        if (!FC_TRANS_A) {
            // 64x32 -> stride 40 halfs (2560 halfs), 128 threads x 16 elems.
            load_tile_h16(A, a_batch, p.M, p.K, m_base, k_base, lid >> 1, (lid & 1u) * 16u, 40u, FC_A_DT, a_al16, sA);
        } else {
            // 32x64 -> stride 72 halfs (2304 halfs), 128 threads x 16 elems.
            load_tile_h16(A, a_batch, p.K, p.M, k_base, m_base, lid >> 2, (lid & 3u) * 16u, 72u, FC_A_DT, a_al16, sA);
        }
        if (!FC_TRANS_B) {
            load_tile_h16(B, b_batch, p.K, p.N, k_base, n_base, lid >> 2, (lid & 3u) * 16u, 72u, FC_B_DT, b_al16, sB);
        } else {
            load_tile_h16(B, b_batch, p.N, p.K, n_base, k_base, lid >> 1, (lid & 1u) * 16u, 40u, FC_B_DT, b_al16, sB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 fragA[4];
            simdgroup_half8x8 fragB[4];
            for (uint i = 0u; i < 4u; ++i) {
                uint m_off = sg_m * 32u + i * 8u;
                if (!FC_TRANS_A) simdgroup_load(fragA[i], sA + m_off * 40u + kk, 40ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragA[i], sA + kk * 72u + m_off, 72ul, ulong2(0ul, 0ul), true);
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint n_off = sg_n * 32u + j * 8u;
                if (!FC_TRANS_B) simdgroup_load(fragB[j], sB + kk * 72u + n_off, 72ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragB[j], sB + n_off * 40u + kk, 40ul, ulong2(0ul, 0ul), true);
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FC_EPI == EPI_NONE && FC_OUT_DT == DTYPE_F32 &&
        (m_base + 64u <= p.M) && (n_base + 64u <= p.N)) {
        device float *c_base = ((device float *)C) + c_batch;
        for (uint i = 0u; i < 4u; ++i) {
            uint mr = m_base + sg_m * 32u + i * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                uint nc = n_base + sg_n * 32u + j * 8u;
                simdgroup_store(acc[i][j], c_base + ulong(mr) * ulong(p.N) + ulong(nc), ulong(p.N));
            }
        }
        return;
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint mr = sg_m * 32u + i * 8u;
        for (uint j = 0u; j < 4u; ++j) {
            uint nc = sg_n * 32u + j * 8u;
            simdgroup_store(acc[i][j], smem + mr * 64u + nc, 64ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col4 = (lid & 15u) * 4u;
    uint row0 = lid >> 4;
    uint gn0 = n_base + col4;
    bool has_bias = (FC_EPI >= EPI_BIAS && FC_EPI <= EPI_SILU_BIAS);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (has_bias) {
        if (gn0 < p.N)      b0 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0));
        if (gn0 + 1u < p.N) b1 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 1u));
        if (gn0 + 2u < p.N) b2 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 2u));
        if (gn0 + 3u < p.N) b3 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 3u));
    }
    bool vec4_out = c_al16 && (gn0 + 4u <= p.N) && ((p.N & 3u) == 0u) && ((c_batch & 3ul) == 0ul) &&
                    (FC_OUT_DT == DTYPE_F32 || FC_OUT_DT == DTYPE_F16 || FC_OUT_DT == DTYPE_BF16);

    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = row0 + rr * 8u;
        uint gm = m_base + mr;
        if (gm >= p.M) continue;
        uint s_off = mr * 64u + col4;
        float v0 = apply_epi_act(FC_EPI, smem[s_off + 0u] + b0);
        float v1 = apply_epi_act(FC_EPI, smem[s_off + 1u] + b1);
        float v2 = apply_epi_act(FC_EPI, smem[s_off + 2u] + b2);
        float v3 = apply_epi_act(FC_EPI, smem[s_off + 3u] + b3);
        ulong out_idx = c_batch + ulong(gm) * ulong(p.N) + ulong(gn0);
        if (vec4_out) {
            store_f4_typed(C, FC_OUT_DT, out_idx >> 2, float4(v0, v1, v2, v3));
        } else {
            if (gn0 < p.N)      store_f32_as_scalar(C, FC_OUT_DT, out_idx, v0);
            if (gn0 + 1u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 1ul, v1);
            if (gn0 + 2u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 2ul, v2);
            if (gn0 + 3u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 3ul, v3);
        }
    }
}

// Native BF16 64x64x32 simdgroup_matrix GEMM (Metal 3.1+ hardware `bfloat` simdgroup_matrix<bfloat,8,8>
// with automatic in-register BF16->float fallback on Metal 3.0; zero full-buffer FP32 staging).
kernel void gemm_sg_bf16_64_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *C [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint m_base = tgid.y * 64u;
    uint n_base = tgid.x * 64u;
    uint batch = tgid.z;
    if (m_base >= p.M || n_base >= p.N || batch >= p.batches) return;

    ulong a_batch = ulong(batch) * p.stride_a;
    ulong b_batch = ulong(batch) * p.stride_b;
    ulong c_batch = ulong(batch) * p.stride_c;
    bool c_al16 = (p.flags & 16u) != 0u;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    threadgroup float smem[4096];
    threadgroup bfloat *sA = (threadgroup bfloat *)smem;
    threadgroup bfloat *sB = sA + 2560u;

    for (uint k_base = 0u; k_base < p.K; k_base += 32u) {
        if (!FC_TRANS_A) {
            uint lr = lid >> 1, lc = (lid & 1u) * 16u;
            uint gr = m_base + lr, gc = k_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                bfloat v = bfloat(0.0f);
                if (gr < p.M && gc + u < p.K) {
                    ulong idx = a_batch + ulong(gr) * ulong(p.K) + ulong(gc + u);
                    v = (FC_A_DT == DTYPE_BF16) ? ((device const bfloat *)A)[idx]
                                                : bfloat(load_scalar_as_f32(A, FC_A_DT, idx));
                }
                sA[lr * 40u + lc + u] = v;
            }
        } else {
            uint lr = lid >> 2, lc = (lid & 3u) * 16u;
            uint gr = k_base + lr, gc = m_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                bfloat v = bfloat(0.0f);
                if (gr < p.K && gc + u < p.M) {
                    ulong idx = a_batch + ulong(gr) * ulong(p.M) + ulong(gc + u);
                    v = (FC_A_DT == DTYPE_BF16) ? ((device const bfloat *)A)[idx]
                                                : bfloat(load_scalar_as_f32(A, FC_A_DT, idx));
                }
                sA[lr * 72u + lc + u] = v;
            }
        }
        if (!FC_TRANS_B) {
            uint lr = lid >> 2, lc = (lid & 3u) * 16u;
            uint gr = k_base + lr, gc = n_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                bfloat v = bfloat(0.0f);
                if (gr < p.K && gc + u < p.N) {
                    ulong idx = b_batch + ulong(gr) * ulong(p.N) + ulong(gc + u);
                    v = (FC_B_DT == DTYPE_BF16) ? ((device const bfloat *)B)[idx]
                                                : bfloat(load_scalar_as_f32(B, FC_B_DT, idx));
                }
                sB[lr * 72u + lc + u] = v;
            }
        } else {
            uint lr = lid >> 1, lc = (lid & 1u) * 16u;
            uint gr = n_base + lr, gc = k_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                bfloat v = bfloat(0.0f);
                if (gr < p.N && gc + u < p.K) {
                    ulong idx = b_batch + ulong(gr) * ulong(p.K) + ulong(gc + u);
                    v = (FC_B_DT == DTYPE_BF16) ? ((device const bfloat *)B)[idx]
                                                : bfloat(load_scalar_as_f32(B, FC_B_DT, idx));
                }
                sB[lr * 40u + lc + u] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> fragA[4];
            simdgroup_matrix<bfloat, 8, 8> fragB[4];
            for (uint i = 0u; i < 4u; ++i) {
                uint m_off = sg_m * 32u + i * 8u;
                if (!FC_TRANS_A) simdgroup_load(fragA[i], sA + m_off * 40u + kk, 40ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragA[i], sA + kk * 72u + m_off, 72ul, ulong2(0ul, 0ul), true);
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint n_off = sg_n * 32u + j * 8u;
                if (!FC_TRANS_B) simdgroup_load(fragB[j], sB + kk * 72u + n_off, 72ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragB[j], sB + n_off * 40u + kk, 40ul, ulong2(0ul, 0ul), true);
            }
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup float smem[4096];
    threadgroup float *sA = smem;          // 64x16 stride 20 = 1280 floats (or 16x64 stride 68 = 1088)
    threadgroup float *sB = smem + 1280u;  // 16x64 stride 68 = 1088 floats (or 64x16 stride 20 = 1280)

    for (uint k_base = 0u; k_base < p.K; k_base += 16u) {
        for (uint idx = lid; idx < 64u * 16u; idx += 128u) {
            if (!FC_TRANS_A) {
                uint r = idx >> 4, c = idx & 15u;
                uint gr = m_base + r, gc = k_base + c;
                float v = (gr < p.M && gc < p.K)
                    ? load_scalar_as_f32(A, FC_A_DT, a_batch + ulong(gr) * ulong(p.K) + ulong(gc))
                    : 0.0f;
                sA[r * 20u + c] = bf16_to_f32(f32_to_bf16_rne(v));
            } else {
                uint r = idx >> 6, c = idx & 63u;
                uint gr = k_base + r, gc = m_base + c;
                float v = (gr < p.K && gc < p.M)
                    ? load_scalar_as_f32(A, FC_A_DT, a_batch + ulong(gr) * ulong(p.M) + ulong(gc))
                    : 0.0f;
                sA[r * 68u + c] = bf16_to_f32(f32_to_bf16_rne(v));
            }
            if (!FC_TRANS_B) {
                uint r = idx >> 6, c = idx & 63u;
                uint gr = k_base + r, gc = n_base + c;
                float v = (gr < p.K && gc < p.N)
                    ? load_scalar_as_f32(B, FC_B_DT, b_batch + ulong(gr) * ulong(p.N) + ulong(gc))
                    : 0.0f;
                sB[r * 68u + c] = bf16_to_f32(f32_to_bf16_rne(v));
            } else {
                uint r = idx >> 4, c = idx & 15u;
                uint gr = n_base + r, gc = k_base + c;
                float v = (gr < p.N && gc < p.K)
                    ? load_scalar_as_f32(B, FC_B_DT, b_batch + ulong(gr) * ulong(p.K) + ulong(gc))
                    : 0.0f;
                sB[r * 20u + c] = bf16_to_f32(f32_to_bf16_rne(v));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 fragA[4], fragB[4];
            for (uint i = 0u; i < 4u; ++i) {
                uint m_off = sg_m * 32u + i * 8u;
                if (!FC_TRANS_A) simdgroup_load(fragA[i], sA + m_off * 20u + kk, 20ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragA[i], sA + kk * 68u + m_off, 68ul, ulong2(0ul, 0ul), true);
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint n_off = sg_n * 32u + j * 8u;
                if (!FC_TRANS_B) simdgroup_load(fragB[j], sB + kk * 68u + n_off, 68ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragB[j], sB + n_off * 20u + kk, 20ul, ulong2(0ul, 0ul), true);
            }
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    for (uint i = 0u; i < 4u; ++i) {
        uint mr = sg_m * 32u + i * 8u;
        for (uint j = 0u; j < 4u; ++j) {
            uint nc = sg_n * 32u + j * 8u;
            simdgroup_store(acc[i][j], smem + mr * 64u + nc, 64ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col4 = (lid & 15u) * 4u;
    uint row0 = lid >> 4;
    uint gn0 = n_base + col4;
    bool has_bias = (FC_EPI >= EPI_BIAS && FC_EPI <= EPI_SILU_BIAS);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (has_bias) {
        if (gn0 < p.N)      b0 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0));
        if (gn0 + 1u < p.N) b1 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 1u));
        if (gn0 + 2u < p.N) b2 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 2u));
        if (gn0 + 3u < p.N) b3 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 3u));
    }
    bool vec4_out = c_al16 && (gn0 + 4u <= p.N) && ((p.N & 3u) == 0u) && ((c_batch & 3ul) == 0ul) &&
                    (FC_OUT_DT == DTYPE_F32 || FC_OUT_DT == DTYPE_F16 || FC_OUT_DT == DTYPE_BF16);
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = row0 + rr * 8u;
        uint gm = m_base + mr;
        if (gm >= p.M) continue;
        uint s_off = mr * 64u + col4;
        float v0 = apply_epi_act(FC_EPI, smem[s_off + 0u] + b0);
        float v1 = apply_epi_act(FC_EPI, smem[s_off + 1u] + b1);
        float v2 = apply_epi_act(FC_EPI, smem[s_off + 2u] + b2);
        float v3 = apply_epi_act(FC_EPI, smem[s_off + 3u] + b3);
        ulong out_idx = c_batch + ulong(gm) * ulong(p.N) + ulong(gn0);
        if (vec4_out) {
            store_f4_typed(C, FC_OUT_DT, out_idx >> 2, float4(v0, v1, v2, v3));
        } else {
            if (gn0 < p.N)      store_f32_as_scalar(C, FC_OUT_DT, out_idx, v0);
            if (gn0 + 1u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 1ul, v1);
            if (gn0 + 2u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 2ul, v2);
            if (gn0 + 3u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 3ul, v3);
        }
    }
}

// Direct FP8 (E4M3/E5M2) dequant-in-register 64x64x32 simdgroup_half8x8 -> FP32 accumulate GEMM.
// Dequantizes FP8 operands directly in registers into shared `half` tiles (zero full-buffer FP32 cast!).
inline half load_fp8_as_half(device const uchar *buf, uint dt, ulong idx, uint round_mode) {
    float v = load_scalar_as_f32(buf, dt, idx);
    if (round_mode == 3u && dt != DTYPE_F8_E4M3) v = f8_e4m3_to_f32(f32_to_f8_e4m3_rne(v));
    else if (round_mode == 4u && dt != DTYPE_F8_E5M2) v = f8_e5m2_to_f32(f32_to_f8_e5m2_rne(v));
    return half(v);
}

kernel void gemm_sg_fp8_64_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *C [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[4096];
    threadgroup half *sA = (threadgroup half *)smem;
    threadgroup half *sB = sA + 2560u;

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    uint m_base = tgid.y * 64u;
    uint n_base = tgid.x * 64u;
    uint batch = tgid.z;
    if (m_base >= p.M || n_base >= p.N || batch >= p.batches) return;

    ulong a_batch = ulong(batch) * p.stride_a;
    ulong b_batch = ulong(batch) * p.stride_b;
    ulong c_batch = ulong(batch) * p.stride_c;
    bool c_al16 = (p.flags & 16u) != 0u;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.K; k_base += 32u) {
        if (!FC_TRANS_A) {
            uint lr = lid >> 1, lc = (lid & 1u) * 16u;
            uint gr = m_base + lr, gc = k_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                sA[lr * 40u + lc + u] = (gr < p.M && gc + u < p.K)
                    ? load_fp8_as_half(A, FC_A_DT, a_batch + ulong(gr) * ulong(p.K) + ulong(gc + u), FC_ROUND)
                    : half(0.0f);
            }
        } else {
            uint lr = lid >> 2, lc = (lid & 3u) * 16u;
            uint gr = k_base + lr, gc = m_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                sA[lr * 72u + lc + u] = (gr < p.K && gc + u < p.M)
                    ? load_fp8_as_half(A, FC_A_DT, a_batch + ulong(gr) * ulong(p.M) + ulong(gc + u), FC_ROUND)
                    : half(0.0f);
            }
        }
        if (!FC_TRANS_B) {
            uint lr = lid >> 2, lc = (lid & 3u) * 16u;
            uint gr = k_base + lr, gc = n_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                sB[lr * 72u + lc + u] = (gr < p.K && gc + u < p.N)
                    ? load_fp8_as_half(B, FC_B_DT, b_batch + ulong(gr) * ulong(p.N) + ulong(gc + u), FC_ROUND)
                    : half(0.0f);
            }
        } else {
            uint lr = lid >> 1, lc = (lid & 1u) * 16u;
            uint gr = n_base + lr, gc = k_base + lc;
            for (uint u = 0u; u < 16u; ++u) {
                sB[lr * 40u + lc + u] = (gr < p.N && gc + u < p.K)
                    ? load_fp8_as_half(B, FC_B_DT, b_batch + ulong(gr) * ulong(p.K) + ulong(gc + u), FC_ROUND)
                    : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 fragA[4], fragB[4];
            for (uint i = 0u; i < 4u; ++i) {
                uint m_off = sg_m * 32u + i * 8u;
                if (!FC_TRANS_A) simdgroup_load(fragA[i], sA + m_off * 40u + kk, 40ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragA[i], sA + kk * 72u + m_off, 72ul, ulong2(0ul, 0ul), true);
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint n_off = sg_n * 32u + j * 8u;
                if (!FC_TRANS_B) simdgroup_load(fragB[j], sB + kk * 72u + n_off, 72ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragB[j], sB + n_off * 40u + kk, 40ul, ulong2(0ul, 0ul), true);
            }
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint mr = sg_m * 32u + i * 8u;
        for (uint j = 0u; j < 4u; ++j) {
            uint nc = sg_n * 32u + j * 8u;
            simdgroup_store(acc[i][j], smem + mr * 64u + nc, 64ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col4 = (lid & 15u) * 4u;
    uint row0 = lid >> 4;
    uint gn0 = n_base + col4;
    bool has_bias = (FC_EPI >= EPI_BIAS && FC_EPI <= EPI_SILU_BIAS);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (has_bias) {
        if (gn0 < p.N)      b0 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0));
        if (gn0 + 1u < p.N) b1 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 1u));
        if (gn0 + 2u < p.N) b2 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 2u));
        if (gn0 + 3u < p.N) b3 = load_scalar_as_f32(bias, FC_OUT_DT, ulong(gn0 + 3u));
    }
    bool vec4_out = c_al16 && (gn0 + 4u <= p.N) && ((p.N & 3u) == 0u) && ((c_batch & 3ul) == 0ul) &&
                    (FC_OUT_DT == DTYPE_F32 || FC_OUT_DT == DTYPE_F16 || FC_OUT_DT == DTYPE_BF16);
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = row0 + rr * 8u;
        uint gm = m_base + mr;
        if (gm >= p.M) continue;
        uint s_off = mr * 64u + col4;
        float v0 = apply_epi_act(FC_EPI, smem[s_off + 0u] + b0);
        float v1 = apply_epi_act(FC_EPI, smem[s_off + 1u] + b1);
        float v2 = apply_epi_act(FC_EPI, smem[s_off + 2u] + b2);
        float v3 = apply_epi_act(FC_EPI, smem[s_off + 3u] + b3);
        ulong out_idx = c_batch + ulong(gm) * ulong(p.N) + ulong(gn0);
        if (vec4_out) {
            store_f4_typed(C, FC_OUT_DT, out_idx >> 2, float4(v0, v1, v2, v3));
        } else {
            if (gn0 < p.N)      store_f32_as_scalar(C, FC_OUT_DT, out_idx, v0);
            if (gn0 + 1u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 1ul, v1);
            if (gn0 + 2u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 2ul, v2);
            if (gn0 + 3u < p.N) store_f32_as_scalar(C, FC_OUT_DT, out_idx + 3ul, v3);
        }
    }
}

// Split-K 32x32x16 simdgroup_float8x8 GEMM for tall-skinny contractions (e.g. dW = X^T @ dY).
// Grid = (ceil(N/32), ceil(M/32), split_k), writes FP32 partials [split_k, M, N].
kernel void gemm_sg_32_splitk_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device float *partial [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[1280];
    threadgroup float *sA = smem;
    threadgroup float *sB = smem + 640u;

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    uint m_base = tgid.y * 32u;
    uint n_base = tgid.x * 32u;
    uint sk = tgid.z;
    if (m_base >= p.M || n_base >= p.N || sk >= p.split_k) return;

    uint k_per = ((p.K + p.split_k - 1u) / p.split_k + 15u) & ~15u;
    uint k_start = sk * k_per;
    uint k_end = min(k_start + k_per, p.K);

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = k_start; k_base < k_end; k_base += 16u) {
        if (!FC_TRANS_A) {
            uint r = lid >> 2;
            uint c0 = (lid & 3u) * 4u;
            uint gr = m_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = k_base + c0 + u;
                sA[r * 20u + c0 + u] = (gr < p.M && gc < k_end)
                    ? load_gemm_elem(A, FC_A_DT, FC_ROUND, ulong(gr) * ulong(p.K) + ulong(gc))
                    : 0.0f;
            }
        } else {
            uint r = lid >> 3;
            uint c0 = (lid & 7u) * 4u;
            uint gr = k_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = m_base + c0 + u;
                sA[r * 36u + c0 + u] = (gr < k_end && gc < p.M)
                    ? load_gemm_elem(A, FC_A_DT, FC_ROUND, ulong(gr) * ulong(p.M) + ulong(gc))
                    : 0.0f;
            }
        }
        if (!FC_TRANS_B) {
            uint r = lid >> 3;
            uint c0 = (lid & 7u) * 4u;
            uint gr = k_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = n_base + c0 + u;
                sB[r * 36u + c0 + u] = (gr < k_end && gc < p.N)
                    ? load_gemm_elem(B, FC_B_DT, FC_ROUND, ulong(gr) * ulong(p.N) + ulong(gc))
                    : 0.0f;
            }
        } else {
            uint r = lid >> 2;
            uint c0 = (lid & 3u) * 4u;
            uint gr = n_base + r;
            for (uint u = 0u; u < 4u; ++u) {
                uint gc = k_base + c0 + u;
                sB[r * 20u + c0 + u] = (gr < p.N && gc < k_end)
                    ? load_gemm_elem(B, FC_B_DT, FC_ROUND, ulong(gr) * ulong(p.K) + ulong(gc))
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 fragA[2], fragB[2];
            for (uint i = 0u; i < 2u; ++i) {
                uint m_off = sg_m * 16u + i * 8u;
                if (!FC_TRANS_A) simdgroup_load(fragA[i], sA + m_off * 20u + kk, 20ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragA[i], sA + kk * 36u + m_off, 36ul, ulong2(0ul, 0ul), true);
            }
            for (uint j = 0u; j < 2u; ++j) {
                uint n_off = sg_n * 16u + j * 8u;
                if (!FC_TRANS_B) simdgroup_load(fragB[j], sB + kk * 36u + n_off, 36ul, ulong2(0ul, 0ul), false);
                else             simdgroup_load(fragB[j], sB + n_off * 20u + kk, 20ul, ulong2(0ul, 0ul), true);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i) {
        uint mr = sg_m * 16u + i * 8u;
        for (uint j = 0u; j < 2u; ++j) {
            uint nc = sg_n * 16u + j * 8u;
            simdgroup_store(acc[i][j], smem + mr * 32u + nc, 32ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong plane = ulong(p.M) * ulong(p.N);
    ulong p_off = ulong(sk) * plane;
    uint c_local = lid & 31u;
    uint gn = n_base + c_local;
    uint r0 = lid >> 5;
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = r0 + rr * 4u;
        uint gm = m_base + mr;
        if (gm < p.M && gn < p.N) {
            partial[p_off + ulong(gm) * ulong(p.N) + ulong(gn)] = smem[mr * 32u + c_local];
        }
    }
}

kernel void gemm_splitk_reduce_kernel(
    device const float *partial [[buffer(0)]],
    device const uchar *bias [[buffer(1)]],
    device uchar *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong plane = ulong(p.M) * ulong(p.N);
    ulong idx = ulong(gid);
    if (idx >= plane) return;
    DS acc = {0.0f, 0.0f};
    for (uint sk = 0u; sk < p.split_k; ++sk) {
        acc = ds_add_f(acc, partial[ulong(sk) * plane + idx]);
    }
    float v = ds_to_float(acc);
    uint epi = p.flags & 0xffu;
    uint out_dt = (p.flags >> 8) & 0xffu;
    if (epi >= EPI_BIAS && epi <= EPI_SILU_BIAS) {
        ulong col = idx % ulong(p.N);
        v += load_scalar_as_f32(bias, out_dt, col);
    }
    v = apply_epi_act(epi, v);
    store_f32_as_scalar(C, out_dt, idx, v);
}

#endif // HEME_HAS_SIMDGROUP_MATRIX

// Fast coalesced GEMV / skinny GEMM (M <= 8, !trans_a) for LLM decode & batch-1 inference.
// Threadgroup = (32, 4, 1) = 128 threads.
// When FC_TRANS_B: 4 output columns per TG (1 simdgroup/col, 0-barrier simd_sum).
// When !FC_TRANS_B: 32 output columns per TG (4 simdgroups split K, 100% coalesced B[k, n]).
kernel void gemv_sg_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *C [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint tx = tid.x;
    uint ty = tid.y;
    uint lid = ty * 32u + tx;
    uint batch = tgid.z;
    if (batch >= p.batches) return;

    ulong a_batch = ulong(batch) * p.stride_a;
    ulong b_batch = ulong(batch) * p.stride_b;
    ulong c_batch = ulong(batch) * p.stride_c;
    bool has_bias = (FC_EPI >= EPI_BIAS && FC_EPI <= EPI_SILU_BIAS);
    uint M = p.M;

    if (FC_TRANS_B) {
        uint n = tgid.x * 4u + ty;
        if (n >= p.N) return;
        float acc[8];
        for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        ulong b_row = b_batch + ulong(n) * ulong(p.K);
        if (FC_A_DT == DTYPE_F32 && FC_B_DT == DTYPE_F32 && FC_ROUND == 0u &&
            ((p.K & 3u) == 0u) && ((a_batch & 3ul) == 0ul) && ((b_batch & 3ul) == 0ul) &&
            ((p.flags & 12u) == 12u)) {
            ulong kq = ulong(p.K) >> 2;
            device const float4 *a4 = (device const float4 *)A;
            device const float4 *b4 = (device const float4 *)B;
            ulong b_row4 = b_row >> 2;
            for (ulong q = ulong(tx); q < kq; q += 32ul) {
                float4 bv = b4[b_row4 + q];
                for (uint m = 0u; m < M; ++m) {
                    float4 av = a4[((a_batch + ulong(m) * ulong(p.K)) >> 2) + q];
                    acc[m] = fma(av.x, bv.x, fma(av.y, bv.y, fma(av.z, bv.z, fma(av.w, bv.w, acc[m]))));
                }
            }
        } else if (FC_A_DT == DTYPE_F16 && FC_B_DT == DTYPE_F16 && FC_ROUND <= 1u &&
                   ((p.K & 3u) == 0u) && ((a_batch & 3ul) == 0ul) && ((b_batch & 3ul) == 0ul) &&
                   ((p.flags & 12u) == 12u)) {
            ulong kq = ulong(p.K) >> 2;
            device const half4 *a4 = (device const half4 *)A;
            device const half4 *b4 = (device const half4 *)B;
            ulong b_row4 = b_row >> 2;
            for (ulong q = ulong(tx); q < kq; q += 32ul) {
                float4 bv = float4(b4[b_row4 + q]);
                for (uint m = 0u; m < M; ++m) {
                    float4 av = float4(a4[((a_batch + ulong(m) * ulong(p.K)) >> 2) + q]);
                    acc[m] = fma(av.x, bv.x, fma(av.y, bv.y, fma(av.z, bv.z, fma(av.w, bv.w, acc[m]))));
                }
            }
        } else {
            for (uint k = tx; k < p.K; k += 32u) {
                float bv = load_gemm_elem(B, FC_B_DT, FC_ROUND, b_row + ulong(k));
                for (uint m = 0u; m < M; ++m) {
                    float av = load_gemm_elem(A, FC_A_DT, FC_ROUND, a_batch + ulong(m) * ulong(p.K) + ulong(k));
                    acc[m] = fma(av, bv, acc[m]);
                }
            }
        }
        float bias_v = has_bias ? load_scalar_as_f32(bias, FC_OUT_DT, ulong(n)) : 0.0f;
        for (uint m = 0u; m < M; ++m) {
            float sum = simd_sum(acc[m]);
            if (tx == 0u) {
                float v = apply_epi_act(FC_EPI, sum + bias_v);
                store_f32_as_scalar(C, FC_OUT_DT, c_batch + ulong(m) * ulong(p.N) + ulong(n), v);
            }
        }
        return;
    }

    // !FC_TRANS_B: B is [K, N]; 32 lanes read contiguous columns n..n+31, 4 simdgroups split K.
    threadgroup float sA[8][128];
    threadgroup float sRed[4][8][32];

    uint n = tgid.x * 32u + tx;
    float acc[8];
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint k_load = k0 + lid;
        for (uint m = 0u; m < M; ++m) {
            sA[m][lid] = (k_load < p.K)
                ? load_gemm_elem(A, FC_A_DT, FC_ROUND, a_batch + ulong(m) * ulong(p.K) + ulong(k_load))
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n < p.N) {
            uint k_hi = min(p.K - k0, 128u);
            uint kk_start = ty * 32u;
            uint kk_end = min(kk_start + 32u, k_hi);
            uint kk = kk_start;
            for (; kk + 4u <= kk_end; kk += 4u) {
                ulong b0 = b_batch + ulong(k0 + kk) * ulong(p.N) + ulong(n);
                float bv0 = load_gemm_elem(B, FC_B_DT, FC_ROUND, b0);
                float bv1 = load_gemm_elem(B, FC_B_DT, FC_ROUND, b0 + ulong(p.N));
                float bv2 = load_gemm_elem(B, FC_B_DT, FC_ROUND, b0 + ulong(p.N) * 2ul);
                float bv3 = load_gemm_elem(B, FC_B_DT, FC_ROUND, b0 + ulong(p.N) * 3ul);
                for (uint m = 0u; m < M; ++m) {
                    float a = acc[m];
                    a = fma(sA[m][kk + 0u], bv0, a);
                    a = fma(sA[m][kk + 1u], bv1, a);
                    a = fma(sA[m][kk + 2u], bv2, a);
                    a = fma(sA[m][kk + 3u], bv3, a);
                    acc[m] = a;
                }
            }
            for (; kk < kk_end; ++kk) {
                float bv = load_gemm_elem(B, FC_B_DT, FC_ROUND, b_batch + ulong(k0 + kk) * ulong(p.N) + ulong(n));
                for (uint m = 0u; m < M; ++m) {
                    acc[m] = fma(sA[m][kk], bv, acc[m]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint m = 0u; m < M; ++m) sRed[ty][m][tx] = acc[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0u && n < p.N) {
        float bias_v = has_bias ? load_scalar_as_f32(bias, FC_OUT_DT, ulong(n)) : 0.0f;
        for (uint m = 0u; m < M; ++m) {
            float sum = (sRed[0][m][tx] + sRed[1][m][tx]) + (sRed[2][m][tx] + sRed[3][m][tx]);
            float v = apply_epi_act(FC_EPI, sum + bias_v);
            store_f32_as_scalar(C, FC_OUT_DT, c_batch + ulong(m) * ulong(p.N) + ulong(n), v);
        }
    }
}

// --- ABI v4 Quantized Matmul Kernels (Fast 0-barrier GEMV + M=1 Multi-Row Decode + simdgroup_matrix Tiled GEMM) ---

// Ultra-fast M=1 block-quantized LLM decode kernel (Q4_0, W4A16_NF4, Q8_0).
// Threadgroup = (32, 2, 1) = 2 simdgroups, 4 output rows per simdgroup = 8 rows/TG.
// 4 lanes per block -> 8 contiguous blocks (256 K-elements) per simdgroup iteration!
// Reuses vectorized A loads across 4 output rows, uses 2-byte-aligned ushort block loads,
// algebraic Q4_0 offset factoring (1 * d per 8 weights, 0 subtractions), 0 threadgroup barriers!
kernel void qmatmul_block_gemv_m1_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device uchar *Out [[buffer(2)]],
    constant QMatmulParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint tx = tid.x;
    uint ty = tid.y;
    ulong n0 = ulong(tgid.x) * 8ul + ulong(ty) * 4ul;
    if (n0 >= p.N) return;

    uint sub = tx & 3u;
    uint blk_in_sg = tx >> 2;
    ulong n_blocks_k = p.K >> 5;
    ulong blk_bytes = (p.quant_kind == QUANT_Q8_0) ? 34ul : 18ul;
    ulong row_bytes = n_blocks_k * blk_bytes;

    bool has1 = (n0 + 1ul < p.N);
    bool has2 = (n0 + 2ul < p.N);
    bool has3 = (n0 + 3ul < p.N);
    device const uchar *w0 = W + n0 * row_bytes;
    device const uchar *w1 = has1 ? (w0 + row_bytes) : w0;
    device const uchar *w2 = has2 ? (w1 + row_bytes) : w0;
    device const uchar *w3 = has3 ? (w2 + row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (p.quant_kind == QUANT_Q4_0) {
        for (ulong blk = ulong(blk_in_sg); blk < n_blocks_k; blk += 8ul) {
            ulong q_lo = (blk << 3) + ulong(sub);
            float4 a_lo = load_f4_typed(A, p.a_dtype, q_lo);
            float4 a_hi = load_f4_typed(A, p.a_dtype, q_lo + 4ul);
            float a_sum = ((a_lo.x + a_lo.y) + (a_lo.z + a_lo.w))
                        + ((a_hi.x + a_hi.y) + (a_hi.z + a_hi.w));
            ulong boff = blk * 18ul;

            {
                device const ushort *bp = (device const ushort *)(w0 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a_lo.x, float(u0 & 0x0fu),
                    fma(a_lo.y, float((u0 >> 8u) & 0x0fu),
                    fma(a_lo.z, float(u1 & 0x0fu), a_lo.w * float((u1 >> 8u) & 0x0fu)))) +
                    fma(a_hi.x, float((u0 >> 4u) & 0x0fu),
                    fma(a_hi.y, float(u0 >> 12u),
                    fma(a_hi.z, float((u1 >> 4u) & 0x0fu), a_hi.w * float(u1 >> 12u))));
                acc0 = fma(fma(-8.0f, a_sum, dot_b), d, acc0);
            }
            if (has1) {
                device const ushort *bp = (device const ushort *)(w1 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a_lo.x, float(u0 & 0x0fu),
                    fma(a_lo.y, float((u0 >> 8u) & 0x0fu),
                    fma(a_lo.z, float(u1 & 0x0fu), a_lo.w * float((u1 >> 8u) & 0x0fu)))) +
                    fma(a_hi.x, float((u0 >> 4u) & 0x0fu),
                    fma(a_hi.y, float(u0 >> 12u),
                    fma(a_hi.z, float((u1 >> 4u) & 0x0fu), a_hi.w * float(u1 >> 12u))));
                acc1 = fma(fma(-8.0f, a_sum, dot_b), d, acc1);
            }
            if (has2) {
                device const ushort *bp = (device const ushort *)(w2 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a_lo.x, float(u0 & 0x0fu),
                    fma(a_lo.y, float((u0 >> 8u) & 0x0fu),
                    fma(a_lo.z, float(u1 & 0x0fu), a_lo.w * float((u1 >> 8u) & 0x0fu)))) +
                    fma(a_hi.x, float((u0 >> 4u) & 0x0fu),
                    fma(a_hi.y, float(u0 >> 12u),
                    fma(a_hi.z, float((u1 >> 4u) & 0x0fu), a_hi.w * float(u1 >> 12u))));
                acc2 = fma(fma(-8.0f, a_sum, dot_b), d, acc2);
            }
            if (has3) {
                device const ushort *bp = (device const ushort *)(w3 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a_lo.x, float(u0 & 0x0fu),
                    fma(a_lo.y, float((u0 >> 8u) & 0x0fu),
                    fma(a_lo.z, float(u1 & 0x0fu), a_lo.w * float((u1 >> 8u) & 0x0fu)))) +
                    fma(a_hi.x, float((u0 >> 4u) & 0x0fu),
                    fma(a_hi.y, float(u0 >> 12u),
                    fma(a_hi.z, float((u1 >> 4u) & 0x0fu), a_hi.w * float(u1 >> 12u))));
                acc3 = fma(fma(-8.0f, a_sum, dot_b), d, acc3);
            }
        }
    } else if (p.quant_kind == QUANT_W4A16_NF4) {
        for (ulong blk = ulong(blk_in_sg); blk < n_blocks_k; blk += 8ul) {
            ulong q0 = (blk << 3) + ulong(sub) * 2ul;
            float4 a0 = load_f4_typed(A, p.a_dtype, q0);
            float4 a1 = load_f4_typed(A, p.a_dtype, q0 + 1ul);
            ulong boff = blk * 18ul;

            {
                device const ushort *bp = (device const ushort *)(w0 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a0.x, kNf4Lut[u0 & 0x0fu],
                    fma(a0.y, kNf4Lut[(u0 >> 4u) & 0x0fu],
                    fma(a0.z, kNf4Lut[(u0 >> 8u) & 0x0fu], a0.w * kNf4Lut[u0 >> 12u]))) +
                    fma(a1.x, kNf4Lut[u1 & 0x0fu],
                    fma(a1.y, kNf4Lut[(u1 >> 4u) & 0x0fu],
                    fma(a1.z, kNf4Lut[(u1 >> 8u) & 0x0fu], a1.w * kNf4Lut[u1 >> 12u])));
                acc0 = fma(dot_b, d, acc0);
            }
            if (has1) {
                device const ushort *bp = (device const ushort *)(w1 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a0.x, kNf4Lut[u0 & 0x0fu],
                    fma(a0.y, kNf4Lut[(u0 >> 4u) & 0x0fu],
                    fma(a0.z, kNf4Lut[(u0 >> 8u) & 0x0fu], a0.w * kNf4Lut[u0 >> 12u]))) +
                    fma(a1.x, kNf4Lut[u1 & 0x0fu],
                    fma(a1.y, kNf4Lut[(u1 >> 4u) & 0x0fu],
                    fma(a1.z, kNf4Lut[(u1 >> 8u) & 0x0fu], a1.w * kNf4Lut[u1 >> 12u])));
                acc1 = fma(dot_b, d, acc1);
            }
            if (has2) {
                device const ushort *bp = (device const ushort *)(w2 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a0.x, kNf4Lut[u0 & 0x0fu],
                    fma(a0.y, kNf4Lut[(u0 >> 4u) & 0x0fu],
                    fma(a0.z, kNf4Lut[(u0 >> 8u) & 0x0fu], a0.w * kNf4Lut[u0 >> 12u]))) +
                    fma(a1.x, kNf4Lut[u1 & 0x0fu],
                    fma(a1.y, kNf4Lut[(u1 >> 4u) & 0x0fu],
                    fma(a1.z, kNf4Lut[(u1 >> 8u) & 0x0fu], a1.w * kNf4Lut[u1 >> 12u])));
                acc2 = fma(dot_b, d, acc2);
            }
            if (has3) {
                device const ushort *bp = (device const ushort *)(w3 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 2u], u1 = bp[2u + sub * 2u];
                float dot_b =
                    fma(a0.x, kNf4Lut[u0 & 0x0fu],
                    fma(a0.y, kNf4Lut[(u0 >> 4u) & 0x0fu],
                    fma(a0.z, kNf4Lut[(u0 >> 8u) & 0x0fu], a0.w * kNf4Lut[u0 >> 12u]))) +
                    fma(a1.x, kNf4Lut[u1 & 0x0fu],
                    fma(a1.y, kNf4Lut[(u1 >> 4u) & 0x0fu],
                    fma(a1.z, kNf4Lut[(u1 >> 8u) & 0x0fu], a1.w * kNf4Lut[u1 >> 12u])));
                acc3 = fma(dot_b, d, acc3);
            }
        }
    } else {
        // QUANT_Q8_0 (34 bytes = 17 ushorts/block)
        for (ulong blk = ulong(blk_in_sg); blk < n_blocks_k; blk += 8ul) {
            ulong q0 = (blk << 3) + ulong(sub) * 2ul;
            float4 a0 = load_f4_typed(A, p.a_dtype, q0);
            float4 a1 = load_f4_typed(A, p.a_dtype, q0 + 1ul);
            ulong boff = blk * 34ul;

            {
                device const ushort *bp = (device const ushort *)(w0 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 4u], u1 = bp[2u + sub * 4u];
                ushort u2 = bp[3u + sub * 4u], u3 = bp[4u + sub * 4u];
                float dot_b =
                    fma(a0.x, float(char(u0 & 0xffu)), fma(a0.y, float(char(u0 >> 8u)),
                    fma(a0.z, float(char(u1 & 0xffu)), a0.w * float(char(u1 >> 8u))))) +
                    fma(a1.x, float(char(u2 & 0xffu)), fma(a1.y, float(char(u2 >> 8u)),
                    fma(a1.z, float(char(u3 & 0xffu)), a1.w * float(char(u3 >> 8u)))));
                acc0 = fma(dot_b, d, acc0);
            }
            if (has1) {
                device const ushort *bp = (device const ushort *)(w1 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 4u], u1 = bp[2u + sub * 4u];
                ushort u2 = bp[3u + sub * 4u], u3 = bp[4u + sub * 4u];
                float dot_b =
                    fma(a0.x, float(char(u0 & 0xffu)), fma(a0.y, float(char(u0 >> 8u)),
                    fma(a0.z, float(char(u1 & 0xffu)), a0.w * float(char(u1 >> 8u))))) +
                    fma(a1.x, float(char(u2 & 0xffu)), fma(a1.y, float(char(u2 >> 8u)),
                    fma(a1.z, float(char(u3 & 0xffu)), a1.w * float(char(u3 >> 8u)))));
                acc1 = fma(dot_b, d, acc1);
            }
            if (has2) {
                device const ushort *bp = (device const ushort *)(w2 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 4u], u1 = bp[2u + sub * 4u];
                ushort u2 = bp[3u + sub * 4u], u3 = bp[4u + sub * 4u];
                float dot_b =
                    fma(a0.x, float(char(u0 & 0xffu)), fma(a0.y, float(char(u0 >> 8u)),
                    fma(a0.z, float(char(u1 & 0xffu)), a0.w * float(char(u1 >> 8u))))) +
                    fma(a1.x, float(char(u2 & 0xffu)), fma(a1.y, float(char(u2 >> 8u)),
                    fma(a1.z, float(char(u3 & 0xffu)), a1.w * float(char(u3 >> 8u)))));
                acc2 = fma(dot_b, d, acc2);
            }
            if (has3) {
                device const ushort *bp = (device const ushort *)(w3 + boff);
                float d = float(as_type<half>(bp[0]));
                ushort u0 = bp[1u + sub * 4u], u1 = bp[2u + sub * 4u];
                ushort u2 = bp[3u + sub * 4u], u3 = bp[4u + sub * 4u];
                float dot_b =
                    fma(a0.x, float(char(u0 & 0xffu)), fma(a0.y, float(char(u0 >> 8u)),
                    fma(a0.z, float(char(u1 & 0xffu)), a0.w * float(char(u1 >> 8u))))) +
                    fma(a1.x, float(char(u2 & 0xffu)), fma(a1.y, float(char(u2 >> 8u)),
                    fma(a1.z, float(char(u3 & 0xffu)), a1.w * float(char(u3 >> 8u)))));
                acc3 = fma(dot_b, d, acc3);
            }
        }
    }

    float s0 = simd_sum(acc0);
    float s1 = has1 ? simd_sum(acc1) : 0.0f;
    float s2 = has2 ? simd_sum(acc2) : 0.0f;
    float s3 = has3 ? simd_sum(acc3) : 0.0f;
    if (tx == 0u) {
        store_f32_as_scalar(Out, p.out_dtype, n0, s0);
        if (has1) store_f32_as_scalar(Out, p.out_dtype, n0 + 1ul, s1);
        if (has2) store_f32_as_scalar(Out, p.out_dtype, n0 + 2ul, s2);
        if (has3) store_f32_as_scalar(Out, p.out_dtype, n0 + 3ul, s3);
    }
}

// Fast 0-barrier GEMV / small-M block-quantized GEMM (Q4_0, W4A16_NF4, Q8_0).
// Threadgroup = (32, 4, 1) = 4 output columns per TG; processes up to 4 M-rows per pass.
kernel void qmatmul_block_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device uchar *Out [[buffer(2)]],
    constant QMatmulParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    uint tx = tid.x;
    uint ty = tid.y;
    ulong n_blocks_k = p.K >> 5;
    ulong blk_bytes = (p.quant_kind == QUANT_Q8_0) ? 34ul : 18ul;
    ulong row_bytes = n_blocks_k * blk_bytes;
    bool a_f16 = (p.a_dtype == DTYPE_F16);
    bool a_f32 = (p.a_dtype == DTYPE_F32);
    device const half *Ah = (device const half *)A;
    device const float *Af = (device const float *)A;

    for (ulong m0 = ulong(tgid.y) * 4ul; m0 < p.M; m0 += ulong(ntg.y) * 4ul) {
        uint mr = uint(min(4ul, p.M - m0));
        ulong a0_base = m0 * p.K;
        for (ulong n_base = ulong(tgid.x) * 4ul; n_base < p.N; n_base += ulong(ntg.x) * 4ul) {
            ulong n = n_base + ulong(ty);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (n < p.N) {
                device const uchar *w_row = W + n * row_bytes;
                if (mr == 1u && (a_f16 || a_f32)) {
                    // Dedicated 2-block-unrolled M=1 LLM decode fast path (zero dtype switch, simd_broadcast scale!).
                    float acc0b = 0.0f;
                    ulong blk = 0ul;
                    if (p.quant_kind == QUANT_Q4_0) {
                        for (; blk + 2ul <= n_blocks_k; blk += 2ul) {
                            device const uchar *bp0 = w_row + blk * 18ul;
                            device const uchar *bp1 = bp0 + 18ul;
                            float d0 = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp0)) : 0.0f, 0u);
                            float d1 = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp1)) : 0.0f, 0u);
                            uchar p0 = bp0[2u + (tx & 15u)];
                            uchar p1 = bp1[2u + (tx & 15u)];
                            float w0 = float(int((tx < 16u) ? (p0 & 0x0fu) : (p0 >> 4)) - 8) * d0;
                            float w1 = float(int((tx < 16u) ? (p1 & 0x0fu) : (p1 >> 4)) - 8) * d1;
                            ulong k0 = a0_base + (blk << 5) + ulong(tx);
                            float av0 = a_f16 ? float(Ah[k0]) : Af[k0];
                            float av1 = a_f16 ? float(Ah[k0 + 32ul]) : Af[k0 + 32ul];
                            acc0  = fma(av0, w0, acc0);
                            acc0b = fma(av1, w1, acc0b);
                        }
                        for (; blk < n_blocks_k; ++blk) {
                            device const uchar *bp = w_row + blk * 18ul;
                            float d = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp)) : 0.0f, 0u);
                            uchar pk = bp[2u + (tx & 15u)];
                            float wv = float(int((tx < 16u) ? (pk & 0x0fu) : (pk >> 4)) - 8) * d;
                            ulong k0 = a0_base + (blk << 5) + ulong(tx);
                            acc0 = fma(a_f16 ? float(Ah[k0]) : Af[k0], wv, acc0);
                        }
                    } else if (p.quant_kind == QUANT_W4A16_NF4) {
                        for (; blk + 2ul <= n_blocks_k; blk += 2ul) {
                            device const uchar *bp0 = w_row + blk * 18ul;
                            device const uchar *bp1 = bp0 + 18ul;
                            float d0 = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp0)) : 0.0f, 0u);
                            float d1 = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp1)) : 0.0f, 0u);
                            uchar p0 = bp0[2u + (tx >> 1)];
                            uchar p1 = bp1[2u + (tx >> 1)];
                            uint n0 = ((tx & 1u) == 0u) ? (uint(p0) & 0x0fu) : (uint(p0) >> 4);
                            uint n1 = ((tx & 1u) == 0u) ? (uint(p1) & 0x0fu) : (uint(p1) >> 4);
                            ulong k0 = a0_base + (blk << 5) + ulong(tx);
                            float av0 = a_f16 ? float(Ah[k0]) : Af[k0];
                            float av1 = a_f16 ? float(Ah[k0 + 32ul]) : Af[k0 + 32ul];
                            acc0  = fma(av0, kNf4Lut[n0] * d0, acc0);
                            acc0b = fma(av1, kNf4Lut[n1] * d1, acc0b);
                        }
                        for (; blk < n_blocks_k; ++blk) {
                            device const uchar *bp = w_row + blk * 18ul;
                            float d = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp)) : 0.0f, 0u);
                            uchar pk = bp[2u + (tx >> 1)];
                            uint nb = ((tx & 1u) == 0u) ? (uint(pk) & 0x0fu) : (uint(pk) >> 4);
                            ulong k0 = a0_base + (blk << 5) + ulong(tx);
                            acc0 = fma(a_f16 ? float(Ah[k0]) : Af[k0], kNf4Lut[nb] * d, acc0);
                        }
                    } else {
                        for (; blk + 2ul <= n_blocks_k; blk += 2ul) {
                            device const uchar *bp0 = w_row + blk * 34ul;
                            device const uchar *bp1 = bp0 + 34ul;
                            float d0 = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp0)) : 0.0f, 0u);
                            float d1 = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp1)) : 0.0f, 0u);
                            float w0 = float(char(bp0[2u + tx])) * d0;
                            float w1 = float(char(bp1[2u + tx])) * d1;
                            ulong k0 = a0_base + (blk << 5) + ulong(tx);
                            float av0 = a_f16 ? float(Ah[k0]) : Af[k0];
                            float av1 = a_f16 ? float(Ah[k0 + 32ul]) : Af[k0 + 32ul];
                            acc0  = fma(av0, w0, acc0);
                            acc0b = fma(av1, w1, acc0b);
                        }
                        for (; blk < n_blocks_k; ++blk) {
                            device const uchar *bp = w_row + blk * 34ul;
                            float d = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp)) : 0.0f, 0u);
                            ulong k0 = a0_base + (blk << 5) + ulong(tx);
                            acc0 = fma(a_f16 ? float(Ah[k0]) : Af[k0], float(char(bp[2u + tx])) * d, acc0);
                        }
                    }
                    acc0 += acc0b;
                } else if (p.quant_kind == QUANT_Q4_0) {
                    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
                        device const uchar *bp = w_row + blk * 18ul;
                        float d = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp)) : 0.0f, 0u);
                        uchar packed = bp[2u + (tx & 15u)];
                        int nib = int((tx < 16u) ? (packed & 0x0fu) : (packed >> 4)) - 8;
                        float wv = float(nib) * d;
                        ulong k_off = (blk << 5) + ulong(tx);
                        acc0 = fma(load_scalar_as_f32(A, p.a_dtype, a0_base + k_off), wv, acc0);
                        if (mr > 1u) acc1 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 1ul) * p.K + k_off), wv, acc1);
                        if (mr > 2u) acc2 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 2ul) * p.K + k_off), wv, acc2);
                        if (mr > 3u) acc3 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 3ul) * p.K + k_off), wv, acc3);
                    }
                } else if (p.quant_kind == QUANT_W4A16_NF4) {
                    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
                        device const uchar *bp = w_row + blk * 18ul;
                        float d = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp)) : 0.0f, 0u);
                        uchar packed = bp[2u + (tx >> 1)];
                        uint nib = ((tx & 1u) == 0u) ? (uint(packed) & 0x0fu) : (uint(packed) >> 4);
                        float wv = kNf4Lut[nib] * d;
                        ulong k_off = (blk << 5) + ulong(tx);
                        acc0 = fma(load_scalar_as_f32(A, p.a_dtype, a0_base + k_off), wv, acc0);
                        if (mr > 1u) acc1 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 1ul) * p.K + k_off), wv, acc1);
                        if (mr > 2u) acc2 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 2ul) * p.K + k_off), wv, acc2);
                        if (mr > 3u) acc3 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 3ul) * p.K + k_off), wv, acc3);
                    }
                } else {
                    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
                        device const uchar *bp = w_row + blk * 34ul;
                        float d = simd_broadcast(tx == 0u ? f16_to_f32(load_u16_le(bp)) : 0.0f, 0u);
                        float wv = float(char(bp[2u + tx])) * d;
                        ulong k_off = (blk << 5) + ulong(tx);
                        acc0 = fma(load_scalar_as_f32(A, p.a_dtype, a0_base + k_off), wv, acc0);
                        if (mr > 1u) acc1 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 1ul) * p.K + k_off), wv, acc1);
                        if (mr > 2u) acc2 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 2ul) * p.K + k_off), wv, acc2);
                        if (mr > 3u) acc3 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 3ul) * p.K + k_off), wv, acc3);
                    }
                }
            }
            float s0 = simd_sum(acc0);
            float s1 = (mr > 1u) ? simd_sum(acc1) : 0.0f;
            float s2 = (mr > 2u) ? simd_sum(acc2) : 0.0f;
            float s3 = (mr > 3u) ? simd_sum(acc3) : 0.0f;
            if (n < p.N && tx == 0u) {
                store_f32_as_scalar(Out, p.out_dtype, m0 * p.N + n, s0);
                if (mr > 1u) store_f32_as_scalar(Out, p.out_dtype, (m0 + 1ul) * p.N + n, s1);
                if (mr > 2u) store_f32_as_scalar(Out, p.out_dtype, (m0 + 2ul) * p.N + n, s2);
                if (mr > 3u) store_f32_as_scalar(Out, p.out_dtype, (m0 + 3ul) * p.N + n, s3);
            }
        }
    }
}

#if HEME_HAS_SIMDGROUP_MATRIX
// Tiled 32x32x32 in-register/TG dequantization + simdgroup_float8x8 QMatmul for M > 4.
// Reuses each dequantized weight 32x across M rows!
// Threadgroup = (32, 4, 1) = 128 threads.
kernel void qmatmul_block_sg_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device uchar *Out [[buffer(2)]],
    constant QMatmulParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sA[32 * 36]; // 4.5 KB
    threadgroup float sW[32 * 36]; // 4.5 KB (dequantized W[n_local][k_local])

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    ulong m_base = ulong(tgid.y) * 32ul;
    ulong n_base = ulong(tgid.x) * 32ul;
    if (m_base >= p.M || n_base >= p.N) return;

    ulong n_blocks_k = p.K >> 5;
    ulong blk_bytes = (p.quant_kind == QUANT_Q8_0) ? 34ul : 18ul;
    ulong row_bytes = n_blocks_k * blk_bytes;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_row_l = lid >> 2;        // 0..31 (4 threads per W row)
    uint w_k0 = (lid & 3u) * 8u;    // 0, 8, 16, 24

    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
        ulong k_base = blk << 5;
        // Load A[m_base..+31, k_base..+31] (1024 elems = 8/thread).
        uint am = lid >> 2;
        uint ak0 = (lid & 3u) * 8u;
        ulong gm = m_base + ulong(am);
        if (gm < p.M) {
            ulong a_off = gm * p.K + k_base + ulong(ak0);
            threadgroup float *dst_a = sA + am * 36u + ak0;
            if ((p.per_channel & 1u) != 0u && p.a_dtype == DTYPE_F16) {
                ulong q = a_off >> 2;
                float4 v0 = float4(((device const half4 *)A)[q]);
                float4 v1 = float4(((device const half4 *)A)[q + 1ul]);
                dst_a[0] = v0.x; dst_a[1] = v0.y; dst_a[2] = v0.z; dst_a[3] = v0.w;
                dst_a[4] = v1.x; dst_a[5] = v1.y; dst_a[6] = v1.z; dst_a[7] = v1.w;
            } else if ((p.per_channel & 1u) != 0u && p.a_dtype == DTYPE_F32) {
                ulong q = a_off >> 2;
                float4 v0 = ((device const float4 *)A)[q];
                float4 v1 = ((device const float4 *)A)[q + 1ul];
                dst_a[0] = v0.x; dst_a[1] = v0.y; dst_a[2] = v0.z; dst_a[3] = v0.w;
                dst_a[4] = v1.x; dst_a[5] = v1.y; dst_a[6] = v1.z; dst_a[7] = v1.w;
            } else {
                for (uint u = 0u; u < 8u; ++u) {
                    dst_a[u] = load_scalar_as_f32(A, p.a_dtype, a_off + ulong(u));
                }
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) sA[am * 36u + ak0 + u] = 0.0f;
        }

        // Cooperatively dequantize 32x32 W tile once!
        ulong gn = n_base + ulong(w_row_l);
        if (gn < p.N) {
            device const uchar *bp = W + gn * row_bytes + blk * blk_bytes;
            float d = f16_to_f32(load_u16_le(bp));
            if (p.quant_kind == QUANT_Q4_0) {
                for (uint u = 0u; u < 8u; ++u) {
                    uint kl = w_k0 + u;
                    uchar packed = bp[2u + (kl & 15u)];
                    int nib = int((kl < 16u) ? (packed & 0x0fu) : (packed >> 4)) - 8;
                    sW[w_row_l * 36u + kl] = float(nib) * d;
                }
            } else if (p.quant_kind == QUANT_W4A16_NF4) {
                for (uint u = 0u; u < 8u; u += 2u) {
                    uint kl = w_k0 + u;
                    uchar packed = bp[2u + (kl >> 1)];
                    sW[w_row_l * 36u + kl]      = kNf4Lut[packed & 0x0fu] * d;
                    sW[w_row_l * 36u + kl + 1u] = kNf4Lut[packed >> 4] * d;
                }
            } else {
                for (uint u = 0u; u < 8u; ++u) {
                    uint kl = w_k0 + u;
                    sW[w_row_l * 36u + kl] = float(char(bp[2u + kl])) * d;
                }
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) sW[w_row_l * 36u + w_k0 + u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 fragA[2], fragW[2];
            simdgroup_load(fragA[0], sA + (sg_m * 16u + 0u) * 36u + kk, 36ul, ulong2(0ul, 0ul), false);
            simdgroup_load(fragA[1], sA + (sg_m * 16u + 8u) * 36u + kk, 36ul, ulong2(0ul, 0ul), false);
            simdgroup_load(fragW[0], sW + (sg_n * 16u + 0u) * 36u + kk, 36ul, ulong2(0ul, 0ul), true);
            simdgroup_load(fragW[1], sW + (sg_n * 16u + 8u) * 36u + kk, 36ul, ulong2(0ul, 0ul), true);
            simdgroup_multiply_accumulate(acc[0][0], fragA[0], fragW[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], fragA[0], fragW[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], fragA[1], fragW[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], fragA[1], fragW[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], sA + (sg_m * 16u + i * 8u) * 32u + (sg_n * 16u + j * 8u), 32ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cl = lid & 31u;
    uint r0 = lid >> 5;
    ulong gn = n_base + ulong(cl);
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = r0 + rr * 4u;
        ulong gm = m_base + ulong(mr);
        if (gm < p.M && gn < p.N) {
            store_f32_as_scalar(Out, p.out_dtype, gm * p.N + gn, sA[mr * 32u + cl]);
        }
    }
}
#endif

// Fast 0-barrier GEMV groupwise W4A16 INT4 (unpacks 2 nibbles per byte read!).
kernel void qmatmul_w4a16_int4_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant QMatmulParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    uint tx = tid.x;
    uint ty = tid.y;
    ulong row_bytes = p.K >> 1;
    ulong num_groups = p.K / p.group_size;

    for (ulong m0 = ulong(tgid.y) * 4ul; m0 < p.M; m0 += ulong(ntg.y) * 4ul) {
        uint mr = uint(min(4ul, p.M - m0));
        for (ulong n_base = ulong(tgid.x) * 4ul; n_base < p.N; n_base += ulong(ntg.x) * 4ul) {
            ulong n = n_base + ulong(ty);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (n < p.N) {
                device const uchar *w_row = W + n * row_bytes;
                device const float *sc_row = scales + n * num_groups;
                for (ulong kb = ulong(tx); kb < row_bytes; kb += 32ul) {
                    uchar packed = w_row[kb];
                    ulong k0 = kb << 1;
                    float sc = sc_row[k0 / p.group_size];
                    float w0 = float(int(packed & 0x0fu) - 8) * sc;
                    float w1 = float(int(packed >> 4) - 8) * sc;
                    acc0 = fma(load_scalar_as_f32(A, p.a_dtype, m0 * p.K + k0), w0,
                               fma(load_scalar_as_f32(A, p.a_dtype, m0 * p.K + k0 + 1ul), w1, acc0));
                    if (mr > 1u) acc1 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 1ul) * p.K + k0), w0,
                                            fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 1ul) * p.K + k0 + 1ul), w1, acc1));
                    if (mr > 2u) acc2 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 2ul) * p.K + k0), w0,
                                            fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 2ul) * p.K + k0 + 1ul), w1, acc2));
                    if (mr > 3u) acc3 = fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 3ul) * p.K + k0), w0,
                                            fma(load_scalar_as_f32(A, p.a_dtype, (m0 + 3ul) * p.K + k0 + 1ul), w1, acc3));
                }
            }
            float s0 = simd_sum(acc0);
            float s1 = (mr > 1u) ? simd_sum(acc1) : 0.0f;
            float s2 = (mr > 2u) ? simd_sum(acc2) : 0.0f;
            float s3 = (mr > 3u) ? simd_sum(acc3) : 0.0f;
            if (n < p.N && tx == 0u) {
                store_f32_as_scalar(Out, p.out_dtype, m0 * p.N + n, s0);
                if (mr > 1u) store_f32_as_scalar(Out, p.out_dtype, (m0 + 1ul) * p.N + n, s1);
                if (mr > 2u) store_f32_as_scalar(Out, p.out_dtype, (m0 + 2ul) * p.N + n, s2);
                if (mr > 3u) store_f32_as_scalar(Out, p.out_dtype, (m0 + 3ul) * p.N + n, s3);
            }
        }
    }
}

#if HEME_HAS_SIMDGROUP_MATRIX
kernel void qmatmul_w4a16_int4_sg_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant QMatmulParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sA[32 * 36];
    threadgroup float sW[32 * 36];

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    ulong m_base = ulong(tgid.y) * 32ul;
    ulong n_base = ulong(tgid.x) * 32ul;
    if (m_base >= p.M || n_base >= p.N) return;

    ulong row_bytes = p.K >> 1;
    ulong num_groups = p.K / p.group_size;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_l = lid >> 2;
    uint k0_l = (lid & 3u) * 8u;

    for (ulong k_base = 0ul; k_base < p.K; k_base += 32ul) {
        ulong gm = m_base + ulong(r_l);
        for (uint u = 0u; u < 8u; ++u) {
            ulong gk = k_base + ulong(k0_l + u);
            sA[r_l * 36u + k0_l + u] = (gm < p.M && gk < p.K)
                ? load_scalar_as_f32(A, p.a_dtype, gm * p.K + gk) : 0.0f;
        }
        ulong gn = n_base + ulong(r_l);
        if (gn < p.N) {
            device const uchar *w_row = W + gn * row_bytes;
            device const float *sc_row = scales + gn * num_groups;
            for (uint u = 0u; u < 8u; u += 2u) {
                ulong gk = k_base + ulong(k0_l + u);
                if (gk < p.K) {
                    uchar packed = w_row[gk >> 1];
                    float sc0 = sc_row[gk / p.group_size];
                    float sc1 = sc_row[(gk + 1ul) / p.group_size];
                    sW[r_l * 36u + k0_l + u]      = float(int(packed & 0x0fu) - 8) * sc0;
                    sW[r_l * 36u + k0_l + u + 1u] = float(int(packed >> 4) - 8) * sc1;
                } else {
                    sW[r_l * 36u + k0_l + u] = 0.0f;
                    sW[r_l * 36u + k0_l + u + 1u] = 0.0f;
                }
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) sW[r_l * 36u + k0_l + u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 fragA[2], fragW[2];
            simdgroup_load(fragA[0], sA + (sg_m * 16u + 0u) * 36u + kk, 36ul, ulong2(0ul, 0ul), false);
            simdgroup_load(fragA[1], sA + (sg_m * 16u + 8u) * 36u + kk, 36ul, ulong2(0ul, 0ul), false);
            simdgroup_load(fragW[0], sW + (sg_n * 16u + 0u) * 36u + kk, 36ul, ulong2(0ul, 0ul), true);
            simdgroup_load(fragW[1], sW + (sg_n * 16u + 8u) * 36u + kk, 36ul, ulong2(0ul, 0ul), true);
            simdgroup_multiply_accumulate(acc[0][0], fragA[0], fragW[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], fragA[0], fragW[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], fragA[1], fragW[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], fragA[1], fragW[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], sA + (sg_m * 16u + i * 8u) * 32u + (sg_n * 16u + j * 8u), 32ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cl = lid & 31u;
    uint r0 = lid >> 5;
    ulong gn = n_base + ulong(cl);
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint mr = r0 + rr * 4u;
        ulong gm = m_base + ulong(mr);
        if (gm < p.M && gn < p.N) {
            store_f32_as_scalar(Out, p.out_dtype, gm * p.N + gn, sA[mr * 32u + cl]);
        }
    }
}
#endif

// W8A8 integer GEMM (fast char4 + 0-barrier simd_sum_i64, exact int64 accumulation).
kernel void qmatmul_w8a8_kernel(
    device const char *A [[buffer(0)]],
    device const char *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant QMatmulParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    uint tx = tid.x;
    uint ty = tid.y;
    bool per_ch = (p.per_channel != 0u);
    ulong kq = p.K >> 2;
    ulong k_rem = kq << 2;

    for (ulong m = ulong(tgid.y); m < p.M; m += ulong(ntg.y)) {
        device const char *a_row = A + m * p.K;
        float sa = per_ch ? scales[m] : scales[0];
        for (ulong n_base = ulong(tgid.x) * 4ul; n_base < p.N; n_base += ulong(ntg.x) * 4ul) {
            ulong n = n_base + ulong(ty);
            long acc = 0l;
            if (n < p.N) {
                device const char *w_row = W + n * p.K;
                if ((p.K & 3ul) == 0ul) {
                    device const char4 *a4 = (device const char4 *)a_row;
                    device const char4 *w4 = (device const char4 *)w_row;
                    for (ulong q = ulong(tx); q < kq; q += 32ul) {
                        char4 av = a4[q];
                        char4 wv = w4[q];
                        int d = int(av.x) * int(wv.x) + int(av.y) * int(wv.y) +
                                int(av.z) * int(wv.z) + int(av.w) * int(wv.w);
                        acc += long(d);
                    }
                } else {
                    for (ulong q = ulong(tx); q < kq; q += 32ul) {
                        ulong k = q << 2;
                        int d = int(a_row[k]) * int(w_row[k]) +
                                int(a_row[k + 1ul]) * int(w_row[k + 1ul]) +
                                int(a_row[k + 2ul]) * int(w_row[k + 2ul]) +
                                int(a_row[k + 3ul]) * int(w_row[k + 3ul]);
                        acc += long(d);
                    }
                    if (tx < uint(p.K - k_rem)) {
                        ulong k = k_rem + ulong(tx);
                        acc += long(int(a_row[k]) * int(w_row[k]));
                    }
                }
            }
            long sum = simd_sum_i64(acc);
            if (n < p.N && tx == 0u) {
                float sb = per_ch ? scales[p.M + n] : scales[1];
                store_f32_as_scalar(Out, p.out_dtype, m * p.N + n, float(sum) * sa * sb);
            }
        }
    }
}

// Exact int64 tiled 32x32x32 W8A8 GEMM for M > 4 (16x16 TG, 2x2 outputs/thread).
kernel void qmatmul_w8a8_tiled_kernel(
    device const char *A [[buffer(0)]],
    device const char *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant QMatmulParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup int sA[32][33];
    threadgroup int sW[32][33];

    uint tx = tid.x;
    uint ty = tid.y;
    uint lid = ty * 16u + tx;
    ulong m_base = ulong(tgid.y) * 32ul;
    ulong n_base = ulong(tgid.x) * 32ul;
    if (m_base >= p.M || n_base >= p.N) return;
    bool per_ch = (p.per_channel != 0u);

    long acc00 = 0l, acc01 = 0l, acc10 = 0l, acc11 = 0l;
    for (ulong k_base = 0ul; k_base < p.K; k_base += 32ul) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint idx = lid + pass * 256u;
            uint r = idx >> 5;
            uint c = idx & 31u;
            ulong gm = m_base + ulong(r);
            ulong gn = n_base + ulong(r);
            ulong gk = k_base + ulong(c);
            sA[r][c] = (gm < p.M && gk < p.K) ? int(A[gm * p.K + gk]) : 0;
            sW[r][c] = (gn < p.N && gk < p.K) ? int(W[gn * p.K + gk]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint mr = ty * 2u;
        uint nr = tx * 2u;
        int d00 = 0, d01 = 0, d10 = 0, d11 = 0;
        for (uint kk = 0u; kk < 32u; ++kk) {
            int a0 = sA[mr][kk], a1 = sA[mr + 1u][kk];
            int w0 = sW[nr][kk], w1 = sW[nr + 1u][kk];
            d00 += a0 * w0;
            d01 += a0 * w1;
            d10 += a1 * w0;
            d11 += a1 * w1;
        }
        acc00 += long(d00); acc01 += long(d01);
        acc10 += long(d10); acc11 += long(d11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong m0 = m_base + ulong(ty * 2u), m1 = m0 + 1ul;
    ulong n0 = n_base + ulong(tx * 2u), n1 = n0 + 1ul;
    float sa0 = (m0 < p.M) ? (per_ch ? scales[m0] : scales[0]) : 0.0f;
    float sa1 = (m1 < p.M) ? (per_ch ? scales[m1] : scales[0]) : 0.0f;
    float sb0 = (n0 < p.N) ? (per_ch ? scales[p.M + n0] : scales[1]) : 0.0f;
    float sb1 = (n1 < p.N) ? (per_ch ? scales[p.M + n1] : scales[1]) : 0.0f;
    if (m0 < p.M) {
        if (n0 < p.N) store_f32_as_scalar(Out, p.out_dtype, m0 * p.N + n0, float(acc00) * sa0 * sb0);
        if (n1 < p.N) store_f32_as_scalar(Out, p.out_dtype, m0 * p.N + n1, float(acc01) * sa0 * sb1);
    }
    if (m1 < p.M) {
        if (n0 < p.N) store_f32_as_scalar(Out, p.out_dtype, m1 * p.N + n0, float(acc10) * sa1 * sb0);
        if (n1 < p.N) store_f32_as_scalar(Out, p.out_dtype, m1 * p.N + n1, float(acc11) * sa1 * sb1);
    }
}

// --- Fused Implicit GEMM Conv2d, Conv3d, Grouped GEMM (simdgroup_matrix + Fallbacks) ---

inline float apply_conv_act(uint act, float v) {
    if (act == 1u) return v < 0.0f ? 0.0f : v;
    if (act == 2u) return 0.5f * v * (1.0f + erff_approx(v * 0.70710678118654752440f));
    if (act == 3u) return v * heme_sigmoid(v);
    return v;
}

#if HEME_HAS_SIMDGROUP_MATRIX
// 64x32x16 simdgroup_float8x8 implicit GEMM Conv2d (8 KB smem, 2x occupancy, 0 K-loop per-thread divs,
// float4 coalesced x/weight/out loads & stores, fused optional Bias + ReLU/GELU/SiLU).
// p.has_bias bits: 0 = has_bias, 1 = x_al16, 2 = w_al16, 3 = out_al16.
// Threadgroup = (32, 4, 1) = 128 threads (2x2 simdgroups, each 32x16 = 4x2 of 8x8 tiles).
kernel void implicit_gemm_conv2d_sg_kernel(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Conv2dImplicitParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[2048]; // 8 KB: sA (64x20=1280) + sB (16x36=576) = 1856; sC (64x32=2048)
    threadgroup uint4 sMcoord[64]; // (b, oh*sh, ow*sw, valid) precomputed ONCE per TG!
    threadgroup float *sA = smem;
    threadgroup float *sB = smem + 1280u;

    uint tx = tid.x;
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tx;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    uint M = uint(p.B * p.out_h * p.out_w);
    uint K = uint(p.kh * p.kw * p.C_in);
    uint C_out = uint(p.C_out);
    uint hw_out = uint(p.out_h * p.out_w);
    uint out_w = uint(p.out_w);
    uint kw_c = uint(p.kw * p.C_in);
    uint C_in = uint(p.C_in);
    uint H = uint(p.H), W = uint(p.W);
    uint sh = uint(p.stride_h), sw = uint(p.stride_w);
    uint ph = uint(p.pad_h), pw = uint(p.pad_w);
    uint dh = uint(p.dil_h), dw = uint(p.dil_w);
    bool has_bias = (p.has_bias & 1u) != 0u;
    bool x_vec4 = ((p.has_bias & 2u) != 0u) && ((C_in & 3u) == 0u);
    bool w_vec4 = ((p.has_bias & 4u) != 0u) && ((C_out & 3u) == 0u);
    bool out_vec4 = ((p.has_bias & 8u) != 0u) && ((C_out & 3u) == 0u);

    uint m_base = tgid.y * 64u;
    uint n_base = tgid.x * 32u;
    if (m_base >= M || n_base >= C_out) return;

    if (lid < 64u) {
        uint mi = m_base + lid;
        if (mi < M) {
            uint b = mi / hw_out;
            uint rem = mi - b * hw_out;
            uint oh = rem / out_w;
            uint ow = rem - oh * out_w;
            sMcoord[lid] = uint4(b, oh * sh, ow * sw, 1u);
        } else {
            sMcoord[lid] = uint4(0u, 0u, 0u, 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][2];
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint mr_load = lid >> 1;
    uint kc0_load = (lid & 1u) * 8u;
    uint4 mc = sMcoord[mr_load];
    uint kr_b = lid >> 3;
    uint nc0_b = (lid & 7u) * 4u;

    for (uint k_base = 0u; k_base < K; k_base += 16u) {
        // Compute (ky*dh, kx*dw, ic) ONCE across lanes 0..15 of each simdgroup -> 0 extra barriers!
        uint k_ky_dh = 0u, k_kx_dw = 0u, k_ic = 0u;
        if (tx < 16u) {
            uint ki_l = k_base + tx;
            if (ki_l < K) {
                uint ky = ki_l / kw_c;
                uint rem_k = ki_l - ky * kw_c;
                uint kx = rem_k / C_in;
                k_ky_dh = ky * dh;
                k_kx_dw = kx * dw;
                k_ic = rem_k - kx * C_in;
            }
        }

        // Load A (64x16 = 8 elems/thread). Fast float4 path when C_in % 4 == 0!
        // simd_shuffle is strictly outside per-lane mc.w branch -> 100% uniform active mask!
        threadgroup float *a_dst = sA + mr_load * 20u + kc0_load;
        if (x_vec4) {
            for (uint grp = 0u; grp < 2u; ++grp) {
                uint kl = kc0_load + grp * 4u;
                uint ki = k_base + kl;
                uint ky_d = simd_shuffle(k_ky_dh, ushort(kl));
                uint kx_d = simd_shuffle(k_kx_dw, ushort(kl));
                uint ic0 = simd_shuffle(k_ic, ushort(kl));
                float4 v = float4(0.0f);
                if (mc.w != 0u && ki < K) {
                    uint iy = mc.y + ky_d;
                    uint ix = mc.z + kx_d;
                    if (iy >= ph && ix >= pw) {
                        uint sy = iy - ph;
                        uint sx = ix - pw;
                        if (sy < H && sx < W) {
                            ulong q = ulong(((mc.x * H + sy) * W + sx) * C_in + ic0) >> 2;
                            v = ((device const float4 *)x)[q];
                        }
                    }
                }
                a_dst[grp * 4u + 0u] = v.x;
                a_dst[grp * 4u + 1u] = v.y;
                a_dst[grp * 4u + 2u] = v.z;
                a_dst[grp * 4u + 3u] = v.w;
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) {
                uint kl = kc0_load + u;
                uint ki = k_base + kl;
                uint ky_d = simd_shuffle(k_ky_dh, ushort(kl));
                uint kx_d = simd_shuffle(k_kx_dw, ushort(kl));
                uint ic = simd_shuffle(k_ic, ushort(kl));
                float val = 0.0f;
                if (mc.w != 0u && ki < K) {
                    uint iy = mc.y + ky_d;
                    uint ix = mc.z + kx_d;
                    if (iy >= ph && ix >= pw) {
                        uint sy = iy - ph;
                        uint sx = ix - pw;
                        if (sy < H && sx < W) {
                            val = x[ulong(((mc.x * H + sy) * W + sx) * C_in + ic)];
                        }
                    }
                }
                a_dst[u] = val;
            }
        }

        // Load B (16x32 = 4 elems/thread, float4 coalesced along C_out!).
        uint gk = k_base + kr_b;
        threadgroup float *b_dst = sB + kr_b * 36u + nc0_b;
        uint gn_b = n_base + nc0_b;
        if (gk < K && w_vec4 && gn_b + 3u < C_out) {
            ulong q = (ulong(gk) * ulong(C_out) + ulong(gn_b)) >> 2;
            float4 wv = ((device const float4 *)weight)[q];
            b_dst[0] = wv.x; b_dst[1] = wv.y; b_dst[2] = wv.z; b_dst[3] = wv.w;
        } else if (gk < K) {
            ulong w_off = ulong(gk) * ulong(C_out) + ulong(gn_b);
            for (uint u = 0u; u < 4u; ++u) {
                b_dst[u] = (gn_b + u < C_out) ? weight[w_off + ulong(u)] : 0.0f;
            }
        } else {
            b_dst[0] = 0.0f; b_dst[1] = 0.0f; b_dst[2] = 0.0f; b_dst[3] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 fragA[4], fragB[2];
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(fragA[i], sA + (sg_m * 32u + i * 8u) * 20u + kk, 20ul);
            }
            simdgroup_load(fragB[0], sB + kk * 36u + (sg_n * 16u + 0u), 36ul);
            simdgroup_load(fragB[1], sB + kk * 36u + (sg_n * 16u + 8u), 36ul);
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], fragA[i], fragB[0], acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], fragA[i], fragB[1], acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        simdgroup_store(acc[i][0], smem + (sg_m * 32u + i * 8u) * 32u + (sg_n * 16u + 0u), 32ul);
        simdgroup_store(acc[i][1], smem + (sg_m * 32u + i * 8u) * 32u + (sg_n * 16u + 8u), 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col4 = (lid & 7u) * 4u;
    uint row0 = lid >> 3;
    uint gn0 = n_base + col4;
    float b0 = (has_bias && gn0 < C_out) ? bias[gn0] : 0.0f;
    float b1 = (has_bias && gn0 + 1u < C_out) ? bias[gn0 + 1u] : 0.0f;
    float b2 = (has_bias && gn0 + 2u < C_out) ? bias[gn0 + 2u] : 0.0f;
    float b3 = (has_bias && gn0 + 3u < C_out) ? bias[gn0 + 3u] : 0.0f;

    for (uint rr = 0u; rr < 4u; ++rr) {
        uint mr = row0 + rr * 16u;
        uint gm = m_base + mr;
        if (gm >= M) continue;
        uint s_off = mr * 32u + col4;
        ulong o_off = ulong(gm) * ulong(C_out) + ulong(gn0);
        if (out_vec4 && gn0 + 3u < C_out) {
            float4 r = float4(
                apply_conv_act(p.epi_act, smem[s_off + 0u] + b0),
                apply_conv_act(p.epi_act, smem[s_off + 1u] + b1),
                apply_conv_act(p.epi_act, smem[s_off + 2u] + b2),
                apply_conv_act(p.epi_act, smem[s_off + 3u] + b3));
            ((device float4 *)out)[o_off >> 2] = r;
        } else {
            if (gn0 < C_out)      out[o_off + 0ul] = apply_conv_act(p.epi_act, smem[s_off + 0u] + b0);
            if (gn0 + 1u < C_out) out[o_off + 1ul] = apply_conv_act(p.epi_act, smem[s_off + 1u] + b1);
            if (gn0 + 2u < C_out) out[o_off + 2ul] = apply_conv_act(p.epi_act, smem[s_off + 2u] + b2);
            if (gn0 + 3u < C_out) out[o_off + 3ul] = apply_conv_act(p.epi_act, smem[s_off + 3u] + b3);
        }
    }
}

// 32x32x16 simdgroup_float8x8 Conv3d kernel (4.75 KB smem, 100% active on C_out=32,
// 0 per-thread K-loop divs via simd_shuffle, float4/half4 coalesced x & weight loads).
// p.pad bits: 0 = x_al16, 1 = w_al16, 2 = out_al16.
// Threadgroup = (32, 4, 1) = 128 threads (2x2 simdgroups: each 16x16 = 2x2 of 8x8 tiles).
kernel void conv3d_sg_kernel(
    device const uchar *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant Conv3dParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float smem[1280]; // 5 KB: sA (32x20=640) + sB (16x36=576) = 1216; sC (32x32=1024)
    threadgroup uint4 sVcoord[32]; // (bn, od*sd, oh*sh, ow*sw)
    threadgroup float *sA = smem;
    threadgroup float *sB = smem + 640u;

    uint tx = tid.x;
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tx;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    uint c_in_g = p.C_in / p.groups;
    uint c_out_g = p.C_out / p.groups;
    uint hw_out = p.out_H * p.out_W;
    uint dhw_out = p.out_D * hw_out;
    uint M = p.N * dhw_out;
    uint kw_c = p.kW * c_in_g;
    uint khw_c = p.kH * kw_c;
    uint K = p.kD * khw_c;
    bool has_bias = (p.has_bias != 0u);
    bool x_f32 = (p.x_dtype == DTYPE_F32);
    bool x_f16 = (p.x_dtype == DTYPE_F16);
    bool w_f32 = (p.w_dtype == DTYPE_F32);
    bool w_f16 = (p.w_dtype == DTYPE_F16);
    bool x_vec4 = ((p.pad & 1u) != 0u) && ((c_in_g & 3u) == 0u) && ((p.C_in & 3u) == 0u) && (x_f32 || x_f16);
    bool w_vec4 = ((p.pad & 2u) != 0u) && ((c_out_g & 3u) == 0u) && ((p.C_out & 3u) == 0u) && (w_f32 || w_f16);
    device const float *xf = (device const float *)x;
    device const half *xh = (device const half *)x;
    device const float *wf = (device const float *)weight;
    device const half *wh = (device const half *)weight;

    for (uint g = tgid.z; g < p.groups; g += ntg.z) {
        uint ic_base = g * c_in_g;
        uint oc_base = g * c_out_g;

        for (uint m_base = tgid.y * 32u; m_base < M; m_base += ntg.y * 32u) {
            if (lid < 32u) {
                uint mi = m_base + lid;
                if (mi < M) {
                    uint bn = mi / dhw_out;
                    uint rem_d = mi - bn * dhw_out;
                    uint od = rem_d / hw_out;
                    uint rem_h = rem_d - od * hw_out;
                    uint oh = rem_h / p.out_W;
                    uint ow = rem_h - oh * p.out_W;
                    sVcoord[lid] = uint4(bn, od * p.sd, oh * p.sh, ow * p.sw);
                } else {
                    sVcoord[lid] = uint4(0xffffffffu, 0u, 0u, 0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint mr_a = lid >> 2;
            uint kc0_a = (lid & 3u) * 4u;
            uint4 vc = sVcoord[mr_a];
            uint kr_b = lid >> 3;
            uint nc0_b = (lid & 7u) * 4u;

            for (uint n_base = tgid.x * 32u; n_base < c_out_g; n_base += ntg.x * 32u) {
                simdgroup_float8x8 acc[2][2];
                acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint k_base = 0u; k_base < K; k_base += 16u) {
                    // Precompute 16 K-tile (kd*dd, kh*dh, kw*dw, ic) coords ONCE in lanes 0..15!
                    uint k_d = 0u, k_h = 0u, k_w = 0u, k_ic = 0u;
                    if (tx < 16u) {
                        uint ki_l = k_base + tx;
                        if (ki_l < K) {
                            uint kd = ki_l / khw_c;
                            uint rem_k = ki_l - kd * khw_c;
                            uint kh = rem_k / kw_c;
                            uint rem_w = rem_k - kh * kw_c;
                            uint kw = rem_w / c_in_g;
                            k_d = kd * p.dd;
                            k_h = kh * p.dh;
                            k_w = kw * p.dw;
                            k_ic = rem_w - kw * c_in_g;
                        }
                    }

                    // simd_shuffle is strictly outside per-lane vc.x branch -> 100% uniform active mask!
                    threadgroup float *a_dst = sA + mr_a * 20u + kc0_a;
                    if (x_vec4) {
                        uint ki = k_base + kc0_a;
                        uint kd_d = simd_shuffle(k_d, ushort(kc0_a));
                        uint kh_d = simd_shuffle(k_h, ushort(kc0_a));
                        uint kw_d = simd_shuffle(k_w, ushort(kc0_a));
                        uint ic0 = simd_shuffle(k_ic, ushort(kc0_a));
                        float4 v = float4(0.0f);
                        if (vc.x != 0xffffffffu && ki < K) {
                            uint id = vc.y + kd_d, ih = vc.z + kh_d, iw = vc.w + kw_d;
                            if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                                uint sdi = id - p.pd, shi = ih - p.ph, swi = iw - p.pw;
                                if (sdi < p.D && shi < p.H && swi < p.W) {
                                    ulong x_off =
                                        (((ulong(vc.x) * ulong(p.D) + ulong(sdi)) * ulong(p.H) + ulong(shi)) *
                                         ulong(p.W) + ulong(swi)) * ulong(p.C_in) + ulong(ic_base + ic0);
                                    v = x_f32 ? ((device const float4 *)x)[x_off >> 2]
                                              : float4(((device const half4 *)x)[x_off >> 2]);
                                }
                            }
                        }
                        a_dst[0] = v.x; a_dst[1] = v.y; a_dst[2] = v.z; a_dst[3] = v.w;
                    } else {
                        for (uint u = 0u; u < 4u; ++u) {
                            uint kl = kc0_a + u;
                            uint ki = k_base + kl;
                            uint kd_d = simd_shuffle(k_d, ushort(kl));
                            uint kh_d = simd_shuffle(k_h, ushort(kl));
                            uint kw_d = simd_shuffle(k_w, ushort(kl));
                            uint ic = simd_shuffle(k_ic, ushort(kl));
                            float aval = 0.0f;
                            if (vc.x != 0xffffffffu && ki < K) {
                                uint id = vc.y + kd_d, ih = vc.z + kh_d, iw = vc.w + kw_d;
                                if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                                    uint sdi = id - p.pd, shi = ih - p.ph, swi = iw - p.pw;
                                    if (sdi < p.D && shi < p.H && swi < p.W) {
                                        ulong x_off =
                                            (((ulong(vc.x) * ulong(p.D) + ulong(sdi)) * ulong(p.H) + ulong(shi)) *
                                             ulong(p.W) + ulong(swi)) * ulong(p.C_in) + ulong(ic_base + ic);
                                        aval = x_f32 ? xf[x_off] : (x_f16 ? float(xh[x_off]) : load_scalar_as_f32(x, p.x_dtype, x_off));
                                    }
                                }
                            }
                            a_dst[u] = aval;
                        }
                    }

                    uint gk = k_base + kr_b;
                    uint oc_l0 = n_base + nc0_b;
                    threadgroup float *b_dst = sB + kr_b * 36u + nc0_b;
                    if (gk < K && w_vec4 && oc_l0 + 3u < c_out_g) {
                        ulong w_off = ulong(gk) * ulong(p.C_out) + ulong(oc_base + oc_l0);
                        float4 wv = w_f32 ? ((device const float4 *)weight)[w_off >> 2]
                                          : float4(((device const half4 *)weight)[w_off >> 2]);
                        b_dst[0] = wv.x; b_dst[1] = wv.y; b_dst[2] = wv.z; b_dst[3] = wv.w;
                    } else if (gk < K) {
                        ulong w_row = ulong(gk) * ulong(p.C_out);
                        for (uint u = 0u; u < 4u; ++u) {
                            uint oc_l = oc_l0 + u;
                            if (oc_l < c_out_g) {
                                ulong w_off = w_row + ulong(oc_base + oc_l);
                                b_dst[u] = w_f32 ? wf[w_off] : (w_f16 ? float(wh[w_off]) : load_scalar_as_f32(weight, p.w_dtype, w_off));
                            } else {
                                b_dst[u] = 0.0f;
                            }
                        }
                    } else {
                        b_dst[0] = 0.0f; b_dst[1] = 0.0f; b_dst[2] = 0.0f; b_dst[3] = 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 16u; kk += 8u) {
                        simdgroup_float8x8 fragA[2], fragB[2];
                        simdgroup_load(fragA[0], sA + (sg_m * 16u + 0u) * 20u + kk, 20ul);
                        simdgroup_load(fragA[1], sA + (sg_m * 16u + 8u) * 20u + kk, 20ul);
                        simdgroup_load(fragB[0], sB + kk * 36u + (sg_n * 16u + 0u), 36ul);
                        simdgroup_load(fragB[1], sB + kk * 36u + (sg_n * 16u + 8u), 36ul);
                        simdgroup_multiply_accumulate(acc[0][0], fragA[0], fragB[0], acc[0][0]);
                        simdgroup_multiply_accumulate(acc[0][1], fragA[0], fragB[1], acc[0][1]);
                        simdgroup_multiply_accumulate(acc[1][0], fragA[1], fragB[0], acc[1][0]);
                        simdgroup_multiply_accumulate(acc[1][1], fragA[1], fragB[1], acc[1][1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                simdgroup_store(acc[0][0], smem + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32ul);
                simdgroup_store(acc[0][1], smem + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32ul);
                simdgroup_store(acc[1][0], smem + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32ul);
                simdgroup_store(acc[1][1], smem + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint col4 = (lid & 7u) * 4u;
                uint row0 = lid >> 3;
                uint oc_l0 = n_base + col4;
                float b0 = (has_bias && oc_l0 < c_out_g) ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc_base + oc_l0)) : 0.0f;
                float b1 = (has_bias && oc_l0 + 1u < c_out_g) ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc_base + oc_l0 + 1u)) : 0.0f;
                float b2 = (has_bias && oc_l0 + 2u < c_out_g) ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc_base + oc_l0 + 2u)) : 0.0f;
                float b3 = (has_bias && oc_l0 + 3u < c_out_g) ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc_base + oc_l0 + 3u)) : 0.0f;
                bool out_vec4 = ((p.pad & 4u) != 0u) && ((c_out_g & 3u) == 0u) && ((p.C_out & 3u) == 0u) &&
                                (p.out_dtype == DTYPE_F32 || p.out_dtype == DTYPE_F16);

                for (uint rr = 0u; rr < 2u; ++rr) {
                    uint mr = row0 + rr * 16u;
                    uint gm = m_base + mr;
                    if (gm >= M) continue;
                    ulong out_row = ulong(gm) * ulong(p.C_out);
                    uint s_off = mr * 32u + col4;
                    if (out_vec4 && oc_l0 + 3u < c_out_g) {
                        float4 r = float4(smem[s_off + 0u] + b0, smem[s_off + 1u] + b1,
                                          smem[s_off + 2u] + b2, smem[s_off + 3u] + b3);
                        ulong o_q = (out_row + ulong(oc_base + oc_l0)) >> 2;
                        if (p.out_dtype == DTYPE_F32) ((device float4 *)out)[o_q] = r;
                        else                          ((device half4 *)out)[o_q] = half4(r);
                    } else {
                        if (oc_l0 < c_out_g)      store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc_base + oc_l0),      smem[s_off + 0u] + b0);
                        if (oc_l0 + 1u < c_out_g) store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc_base + oc_l0 + 1u), smem[s_off + 1u] + b1);
                        if (oc_l0 + 2u < c_out_g) store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc_base + oc_l0 + 2u), smem[s_off + 2u] + b2);
                        if (oc_l0 + 3u < c_out_g) store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc_base + oc_l0 + 3u), smem[s_off + 3u] + b3);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// 32x64x16 simdgroup_float8x8 Sparse MoE Grouped GEMM (`HE_GROUPED_GEMM`) with vectorized float4/half4 tile loads!
// p.trans_b bits: 0 = trans_b, 1 = x_al16, 2 = w_al16, 3 = out_al16.
kernel void grouped_gemm_sg_kernel(
    device const uchar *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const uchar *offsets [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant GroupedGemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float smem[2048]; // sA (32x20=640) + sB (64x20=1280 or 16x68=1088); sC (32x64=2048)
    threadgroup float *sA = smem;
    threadgroup float *sB = smem + 640u;

    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tid.x;
    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;
    bool trans_b = (p.trans_b & 1u) != 0u;
    bool x_f32 = (p.x_dtype == DTYPE_F32);
    bool x_f16 = (p.x_dtype == DTYPE_F16);
    bool w_f32 = (p.w_dtype == DTYPE_F32);
    bool w_f16 = (p.w_dtype == DTYPE_F16);
    bool x_vec4 = ((p.trans_b & 2u) != 0u) && ((p.K & 3ul) == 0ul) && (x_f32 || x_f16);
    bool w_vec4 = ((p.trans_b & 4u) != 0u) && (trans_b ? ((p.K & 3ul) == 0ul) : ((p.N & 3ul) == 0ul)) && (w_f32 || w_f16);
    bool out_vec4 = ((p.trans_b & 8u) != 0u) && ((p.N & 3ul) == 0ul) && (p.out_dtype == DTYPE_F32 || p.out_dtype == DTYPE_F16);
    device const float *Xf = (device const float *)X;
    device const half *Xh = (device const half *)X;
    device const float *Wf = (device const float *)W;
    device const half *Wh = (device const half *)W;

    for (uint e = tgid.z; e < p.E; e += ntg.z) {
        long start_i = load_index_i64(offsets, p.off_dtype, ulong(e));
        long end_i = load_index_i64(offsets, p.off_dtype, ulong(e + 1u));
        if (start_i < 0l || end_i <= start_i) continue;
        ulong t_start = ulong(start_i);
        ulong t_end = (ulong(end_i) < p.total_tokens) ? ulong(end_i) : p.total_tokens;
        if (t_start >= t_end) continue;
        ulong expert_m = t_end - t_start;
        ulong w_base = ulong(e) * p.K * p.N;

        for (ulong m_rel = ulong(tgid.y) * 32ul; m_rel < expert_m; m_rel += ulong(ntg.y) * 32ul) {
            for (ulong n_base = ulong(tgid.x) * 64ul; n_base < p.N; n_base += ulong(ntg.x) * 64ul) {
                simdgroup_float8x8 acc[2][4];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (ulong k_base = 0ul; k_base < p.K; k_base += 16ul) {
                    // Load sA[32][20] (512 elems -> 4/thread, float4/half4 fast path).
                    uint ar = lid >> 2;
                    uint ak0 = (lid & 3u) * 4u;
                    ulong m_tok = t_start + m_rel + ulong(ar);
                    threadgroup float *a_dst = sA + ar * 20u + ak0;
                    if (m_tok < t_end && x_vec4 && k_base + ulong(ak0) + 3ul < p.K) {
                        ulong q = (m_tok * p.K + k_base + ulong(ak0)) >> 2;
                        float4 v = x_f32 ? ((device const float4 *)X)[q]
                                         : float4(((device const half4 *)X)[q]);
                        a_dst[0] = v.x; a_dst[1] = v.y; a_dst[2] = v.z; a_dst[3] = v.w;
                    } else if (m_tok < t_end) {
                        ulong base_a = m_tok * p.K + k_base + ulong(ak0);
                        for (uint u = 0u; u < 4u; ++u) {
                            a_dst[u] = (k_base + ulong(ak0 + u) < p.K)
                                ? (x_f32 ? Xf[base_a + ulong(u)] : (x_f16 ? float(Xh[base_a + ulong(u)]) : load_scalar_as_f32(X, p.x_dtype, base_a + ulong(u))))
                                : 0.0f;
                        }
                    } else {
                        a_dst[0] = 0.0f; a_dst[1] = 0.0f; a_dst[2] = 0.0f; a_dst[3] = 0.0f;
                    }

                    // Load sB (1024 elems -> 8/thread = 2x float4/half4 fast path).
                    if (!trans_b) {
                        uint kr = lid >> 3;
                        uint nc0 = (lid & 7u) * 8u;
                        ulong gk = k_base + ulong(kr);
                        threadgroup float *b_dst = sB + kr * 68u + nc0;
                        if (gk < p.K && w_vec4 && n_base + ulong(nc0) + 7ul < p.N) {
                            ulong q = (w_base + gk * p.N + n_base + ulong(nc0)) >> 2;
                            float4 v0 = w_f32 ? ((device const float4 *)W)[q] : float4(((device const half4 *)W)[q]);
                            float4 v1 = w_f32 ? ((device const float4 *)W)[q + 1ul] : float4(((device const half4 *)W)[q + 1ul]);
                            b_dst[0] = v0.x; b_dst[1] = v0.y; b_dst[2] = v0.z; b_dst[3] = v0.w;
                            b_dst[4] = v1.x; b_dst[5] = v1.y; b_dst[6] = v1.z; b_dst[7] = v1.w;
                        } else if (gk < p.K) {
                            ulong base_w = w_base + gk * p.N + n_base + ulong(nc0);
                            for (uint u = 0u; u < 8u; ++u) {
                                b_dst[u] = (n_base + ulong(nc0 + u) < p.N)
                                    ? (w_f32 ? Wf[base_w + ulong(u)] : (w_f16 ? float(Wh[base_w + ulong(u)]) : load_scalar_as_f32(W, p.w_dtype, base_w + ulong(u))))
                                    : 0.0f;
                            }
                        } else {
                            for (uint u = 0u; u < 8u; ++u) b_dst[u] = 0.0f;
                        }
                    } else {
                        uint nr = lid >> 1;
                        uint kc0 = (lid & 1u) * 8u;
                        ulong gn = n_base + ulong(nr);
                        threadgroup float *b_dst = sB + nr * 20u + kc0;
                        if (gn < p.N && w_vec4 && k_base + ulong(kc0) + 7ul < p.K) {
                            ulong q = (w_base + gn * p.K + k_base + ulong(kc0)) >> 2;
                            float4 v0 = w_f32 ? ((device const float4 *)W)[q] : float4(((device const half4 *)W)[q]);
                            float4 v1 = w_f32 ? ((device const float4 *)W)[q + 1ul] : float4(((device const half4 *)W)[q + 1ul]);
                            b_dst[0] = v0.x; b_dst[1] = v0.y; b_dst[2] = v0.z; b_dst[3] = v0.w;
                            b_dst[4] = v1.x; b_dst[5] = v1.y; b_dst[6] = v1.z; b_dst[7] = v1.w;
                        } else if (gn < p.N) {
                            ulong base_w = w_base + gn * p.K + k_base + ulong(kc0);
                            for (uint u = 0u; u < 8u; ++u) {
                                b_dst[u] = (k_base + ulong(kc0 + u) < p.K)
                                    ? (w_f32 ? Wf[base_w + ulong(u)] : (w_f16 ? float(Wh[base_w + ulong(u)]) : load_scalar_as_f32(W, p.w_dtype, base_w + ulong(u))))
                                    : 0.0f;
                            }
                        } else {
                            for (uint u = 0u; u < 8u; ++u) b_dst[u] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 16u; kk += 8u) {
                        simdgroup_float8x8 fragA[2], fragB[4];
                        simdgroup_load(fragA[0], sA + (sg_m * 16u + 0u) * 20u + kk, 20ul);
                        simdgroup_load(fragA[1], sA + (sg_m * 16u + 8u) * 20u + kk, 20ul);
                        for (uint j = 0u; j < 4u; ++j) {
                            uint n_off = sg_n * 32u + j * 8u;
                            if (!trans_b) simdgroup_load(fragB[j], sB + kk * 68u + n_off, 68ul, ulong2(0ul, 0ul), false);
                            else          simdgroup_load(fragB[j], sB + n_off * 20u + kk, 20ul, ulong2(0ul, 0ul), true);
                        }
                        for (uint i = 0u; i < 2u; ++i)
                            for (uint j = 0u; j < 4u; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], fragA[i], fragB[j], acc[i][j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc[i][j], smem + (sg_m * 16u + i * 8u) * 64u + (sg_n * 32u + j * 8u), 64ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint col4 = (lid & 15u) * 4u;
                uint row0 = lid >> 4;
                for (uint rr = 0u; rr < 4u; ++rr) {
                    uint mr = row0 + rr * 8u;
                    ulong m_tok = t_start + m_rel + ulong(mr);
                    if (m_tok >= t_end) continue;
                    ulong gn0 = n_base + ulong(col4);
                    uint s_off = mr * 64u + col4;
                    if (out_vec4 && gn0 + 3ul < p.N) {
                        float4 r = float4(smem[s_off + 0u], smem[s_off + 1u], smem[s_off + 2u], smem[s_off + 3u]);
                        ulong o_q = (m_tok * p.N + gn0) >> 2;
                        if (p.out_dtype == DTYPE_F32) ((device float4 *)Out)[o_q] = r;
                        else                          ((device half4 *)Out)[o_q] = half4(r);
                    } else {
                        for (uint u = 0u; u < 4u; ++u) {
                            ulong gn = gn0 + ulong(u);
                            if (gn < p.N) {
                                store_f32_as_scalar(Out, p.out_dtype, m_tok * p.N + gn, smem[s_off + u]);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
#endif // HEME_HAS_SIMDGROUP_MATRIX

// Non-simdgroup fallbacks for Conv2d, Conv3d, and Grouped GEMM (upgraded with 32-bit math).
kernel void implicit_gemm_conv2d_kernel(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Conv2dImplicitParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[32][17];
    threadgroup float sB[16][33];
    uint tx = tid.x, ty = tid.y, lid = ty * 16u + tx;
    ulong M = p.B * p.out_h * p.out_w;
    ulong K = p.kh * p.kw * p.C_in;
    ulong hw_out = p.out_h * p.out_w;
    ulong kw_c = p.kw * p.C_in;
    bool has_bias = (p.has_bias & 1u) != 0u;

    for (ulong m_base = ulong(tgid.y) * 32ul; m_base < M; m_base += ulong(ntg.y) * 32ul) {
        for (ulong n_base = ulong(tgid.x) * 32ul; n_base < p.C_out; n_base += ulong(ntg.x) * 32ul) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            for (ulong k_base = 0ul; k_base < K; k_base += 16ul) {
                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint idx = lid + pass * 256u;
                    uint mr = idx >> 4, kc = idx & 15u;
                    ulong m_idx = m_base + ulong(mr), k_idx = k_base + ulong(kc);
                    float val = 0.0f;
                    if (m_idx < M && k_idx < K) {
                        ulong b = m_idx / hw_out, rem_m = m_idx - b * hw_out;
                        ulong oh = rem_m / p.out_w, ow = rem_m - oh * p.out_w;
                        ulong ky = k_idx / kw_c, rem_k = k_idx - ky * kw_c;
                        ulong kx = rem_k / p.C_in, ic = rem_k - kx * p.C_in;
                        ulong iy = oh * p.stride_h + ky * p.dil_h;
                        ulong ix = ow * p.stride_w + kx * p.dil_w;
                        if (iy >= p.pad_h && ix >= p.pad_w) {
                            ulong sy = iy - p.pad_h, sx = ix - p.pad_w;
                            if (sy < p.H && sx < p.W) val = x[((b * p.H + sy) * p.W + sx) * p.C_in + ic];
                        }
                    }
                    sA[mr][kc] = val;
                }
                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint idx = lid + pass * 256u;
                    uint kr = idx >> 5, nc = idx & 31u;
                    ulong k_idx = k_base + ulong(kr), n_idx = n_base + ulong(nc);
                    sB[kr][nc] = (k_idx < K && n_idx < p.C_out) ? weight[k_idx * p.C_out + n_idx] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint mr0 = ty * 2u, nc0 = tx * 2u;
                for (uint kk = 0u; kk < 16u; ++kk) {
                    float a0 = sA[mr0][kk], a1 = sA[mr0 + 1u][kk];
                    float b0 = sB[kk][nc0], b1 = sB[kk][nc0 + 1u];
                    acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01);
                    acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            ulong m0 = m_base + ulong(ty * 2u), m1 = m0 + 1ul;
            ulong n0 = n_base + ulong(tx * 2u), n1 = n0 + 1ul;
            float b0 = (has_bias && n0 < p.C_out) ? bias[n0] : 0.0f;
            float b1 = (has_bias && n1 < p.C_out) ? bias[n1] : 0.0f;
            if (m0 < M) {
                if (n0 < p.C_out) out[m0 * p.C_out + n0] = apply_conv_act(p.epi_act, acc00 + b0);
                if (n1 < p.C_out) out[m0 * p.C_out + n1] = apply_conv_act(p.epi_act, acc01 + b1);
            }
            if (m1 < M) {
                if (n0 < p.C_out) out[m1 * p.C_out + n0] = apply_conv_act(p.epi_act, acc10 + b0);
                if (n1 < p.C_out) out[m1 * p.C_out + n1] = apply_conv_act(p.epi_act, acc11 + b1);
            }
        }
    }
}

kernel void conv3d_kernel(
    device const uchar *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant Conv3dParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[16][17];
    threadgroup float sB[16][33];
    uint tx = tid.x, ty = tid.y;
    uint c_in_g = p.C_in / p.groups, c_out_g = p.C_out / p.groups;
    uint hw_out = p.out_H * p.out_W, dhw_out = p.out_D * hw_out, M = p.N * dhw_out;
    uint kw_c = p.kW * c_in_g, khw_c = p.kH * kw_c, K = p.kD * khw_c;
    bool has_bias = (p.has_bias != 0u);

    for (uint g = tgid.z; g < p.groups; g += ntg.z) {
        uint ic_base = g * c_in_g, oc_base = g * c_out_g;
        for (uint m_base = tgid.y * 16u; m_base < M; m_base += ntg.y * 16u) {
            uint m_idx = m_base + ty;
            uint bn = 0u, od = 0u, oh = 0u, ow = 0u;
            if (m_idx < M) {
                bn = m_idx / dhw_out; uint rem_d = m_idx - bn * dhw_out;
                od = rem_d / hw_out; uint rem_h = rem_d - od * hw_out;
                oh = rem_h / p.out_W; ow = rem_h - oh * p.out_W;
            }
            for (uint n_base = tgid.x * 32u; n_base < c_out_g; n_base += ntg.x * 32u) {
                float acc0 = 0.0f, acc1 = 0.0f;
                uint oc0_local = n_base + tx, oc1_local = oc0_local + 16u;
                uint oc0 = oc_base + oc0_local, oc1 = oc_base + oc1_local;
                for (uint k_base = 0u; k_base < K; k_base += 16u) {
                    uint k_a = k_base + tx;
                    float aval = 0.0f;
                    if (m_idx < M && k_a < K) {
                        uint kd = k_a / khw_c, rem_k = k_a - kd * khw_c;
                        uint kh = rem_k / kw_c, rem_w = rem_k - kh * kw_c;
                        uint kw = rem_w / c_in_g, ic = rem_w - kw * c_in_g;
                        uint id = od * p.sd + kd * p.dd, ih = oh * p.sh + kh * p.dh, iw = ow * p.sw + kw * p.dw;
                        if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                            uint sdi = id - p.pd, shi = ih - p.ph, swi = iw - p.pw;
                            if (sdi < p.D && shi < p.H && swi < p.W) {
                                ulong x_off = (((ulong(bn) * ulong(p.D) + ulong(sdi)) * ulong(p.H) + ulong(shi)) *
                                               ulong(p.W) + ulong(swi)) * ulong(p.C_in) + ulong(ic_base + ic);
                                aval = load_scalar_as_f32(x, p.x_dtype, x_off);
                            }
                        }
                    }
                    sA[ty][tx] = aval;
                    uint k_b = k_base + ty;
                    float b0 = 0.0f, b1 = 0.0f;
                    if (k_b < K) {
                        if (oc0_local < c_out_g) b0 = load_scalar_as_f32(weight, p.w_dtype, ulong(k_b) * ulong(p.C_out) + ulong(oc0));
                        if (oc1_local < c_out_g) b1 = load_scalar_as_f32(weight, p.w_dtype, ulong(k_b) * ulong(p.C_out) + ulong(oc1));
                    }
                    sB[ty][tx] = b0; sB[ty][tx + 16u] = b1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint kk = 0u; kk < 16u; ++kk) {
                        float av = sA[ty][kk];
                        acc0 = fma(av, sB[kk][tx], acc0);
                        acc1 = fma(av, sB[kk][tx + 16u], acc1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (m_idx < M) {
                    ulong out_row = ulong(m_idx) * ulong(p.C_out);
                    if (oc0_local < c_out_g) {
                        float bv = has_bias ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc0)) : 0.0f;
                        store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc0), acc0 + bv);
                    }
                    if (oc1_local < c_out_g) {
                        float bv = has_bias ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc1)) : 0.0f;
                        store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc1), acc1 + bv);
                    }
                }
            }
        }
    }
}

kernel void grouped_gemm_kernel(
    device const uchar *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const uchar *offsets [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant GroupedGemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[16][17];
    threadgroup float sB[16][33];
    uint tx = tid.x, ty = tid.y;
    bool trans_b = (p.trans_b & 1u) != 0u;
    for (uint e = tgid.z; e < p.E; e += ntg.z) {
        long start_i = load_index_i64(offsets, p.off_dtype, ulong(e));
        long end_i = load_index_i64(offsets, p.off_dtype, ulong(e + 1u));
        if (start_i < 0l || end_i <= start_i) continue;
        ulong t_start = ulong(start_i);
        ulong t_end = (ulong(end_i) < p.total_tokens) ? ulong(end_i) : p.total_tokens;
        if (t_start >= t_end) continue;
        ulong expert_m = t_end - t_start;
        ulong w_base = ulong(e) * p.K * p.N;
        for (ulong m_rel = ulong(tgid.y) * 16ul; m_rel < expert_m; m_rel += ulong(ntg.y) * 16ul) {
            ulong m_tok = t_start + m_rel + ulong(ty);
            for (ulong n_base = ulong(tgid.x) * 32ul; n_base < p.N; n_base += ulong(ntg.x) * 32ul) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (ulong k_base = 0ul; k_base < p.K; k_base += 16ul) {
                    ulong k_a = k_base + ulong(tx);
                    sA[ty][tx] = (m_tok < t_end && k_a < p.K)
                        ? load_scalar_as_f32(X, p.x_dtype, m_tok * p.K + k_a) : 0.0f;
                    ulong k_b = k_base + ulong(ty);
                    ulong n0 = n_base + ulong(tx), n1 = n0 + 16ul;
                    float b0 = 0.0f, b1 = 0.0f;
                    if (k_b < p.K) {
                        if (n0 < p.N) b0 = load_scalar_as_f32(W, p.w_dtype, trans_b ? (w_base + n0 * p.K + k_b) : (w_base + k_b * p.N + n0));
                        if (n1 < p.N) b1 = load_scalar_as_f32(W, p.w_dtype, trans_b ? (w_base + n1 * p.K + k_b) : (w_base + k_b * p.N + n1));
                    }
                    sB[ty][tx] = b0; sB[ty][tx + 16u] = b1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint kk = 0u; kk < 16u; ++kk) {
                        float av = sA[ty][kk];
                        acc0 = fma(av, sB[kk][tx], acc0);
                        acc1 = fma(av, sB[kk][tx + 16u], acc1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (m_tok < t_end) {
                    ulong n0 = n_base + ulong(tx), n1 = n0 + 16ul;
                    if (n0 < p.N) store_f32_as_scalar(Out, p.out_dtype, m_tok * p.N + n0, acc0);
                    if (n1 < p.N) store_f32_as_scalar(Out, p.out_dtype, m_tok * p.N + n1, acc1);
                }
            }
        }
    }
}

// --- Zero-Barrier-Loop PagedAttention Decode Kernels (`HE_PAGED_ATTN`) ---

inline float sub_simd_sum(float v, uint width) {
    if (width >= 32u) v += simd_shuffle_xor(v, 16u);
    if (width >= 16u) v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Fast GQA KV-sharing vectorized PagedAttention decode kernel for Dh in {32, 64, 128} (F16/F32).
// Shares each half4/float4 K & V load across up to 4 Q heads, keeps Q in registers,
// processes 16 parallel token streams/TG for Dh=64 (2 toks/simdgroup), 4.25 KB smem, 0 loop barriers!
kernel void paged_attn_gqa_kernel(
    device const uchar *Q [[buffer(0)]],
    device const uchar *KV_pool [[buffer(1)]],
    device const uchar *meta [[buffer(2)]],
    device uchar *O [[buffer(3)]],
    constant PagedAttnParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sStreamM[32];
    threadgroup float sStreamL[32];
    threadgroup float4 sStreamO[256]; // Always exactly num_streams * lanes_per_tok == 256!

    uint tx = tid.x;
    uint ty = tid.y;
    uint lid = ty * 32u + tx;
    uint lanes_per_tok = p.Dh >> 2; // 8 (Dh=32), 16 (Dh=64), 32 (Dh=128)
    uint toks_per_sg = 32u / lanes_per_tok;
    uint sub_id = tx / lanes_per_tok;
    uint q_idx = tx & (lanes_per_tok - 1u);
    uint stream_id = ty * toks_per_sg + sub_id;
    uint num_streams = 8u * toks_per_sg;

    uint group = p.Hq / p.Hkv;
    uint g_tiles = (group + 3u) >> 2;
    uint total_x = p.Hkv * g_tiles;
    ulong kv_plane_quads = (ulong(p.Hkv) * ulong(p.block_size) * ulong(p.Dh)) >> 2;
    ulong kv_block_quads = 2ul * kv_plane_quads;
    bool q_f16 = (p.q_dtype == DTYPE_F16);
    bool kv_f16 = (p.kv_dtype == DTYPE_F16);
    bool out_al16 = (p.pad & 1u) != 0u;
    device const half4 *Qh4 = (device const half4 *)Q;
    device const float4 *Qf4 = (device const float4 *)Q;
    device const half4 *KVh4 = (device const half4 *)KV_pool;
    device const float4 *KVf4 = (device const float4 *)KV_pool;

    for (uint seq = tgid.y; seq < p.num_seqs; seq += ntg.y) {
        long ctx_i = load_index_i64(meta, p.meta_dtype, ulong(seq));
        uint max_ctx = p.max_blocks_per_seq * p.block_size;
        uint ctx_len = (ctx_i > 0l)
            ? ((ulong(ctx_i) < ulong(max_ctx)) ? uint(ctx_i) : max_ctx) : 0u;
        uint start_tok =
            (p.sliding_window > 0u && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0u;
        ulong meta_seq_base = ulong(p.num_seqs) + ulong(seq) * ulong(p.max_blocks_per_seq);

        for (uint gx = tgid.x; gx < total_x; gx += ntg.x) {
            uint h_kv = gx / g_tiles;
            uint g0 = (gx - h_kv * g_tiles) * 4u;
            uint g_cnt = min(4u, group - g0);
            uint h0 = h_kv * group + g0;

            // Load Q[h0..h0+g_cnt-1] * scale directly into lane registers!
            ulong q_base0 = (ulong(seq) * ulong(p.Hq) + ulong(h0)) * ulong(lanes_per_tok) + ulong(q_idx);
            float4 qr0 = (q_f16 ? float4(Qh4[q_base0]) : Qf4[q_base0]) * p.scale;
            float4 qr1 = (g_cnt > 1u) ? ((q_f16 ? float4(Qh4[q_base0 + ulong(lanes_per_tok)]) : Qf4[q_base0 + ulong(lanes_per_tok)]) * p.scale) : float4(0.0f);
            float4 qr2 = (g_cnt > 2u) ? ((q_f16 ? float4(Qh4[q_base0 + ulong(lanes_per_tok) * 2ul]) : Qf4[q_base0 + ulong(lanes_per_tok) * 2ul]) * p.scale) : float4(0.0f);
            float4 qr3 = (g_cnt > 3u) ? ((q_f16 ? float4(Qh4[q_base0 + ulong(lanes_per_tok) * 3ul]) : Qf4[q_base0 + ulong(lanes_per_tok) * 3ul]) * p.scale) : float4(0.0f);

            float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
            float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

            uint last_lblk = 0xffffffffu;
            long cached_pblk = -1l;
            ulong hkv_off_q = ulong(h_kv) * ulong(p.block_size) * ulong(lanes_per_tok);

            for (uint tok = start_tok + stream_id; tok < ctx_len; tok += num_streams) {
                uint lblk = tok / p.block_size;
                uint boff = tok - lblk * p.block_size;
                if (lblk != last_lblk) {
                    last_lblk = lblk;
                    cached_pblk = load_index_i64(meta, p.meta_dtype, meta_seq_base + ulong(lblk));
                }
                if (cached_pblk < 0l || ulong(cached_pblk) >= ulong(p.num_blocks)) continue;

                ulong k_q = ulong(cached_pblk) * kv_block_quads + hkv_off_q + ulong(boff) * ulong(lanes_per_tok) + ulong(q_idx);
                float4 kv_k = kv_f16 ? float4(KVh4[k_q]) : KVf4[k_q];
                float4 kv_v = kv_f16 ? float4(KVh4[k_q + kv_plane_quads]) : KVf4[k_q + kv_plane_quads];

                {
                    float sc = sub_simd_sum(dot(qr0, kv_k), lanes_per_tok);
                    float mn = fmax(m0, sc);
                    float al = (m0 == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m0 - mn);
                    float pv = exp(sc - mn);
                    l0 = l0 * al + pv; m0 = mn;
                    acc0 = fma(float4(pv), kv_v, acc0 * al);
                }
                if (g_cnt > 1u) {
                    float sc = sub_simd_sum(dot(qr1, kv_k), lanes_per_tok);
                    float mn = fmax(m1, sc);
                    float al = (m1 == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m1 - mn);
                    float pv = exp(sc - mn);
                    l1 = l1 * al + pv; m1 = mn;
                    acc1 = fma(float4(pv), kv_v, acc1 * al);
                }
                if (g_cnt > 2u) {
                    float sc = sub_simd_sum(dot(qr2, kv_k), lanes_per_tok);
                    float mn = fmax(m2, sc);
                    float al = (m2 == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m2 - mn);
                    float pv = exp(sc - mn);
                    l2 = l2 * al + pv; m2 = mn;
                    acc2 = fma(float4(pv), kv_v, acc2 * al);
                }
                if (g_cnt > 3u) {
                    float sc = sub_simd_sum(dot(qr3, kv_k), lanes_per_tok);
                    float mn = fmax(m3, sc);
                    float al = (m3 == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m3 - mn);
                    float pv = exp(sc - mn);
                    l3 = l3 * al + pv; m3 = mn;
                    acc3 = fma(float4(pv), kv_v, acc3 * al);
                }
            }

            // Reduce each Q head across `num_streams` using only 4.25 KB smem!
            for (uint g = 0u; g < g_cnt; ++g) {
                float mg = (g == 0u) ? m0 : ((g == 1u) ? m1 : ((g == 2u) ? m2 : m3));
                float lg = (g == 0u) ? l0 : ((g == 1u) ? l1 : ((g == 2u) ? l2 : l3));
                float4 ag = (g == 0u) ? acc0 : ((g == 1u) ? acc1 : ((g == 2u) ? acc2 : acc3));
                if (q_idx == 0u) {
                    sStreamM[stream_id] = mg;
                    sStreamL[stream_id] = lg;
                }
                sStreamO[lid] = ag;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lid < lanes_per_tok) {
                    float m_all = -INFINITY;
                    for (uint s = 0u; s < num_streams; ++s) {
                        if (sStreamL[s] > 0.0f) m_all = fmax(m_all, sStreamM[s]);
                    }
                    float l_all = 0.0f;
                    float4 o_all = float4(0.0f);
                    if (m_all != -INFINITY) {
                        for (uint s = 0u; s < num_streams; ++s) {
                            if (sStreamL[s] > 0.0f) {
                                float sw = exp(sStreamM[s] - m_all);
                                l_all += sStreamL[s] * sw;
                                o_all = fma(sStreamO[s * lanes_per_tok + lid], float4(sw), o_all);
                            }
                        }
                    }
                    float4 out_v = (l_all > 0.0f) ? (o_all / l_all) : float4(0.0f);
                    ulong o_q = (ulong(seq) * ulong(p.Hq) + ulong(h0 + g)) * ulong(lanes_per_tok) + ulong(lid);
                    if (out_al16 && (p.out_dtype == DTYPE_F32 || p.out_dtype == DTYPE_F16 || p.out_dtype == DTYPE_BF16)) {
                        store_f4_typed(O, p.out_dtype, o_q, out_v);
                    } else {
                        ulong o_e = o_q << 2;
                        store_f32_as_scalar(O, p.out_dtype, o_e + 0ul, out_v.x);
                        store_f32_as_scalar(O, p.out_dtype, o_e + 1ul, out_v.y);
                        store_f32_as_scalar(O, p.out_dtype, o_e + 2ul, out_v.z);
                        store_f32_as_scalar(O, p.out_dtype, o_e + 3ul, out_v.w);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void paged_attn_kernel(
    device const uchar *Q [[buffer(0)]],
    device const uchar *KV_pool [[buffer(1)]],
    device const uchar *meta [[buffer(2)]],
    device uchar *O [[buffer(3)]],
    constant PagedAttnParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[256];
    threadgroup float sWarpM[8];
    threadgroup float sWarpL[8];
    threadgroup float sWarpO[8][256];

    uint tx = tid.x;
    uint ty = tid.y;
    uint lid = ty * 32u + tx;
    uint group = p.Hq / p.Hkv;
    ulong kv_plane_stride = ulong(p.Hkv) * ulong(p.block_size) * ulong(p.Dh);
    ulong kv_block_stride = 2ul * kv_plane_stride;

    for (uint seq = tgid.y; seq < p.num_seqs; seq += ntg.y) {
        long ctx_i = load_index_i64(meta, p.meta_dtype, ulong(seq));
        uint max_ctx = p.max_blocks_per_seq * p.block_size;
        uint ctx_len = (ctx_i > 0l)
            ? ((ulong(ctx_i) < ulong(max_ctx)) ? uint(ctx_i) : max_ctx) : 0u;
        uint start_tok =
            (p.sliding_window > 0u && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0u;

        for (uint h = tgid.x; h < p.Hq; h += ntg.x) {
            uint h_kv = h / group;
            ulong q_base = (ulong(seq) * ulong(p.Hq) + ulong(h)) * ulong(p.Dh);

            if (lid < p.Dh) {
                sQ[lid] = load_scalar_as_f32(Q, p.q_dtype, q_base + ulong(lid)) * p.scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc[8];
            for (uint c = 0u; c < 8u; ++c) acc[c] = 0.0f;
            float m_w = -INFINITY;
            float l_w = 0.0f;

            // Zero threadgroup barriers inside the entire KV context loop!
            bool kv_f16 = (p.kv_dtype == DTYPE_F16);
            bool kv_f32 = (p.kv_dtype == DTYPE_F32);
            device const half *KVh = (device const half *)KV_pool;
            device const float *KVf = (device const float *)KV_pool;
            for (uint tok = start_tok + ty; tok < ctx_len; tok += 8u) {
                uint lblk = tok / p.block_size;
                uint boff = tok - lblk * p.block_size;
                long pblk_i = load_index_i64(
                    meta, p.meta_dtype,
                    ulong(p.num_seqs) + ulong(seq) * ulong(p.max_blocks_per_seq) + ulong(lblk));
                if (pblk_i < 0l || ulong(pblk_i) >= ulong(p.num_blocks)) continue;

                ulong off_in_plane = (ulong(h_kv) * ulong(p.block_size) + ulong(boff)) * ulong(p.Dh);
                ulong k_base = ulong(pblk_i) * kv_block_stride + off_in_plane;
                ulong v_base = k_base + kv_plane_stride;

                float dot = 0.0f;
                if (kv_f16) {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) dot = fma(sQ[d], float(KVh[k_base + ulong(d)]), dot);
                    }
                } else if (kv_f32) {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) dot = fma(sQ[d], KVf[k_base + ulong(d)], dot);
                    }
                } else {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) dot = fma(sQ[d], load_scalar_as_f32(KV_pool, p.kv_dtype, k_base + ulong(d)), dot);
                    }
                }
                float score = simd_sum(dot);
                float m_new = fmax(m_w, score);
                float al = (m_w == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_w - m_new);
                float pv = exp(score - m_new);
                l_w = l_w * al + pv;
                m_w = m_new;
                if (kv_f16) {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) acc[c] = fma(pv, float(KVh[v_base + ulong(d)]), acc[c] * al);
                    }
                } else if (kv_f32) {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) acc[c] = fma(pv, KVf[v_base + ulong(d)], acc[c] * al);
                    }
                } else {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) {
                            float vv = load_scalar_as_f32(KV_pool, p.kv_dtype, v_base + ulong(d));
                            acc[c] = fma(pv, vv, acc[c] * al);
                        }
                    }
                }
            }

            if (tx == 0u) {
                sWarpM[ty] = m_w;
                sWarpL[ty] = l_w;
            }
            for (uint c = 0u; c < 8u; ++c) {
                uint d = tx + c * 32u;
                if (d < p.Dh) sWarpO[ty][d] = acc[c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid < p.Dh) {
                float m_all = -INFINITY;
                for (uint w = 0u; w < 8u; ++w) {
                    if (sWarpL[w] > 0.0f) m_all = fmax(m_all, sWarpM[w]);
                }
                float l_all = 0.0f;
                float o_all = 0.0f;
                if (m_all != -INFINITY) {
                    for (uint w = 0u; w < 8u; ++w) {
                        if (sWarpL[w] > 0.0f) {
                            float scale_w = exp(sWarpM[w] - m_all);
                            l_all += sWarpL[w] * scale_w;
                            o_all = fma(sWarpO[w][lid], scale_w, o_all);
                        }
                    }
                }
                float out_v = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
                store_f32_as_scalar(O, p.out_dtype, q_base + ulong(lid), out_v);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// --- FlashAttention-2 Tiled simdgroup_matrix Forward & Backward (Dh = 32, 64, 128, 256) ---

#if HEME_HAS_SIMDGROUP_MATRIX

// Helper: load [Rows x Cols] tile from Q/K/V into threadgroup float buffer with float4/half4 vectorization.
inline void flash_load_tile(
    device const uchar *src, ulong base_off, ulong row_stride,
    uint row_start, uint max_rows, uint col_start,
    uint tile_rows, uint tile_cols, uint smem_stride,
    uint lid, uint num_threads, uint dtype, float scale_val, bool al16,
    threadgroup float *dst)
{
    if (al16 && (dtype == DTYPE_F32 || dtype == DTYPE_F16) &&
        ((tile_cols & 3u) == 0u) && ((col_start & 3u) == 0u) &&
        ((row_stride & 3ul) == 0ul) && ((base_off & 3ul) == 0ul)) {
        uint qcols = tile_cols >> 2;
        uint total_q = tile_rows * qcols;
        for (uint idx = lid; idx < total_q; idx += num_threads) {
            uint r = idx / qcols;
            uint cq = idx - r * qcols;
            uint gr = row_start + r;
            float4 v = float4(0.0f);
            if (gr < max_rows) {
                ulong q = (base_off + ulong(gr) * row_stride + ulong(col_start + (cq << 2))) >> 2;
                v = (dtype == DTYPE_F32)
                    ? (((device const float4 *)src)[q] * scale_val)
                    : (float4(((device const half4 *)src)[q]) * scale_val);
            }
            threadgroup float *o = dst + r * smem_stride + (cq << 2);
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
        return;
    }
    uint total = tile_rows * tile_cols;
    for (uint idx = lid; idx < total; idx += num_threads) {
        uint r = idx / tile_cols;
        uint c = idx - r * tile_cols;
        uint gr = row_start + r;
        float v = 0.0f;
        if (gr < max_rows) {
            v = load_scalar_as_f32(src, dtype, base_off + ulong(gr) * row_stride + ulong(col_start + c)) * scale_val;
        }
        dst[r * smem_stride + c] = v;
    }
}

inline bool flash_load_tile_chk(
    device const uchar *src, ulong base_off, ulong row_stride,
    uint row_start, uint max_rows, uint col_start,
    uint tile_rows, uint tile_cols, uint smem_stride,
    uint lid, uint num_threads, uint dtype, bool al16,
    threadgroup float *dst)
{
    bool nonfinite = false;
    if (al16 && (dtype == DTYPE_F32 || dtype == DTYPE_F16) &&
        ((tile_cols & 3u) == 0u) && ((col_start & 3u) == 0u) &&
        ((row_stride & 3ul) == 0ul) && ((base_off & 3ul) == 0ul)) {
        uint qcols = tile_cols >> 2;
        uint total_q = tile_rows * qcols;
        for (uint idx = lid; idx < total_q; idx += num_threads) {
            uint r = idx / qcols;
            uint cq = idx - r * qcols;
            uint gr = row_start + r;
            float4 v = float4(0.0f);
            if (gr < max_rows) {
                ulong q = (base_off + ulong(gr) * row_stride + ulong(col_start + (cq << 2))) >> 2;
                v = (dtype == DTYPE_F32)
                    ? ((device const float4 *)src)[q]
                    : float4(((device const half4 *)src)[q]);
                if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
                    nonfinite = true;
                }
            }
            threadgroup float *o = dst + r * smem_stride + (cq << 2);
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
        return nonfinite;
    }
    uint total = tile_rows * tile_cols;
    for (uint idx = lid; idx < total; idx += num_threads) {
        uint r = idx / tile_cols;
        uint c = idx - r * tile_cols;
        uint gr = row_start + r;
        float v = 0.0f;
        if (gr < max_rows) {
            v = load_scalar_as_f32(src, dtype, base_off + ulong(gr) * row_stride + ulong(col_start + c));
            if (!isfinite(v)) nonfinite = true;
        }
        dst[r * smem_stride + c] = v;
    }
    return nonfinite;
}

// Low-register simdgroup_float8x8 FlashAttention-2 Forward for Dh = 32, 64, 128.
// Lane-distributed m_lane/l_lane (saves 22 regs/thread!), streamed 1-tile p_frag (saves 8 regs!),
// hoisted mask tile-skip with early break, vectorized O store epilogue.
// Threadgroup = (32, 4, 1) = 128 threads, Br = 32 (8 rows/simdgroup), Bc = 32.
template <uint Dh, uint Dtile>
inline void flash_attn_fwd_sg_impl(
    device const uchar *Q,
    device const uchar *K,
    device const uchar *V,
    device const float *scale_ptr,
    device const uchar *mask,
    device uchar *O,
    device float *LSE,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup float *smem)
{
    constexpr uint Br = 32u;
    constexpr uint Bc = 32u;
    constexpr uint Dchunks = Dh / Dtile;
    constexpr uint KVStride = Dtile + 4u;
    constexpr uint PStride = 36u;

    uint tx = tid.x;
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tx;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    bool save_lse = (p.flags & 4u) != 0u;
    bool qkv_al16 = (p.flags & 8u) != 0u;
    bool out_al16 = (p.flags & 16u) != 0u;
    bool mask_f32 = (p.mask_dtype == DTYPE_F32);
    bool mask_f16 = (p.mask_dtype == DTYPE_F16);
    device const float *mask_f = (device const float *)mask;
    device const half *mask_h = (device const half *)mask;

    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    threadgroup float *sKV = smem;
    threadgroup float *sP = smem + Bc * KVStride;
    threadgroup float *sDiag = sP + Br * PStride;
    threadgroup float *sAlpha = sDiag + 256u;
    threadgroup uint *sAny = (threadgroup uint *)(sAlpha + 32u);
    threadgroup uint *sVBad = sAny + 4u;
    threadgroup float *sDiag_sg = sDiag + sg_id * 64u;
    threadgroup float *sAlpha_sg = sAlpha + sg_id * 8u;

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                // 1) Load Q * scale in Dtile chunks -> simdgroup_float8x8 q_frag[Dh/8].
                simdgroup_float8x8 q_frag[Dh / 8u];
                for (uint dc = 0u; dc < Dchunks; ++dc) {
                    flash_load_tile(Q, q_head_base, q_row_stride, q_base, p.Tq, dc * Dtile,
                                    Br, Dtile, KVStride, lid, 128u, p.q_dtype, scale, qkv_al16, sKV);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint d = 0u; d < Dtile / 8u; ++d) {
                        simdgroup_load(q_frag[dc * (Dtile / 8u) + d],
                                       sKV + (sg_id * 8u) * KVStride + d * 8u, ulong(KVStride));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                sDiag_sg[tx] = 0.0f;
                sDiag_sg[tx + 32u] = 0.0f;
                if (lid == 0u) sVBad[0] = 0u;

                simdgroup_float8x8 o_acc[Dh / 8u];
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                float m_lane = -INFINITY;
                float l_lane = 0.0f;
                bool o_has_data = false;
                bool o_nonfinite = false;

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < 8u; ++r) {
                                uint qr = q_base + sg_id * 8u + r;
                                if (qr < p.Tq) {
                                    ulong moff = ((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col);
                                    float mv = mask_f32 ? mask_f[moff]
                                                        : (mask_f16 ? float(mask_h[moff])
                                                                    : load_scalar_as_f32(mask, p.mask_dtype, moff));
                                    if (mv != -INFINITY) { any_w = true; break; }
                                }
                            }
                        }
                        if (!tg_any_sgs(any_w, tx, sg_id, 4u, sAny)) continue;
                    }

                    // 2) S = Q_sg @ K_tile^T (8 x 32 = 4 tiles of 8x8).
                    simdgroup_float8x8 s_acc[4];
                    s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    s_acc[2] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    s_acc[3] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        flash_load_tile(K, kv_base, kv_row_stride, k0, p.Tk, dc * Dtile,
                                        Bc, Dtile, KVStride, lid, 128u, p.q_dtype, 1.0f, qkv_al16, sKV);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint d = 0u; d < Dtile / 8u; ++d) {
                            simdgroup_float8x8 qf = q_frag[dc * (Dtile / 8u) + d];
                            for (uint kb = 0u; kb < 4u; ++kb) {
                                simdgroup_float8x8 kf;
                                simdgroup_load(kf, sKV + (kb * 8u) * KVStride + d * 8u,
                                               ulong(KVStride), ulong2(0ul, 0ul), true);
                                simdgroup_multiply_accumulate(s_acc[kb], qf, kf, s_acc[kb]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint kb = 0u; kb < 4u; ++kb) {
                        simdgroup_store(s_acc[kb], sP + (sg_id * 8u) * PStride + kb * 8u, ulong(PStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // 3) Online softmax over this simdgroup's 8 rows (lane-distributed m/l, 0 TG barriers!).
                    uint k_col = k0 + tx;
                    bool need_rescale = false;
                    bool any_nonfinite = false;
                    for (uint r = 0u; r < 8u; ++r) {
                        uint lr = sg_id * 8u + r;
                        uint qr = q_base + lr;
                        float sv = -INFINITY;
                        if (qr < p.Tq && k_col < p.Tk) {
                            float s_val = sP[lr * PStride + tx];
                            float mv = 0.0f;
                            if (has_mask) {
                                ulong moff = ((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col);
                                mv = mask_f32 ? mask_f[moff]
                                              : (mask_f16 ? float(mask_h[moff])
                                                          : load_scalar_as_f32(mask, p.mask_dtype, moff));
                            }
                            sv = (mv != -INFINITY) ? (s_val + mv) : -INFINITY;
                        }
                        float m_old = simd_broadcast(m_lane, ushort(r));
                        float l_old = simd_broadcast(l_lane, ushort(r));
                        float tmax = simd_max_nan(sv);
                        float m_new = heme_max_nan(m_old, tmax);
                        float al = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);
                        float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);
                        float l_new = l_old * al + simd_sum(pv);
                        if (tx == r) { m_lane = m_new; l_lane = l_new; }
                        if (tx == 0u) { sAlpha_sg[r] = al; sDiag_sg[r * 9u] = al; }
                        if (al != 1.0f) need_rescale = true;
                        if ((m_new != -INFINITY && !isfinite(m_new)) || !isfinite(al) || !isfinite(l_new)) {
                            any_nonfinite = true;
                        }
                        sP[lr * PStride + tx] = pv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // 4) Rescale register-resident o_acc with ZERO threadgroup barriers!
                    if (o_has_data && need_rescale) {
                        if (!any_nonfinite && !o_nonfinite) {
                            simdgroup_float8x8 d_frag;
                            simdgroup_load(d_frag, sDiag_sg, 8ul);
                            for (uint d = 0u; d < Dh / 8u; ++d) {
                                simdgroup_float8x8 tmp;
                                simdgroup_multiply(tmp, d_frag, o_acc[d]);
                                o_acc[d] = tmp;
                            }
                        } else {
                            uint r0 = tx >> 3;
                            uint c0 = tx & 7u;
                            float a0 = sAlpha_sg[r0], a4 = sAlpha_sg[r0 + 4u];
                            for (uint d = 0u; d < Dh / 8u; ++d) {
                                simdgroup_store(o_acc[d], sDiag_sg, 8ul);
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                sDiag_sg[r0 * 8u + c0] *= a0;
                                sDiag_sg[(r0 + 4u) * 8u + c0] *= a4;
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                simdgroup_load(o_acc[d], sDiag_sg, 8ul);
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            sDiag_sg[tx] = 0.0f;
                            sDiag_sg[tx + 32u] = 0.0f;
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    o_has_data = true;

                    // 5) Stream P fragments 1 tile at a time and accumulate O_sg += P_sg @ V_tile!
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        bool v_bad = flash_load_tile_chk(V, kv_base, kv_row_stride, k0, p.Tk, dc * Dtile,
                                                         Bc, Dtile, KVStride, lid, 128u, p.q_dtype, qkv_al16, sKV);
                        if (simd_any(v_bad) && tx == 0u) sVBad[0] = 1u;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sVBad[0] != 0u) o_nonfinite = true;

                        for (uint kb = 0u; kb < 4u; ++kb) {
                            simdgroup_float8x8 pf;
                            simdgroup_load(pf, sP + (sg_id * 8u) * PStride + kb * 8u, ulong(PStride));
                            for (uint d = 0u; d < Dtile / 8u; ++d) {
                                simdgroup_float8x8 vf;
                                simdgroup_load(vf, sKV + (kb * 8u) * KVStride + d * 8u, ulong(KVStride));
                                uint d_reg = dc * (Dtile / 8u) + d;
                                simdgroup_multiply_accumulate(o_acc[d_reg], pf, vf, o_acc[d_reg]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                // 6) Epilogue: normalize by 1/l_i and store O (vectorized float4/half4!) & optional LSE.
                bool o_vec4 = out_al16 && ((q_head_base & 3ul) == 0ul) && ((q_row_stride & 3ul) == 0ul) &&
                              (p.out_dtype == DTYPE_F32 || p.out_dtype == DTYPE_F16 || p.out_dtype == DTYPE_BF16);
                for (uint dc = 0u; dc < Dchunks; ++dc) {
                    uint d_off = dc * Dtile;
                    for (uint d = 0u; d < Dtile / 8u; ++d) {
                        simdgroup_store(o_acc[dc * (Dtile / 8u) + d],
                                        sKV + (sg_id * 8u) * KVStride + d * 8u, ulong(KVStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 8u; ++r) {
                        uint qr = q_base + sg_id * 8u + r;
                        if (qr < p.Tq) {
                            float l_val = simd_broadcast(l_lane, ushort(r));
                            float inv_l = (l_val == 0.0f) ? 0.0f : (1.0f / l_val);
                            ulong o_off = q_head_base + ulong(qr) * q_row_stride + ulong(d_off);
                            uint s_row = (sg_id * 8u + r) * KVStride;
                            if (o_vec4) {
                                uint qcols = Dtile >> 2;
                                if (tx < qcols) {
                                    uint dl = tx << 2;
                                    float4 ov = float4(sKV[s_row + dl + 0u], sKV[s_row + dl + 1u],
                                                       sKV[s_row + dl + 2u], sKV[s_row + dl + 3u]) * inv_l;
                                    store_f4_typed(O, p.out_dtype, (o_off >> 2) + ulong(tx), ov);
                                }
                            } else {
                                for (uint c = 0u; c < Dtile / 32u; ++c) {
                                    uint dl = tx + c * 32u;
                                    store_f32_as_scalar(O, p.out_dtype, o_off + ulong(dl),
                                                        sKV[s_row + dl] * inv_l);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (save_lse && tx < 8u) {
                    uint qr = q_base + sg_id * 8u + tx;
                    if (qr < p.Tq) {
                        LSE[bh_tq + ulong(qr)] = (l_lane == 0.0f) ? -INFINITY : (m_lane + log(l_lane));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_fwd_sg_d32_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float smem[2624];
    flash_attn_fwd_sg_impl<32u, 32u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, smem);
}

kernel void flash_attn_fwd_sg_d64_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float smem[3648];
    flash_attn_fwd_sg_impl<64u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, smem);
}

kernel void flash_attn_fwd_sg_d128_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float smem[3648];
    flash_attn_fwd_sg_impl<128u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, smem);
}

// Helpers for native FP16 simdgroup_half8x8 -> FP32 FlashAttention-2 Forward (2x M4 matrix throughput!).
inline void flash_load_tile_h16(
    device const uchar *src, ulong base_off, ulong row_stride,
    uint row_start, uint max_rows, uint col_start,
    uint tile_rows, uint tile_cols, uint smem_stride,
    uint lid, uint num_threads, bool al16,
    threadgroup half *dst)
{
    if (al16 && ((tile_cols & 3u) == 0u) && ((col_start & 3u) == 0u) &&
        ((row_stride & 3ul) == 0ul) && ((base_off & 3ul) == 0ul)) {
        uint qcols = tile_cols >> 2;
        uint total_q = tile_rows * qcols;
        for (uint idx = lid; idx < total_q; idx += num_threads) {
            uint r = idx / qcols;
            uint cq = idx - r * qcols;
            uint gr = row_start + r;
            half4 v = half4(half(0.0f));
            if (gr < max_rows) {
                ulong q = (base_off + ulong(gr) * row_stride + ulong(col_start + (cq << 2))) >> 2;
                v = ((device const half4 *)src)[q];
            }
            threadgroup half *o = dst + r * smem_stride + (cq << 2);
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
        return;
    }
    uint total = tile_rows * tile_cols;
    device const half *sh = (device const half *)src;
    for (uint idx = lid; idx < total; idx += num_threads) {
        uint r = idx / tile_cols;
        uint c = idx - r * tile_cols;
        uint gr = row_start + r;
        dst[r * smem_stride + c] = (gr < max_rows)
            ? sh[base_off + ulong(gr) * row_stride + ulong(col_start + c)]
            : half(0.0f);
    }
}

inline bool flash_load_tile_h16_chk(
    device const uchar *src, ulong base_off, ulong row_stride,
    uint row_start, uint max_rows, uint col_start,
    uint tile_rows, uint tile_cols, uint smem_stride,
    uint lid, uint num_threads, bool al16,
    threadgroup half *dst)
{
    bool nonfinite = false;
    if (al16 && ((tile_cols & 3u) == 0u) && ((col_start & 3u) == 0u) &&
        ((row_stride & 3ul) == 0ul) && ((base_off & 3ul) == 0ul)) {
        uint qcols = tile_cols >> 2;
        uint total_q = tile_rows * qcols;
        for (uint idx = lid; idx < total_q; idx += num_threads) {
            uint r = idx / qcols;
            uint cq = idx - r * qcols;
            uint gr = row_start + r;
            half4 v = half4(half(0.0f));
            if (gr < max_rows) {
                ulong q = (base_off + ulong(gr) * row_stride + ulong(col_start + (cq << 2))) >> 2;
                v = ((device const half4 *)src)[q];
                if (!isfinite(float(v.x)) || !isfinite(float(v.y)) ||
                    !isfinite(float(v.z)) || !isfinite(float(v.w))) {
                    nonfinite = true;
                }
            }
            threadgroup half *o = dst + r * smem_stride + (cq << 2);
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
        return nonfinite;
    }
    uint total = tile_rows * tile_cols;
    device const half *sh = (device const half *)src;
    for (uint idx = lid; idx < total; idx += num_threads) {
        uint r = idx / tile_cols;
        uint c = idx - r * tile_cols;
        uint gr = row_start + r;
        half v = half(0.0f);
        if (gr < max_rows) {
            v = sh[base_off + ulong(gr) * row_stride + ulong(col_start + c)];
            if (!isfinite(float(v))) nonfinite = true;
        }
        dst[r * smem_stride + c] = v;
    }
    return nonfinite;
}

template <uint Dh, uint Dtile>
inline void flash_attn_fwd_sg_f16_impl(
    device const uchar *Q,
    device const uchar *K,
    device const uchar *V,
    device const float *scale_ptr,
    device const uchar *mask,
    device uchar *O,
    device float *LSE,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup half *sKV,
    threadgroup half *sPh,
    threadgroup float *sFloat)
{
    constexpr uint Br = 32u;
    constexpr uint Bc = 32u;
    constexpr uint Dchunks = Dh / Dtile;
    constexpr uint KVStride = Dtile + 8u;
    constexpr uint PStride = 36u;
    constexpr uint PhStride = 40u;

    uint tx = tid.x;
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tx;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    bool save_lse = (p.flags & 4u) != 0u;
    bool qkv_al16 = (p.flags & 8u) != 0u;
    bool out_al16 = (p.flags & 16u) != 0u;
    bool mask_f32 = (p.mask_dtype == DTYPE_F32);
    bool mask_f16 = (p.mask_dtype == DTYPE_F16);
    device const float *mask_f = (device const float *)mask;
    device const half *mask_h = (device const half *)mask;

    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    threadgroup float *sS = sFloat; // 32 * 36 = 1152 floats
    threadgroup float *sDiag = sS + Br * PStride; // 256 floats
    threadgroup float *sAlpha = sDiag + 256u; // 32 floats
    threadgroup uint *sAny = (threadgroup uint *)(sAlpha + 32u);
    threadgroup uint *sVBad = sAny + 4u;
    threadgroup float *sDiag_sg = sDiag + sg_id * 64u;
    threadgroup float *sAlpha_sg = sAlpha + sg_id * 8u;

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                // 1) Load raw FP16 Q directly into simdgroup_half8x8 q_frag[Dh/8] (zero extra rounding!).
                simdgroup_half8x8 q_frag[Dh / 8u];
                for (uint dc = 0u; dc < Dchunks; ++dc) {
                    flash_load_tile_h16(Q, q_head_base, q_row_stride, q_base, p.Tq, dc * Dtile,
                                        Br, Dtile, KVStride, lid, 128u, qkv_al16, sKV);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint d = 0u; d < Dtile / 8u; ++d) {
                        simdgroup_load(q_frag[dc * (Dtile / 8u) + d],
                                       sKV + (sg_id * 8u) * KVStride + d * 8u, ulong(KVStride));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                sDiag_sg[tx] = 0.0f;
                sDiag_sg[tx + 32u] = 0.0f;
                if (lid == 0u) sVBad[0] = 0u;

                simdgroup_float8x8 o_acc[Dh / 8u];
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                float m_lane = -INFINITY;
                float l_lane = 0.0f;
                bool o_has_data = false;
                bool o_nonfinite = false;

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < 8u; ++r) {
                                uint qr = q_base + sg_id * 8u + r;
                                if (qr < p.Tq) {
                                    ulong moff = ((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col);
                                    float mv = mask_f32 ? mask_f[moff]
                                                        : (mask_f16 ? float(mask_h[moff])
                                                                    : load_scalar_as_f32(mask, p.mask_dtype, moff));
                                    if (mv != -INFINITY) { any_w = true; break; }
                                }
                            }
                        }
                        if (!tg_any_sgs(any_w, tx, sg_id, 4u, sAny)) continue;
                    }

                    // 2) S = Q_sg(half) @ K_tile(half)^T -> FP32 accumulate!
                    simdgroup_float8x8 s_acc[4];
                    s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    s_acc[2] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    s_acc[3] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        flash_load_tile_h16(K, kv_base, kv_row_stride, k0, p.Tk, dc * Dtile,
                                            Bc, Dtile, KVStride, lid, 128u, qkv_al16, sKV);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint d = 0u; d < Dtile / 8u; ++d) {
                            simdgroup_half8x8 qf = q_frag[dc * (Dtile / 8u) + d];
                            for (uint kb = 0u; kb < 4u; ++kb) {
                                simdgroup_half8x8 kf;
                                simdgroup_load(kf, sKV + (kb * 8u) * KVStride + d * 8u,
                                               ulong(KVStride), ulong2(0ul, 0ul), true);
                                simdgroup_multiply_accumulate(s_acc[kb], qf, kf, s_acc[kb]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint kb = 0u; kb < 4u; ++kb) {
                        simdgroup_store(s_acc[kb], sS + (sg_id * 8u) * PStride + kb * 8u, ulong(PStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // 3) Online softmax in FP32, scale applied in FP32, store P in FP16 sPh!
                    uint k_col = k0 + tx;
                    bool need_rescale = false;
                    bool any_nonfinite = false;
                    for (uint r = 0u; r < 8u; ++r) {
                        uint lr = sg_id * 8u + r;
                        uint qr = q_base + lr;
                        float sv = -INFINITY;
                        if (qr < p.Tq && k_col < p.Tk) {
                            float s_val = sS[lr * PStride + tx] * scale;
                            float mv = 0.0f;
                            if (has_mask) {
                                ulong moff = ((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col);
                                mv = mask_f32 ? mask_f[moff]
                                              : (mask_f16 ? float(mask_h[moff])
                                                          : load_scalar_as_f32(mask, p.mask_dtype, moff));
                            }
                            sv = (mv != -INFINITY) ? (s_val + mv) : -INFINITY;
                        }
                        float m_old = simd_broadcast(m_lane, ushort(r));
                        float l_old = simd_broadcast(l_lane, ushort(r));
                        float tmax = simd_max_nan(sv);
                        float m_new = heme_max_nan(m_old, tmax);
                        float al = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);
                        float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);
                        float l_new = l_old * al + simd_sum(pv);
                        if (tx == r) { m_lane = m_new; l_lane = l_new; }
                        if (tx == 0u) { sAlpha_sg[r] = al; sDiag_sg[r * 9u] = al; }
                        if (al != 1.0f) need_rescale = true;
                        if ((m_new != -INFINITY && !isfinite(m_new)) || !isfinite(al) || !isfinite(l_new)) {
                            any_nonfinite = true;
                        }
                        sPh[lr * PhStride + tx] = half(pv);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // 4) Exact FP32 rescaling of register-resident o_acc!
                    if (o_has_data && need_rescale) {
                        if (!any_nonfinite && !o_nonfinite) {
                            simdgroup_float8x8 d_frag;
                            simdgroup_load(d_frag, sDiag_sg, 8ul);
                            for (uint d = 0u; d < Dh / 8u; ++d) {
                                simdgroup_float8x8 tmp;
                                simdgroup_multiply(tmp, d_frag, o_acc[d]);
                                o_acc[d] = tmp;
                            }
                        } else {
                            uint r0 = tx >> 3;
                            uint c0 = tx & 7u;
                            float a0 = sAlpha_sg[r0], a4 = sAlpha_sg[r0 + 4u];
                            for (uint d = 0u; d < Dh / 8u; ++d) {
                                simdgroup_store(o_acc[d], sDiag_sg, 8ul);
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                sDiag_sg[r0 * 8u + c0] *= a0;
                                sDiag_sg[(r0 + 4u) * 8u + c0] *= a4;
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                simdgroup_load(o_acc[d], sDiag_sg, 8ul);
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            sDiag_sg[tx] = 0.0f;
                            sDiag_sg[tx + 32u] = 0.0f;
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    o_has_data = true;

                    // 5) O_sg(float) += P_sg(half) @ V_tile(half) with 1-tile streamed p_frag!
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        bool v_bad = flash_load_tile_h16_chk(V, kv_base, kv_row_stride, k0, p.Tk, dc * Dtile,
                                                             Bc, Dtile, KVStride, lid, 128u, qkv_al16, sKV);
                        if (simd_any(v_bad) && tx == 0u) sVBad[0] = 1u;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sVBad[0] != 0u) o_nonfinite = true;

                        for (uint kb = 0u; kb < 4u; ++kb) {
                            simdgroup_half8x8 pf;
                            simdgroup_load(pf, sPh + (sg_id * 8u) * PhStride + kb * 8u, ulong(PhStride));
                            for (uint d = 0u; d < Dtile / 8u; ++d) {
                                simdgroup_half8x8 vf;
                                simdgroup_load(vf, sKV + (kb * 8u) * KVStride + d * 8u, ulong(KVStride));
                                uint d_reg = dc * (Dtile / 8u) + d;
                                simdgroup_multiply_accumulate(o_acc[d_reg], pf, vf, o_acc[d_reg]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                // 6) Epilogue: store FP32 o_acc in 32-col chunks through sS -> normalize & store O!
                bool o_vec4 = out_al16 && ((q_head_base & 3ul) == 0ul) && ((q_row_stride & 3ul) == 0ul) &&
                              (p.out_dtype == DTYPE_F32 || p.out_dtype == DTYPE_F16 || p.out_dtype == DTYPE_BF16);
                for (uint d_sub = 0u; d_sub < Dh; d_sub += 32u) {
                    for (uint d = 0u; d < 4u; ++d) {
                        simdgroup_store(o_acc[(d_sub >> 3) + d],
                                        sS + (sg_id * 8u) * PStride + d * 8u, ulong(PStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 8u; ++r) {
                        uint qr = q_base + sg_id * 8u + r;
                        if (qr < p.Tq) {
                            float l_val = simd_broadcast(l_lane, ushort(r));
                            float inv_l = (l_val == 0.0f) ? 0.0f : (1.0f / l_val);
                            ulong o_off = q_head_base + ulong(qr) * q_row_stride + ulong(d_sub);
                            uint s_row = (sg_id * 8u + r) * PStride;
                            if (o_vec4) {
                                if (tx < 8u) {
                                    uint dl = tx << 2;
                                    float4 ov = float4(sS[s_row + dl + 0u], sS[s_row + dl + 1u],
                                                       sS[s_row + dl + 2u], sS[s_row + dl + 3u]) * inv_l;
                                    store_f4_typed(O, p.out_dtype, (o_off >> 2) + ulong(tx), ov);
                                }
                            } else {
                                store_f32_as_scalar(O, p.out_dtype, o_off + ulong(tx), sS[s_row + tx] * inv_l);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (save_lse && tx < 8u) {
                    uint qr = q_base + sg_id * 8u + tx;
                    if (qr < p.Tq) {
                        LSE[bh_tq + ulong(qr)] = (l_lane == 0.0f) ? -INFINITY : (m_lane + log(l_lane));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_fwd_sg_f16_d32_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup half sKV[32 * 40];
    threadgroup half sPh[32 * 40];
    threadgroup float sFloat[1456];
    flash_attn_fwd_sg_f16_impl<32u, 32u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sKV, sPh, sFloat);
}

kernel void flash_attn_fwd_sg_f16_d64_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup half sKV[32 * 72];
    threadgroup half sPh[32 * 40];
    threadgroup float sFloat[1456];
    flash_attn_fwd_sg_f16_impl<64u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sKV, sPh, sFloat);
}

kernel void flash_attn_fwd_sg_f16_d128_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup half sKV[32 * 72];
    threadgroup half sPh[32 * 40];
    threadgroup float sFloat[1456];
    flash_attn_fwd_sg_f16_impl<128u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sKV, sPh, sFloat);
}

// FlashAttention-2 Backward Pass 1 (dQ + D_i) with simdgroup_float8x8 for Dh = 32, 64.
// Keeps sK & sV simultaneously in threadgroup memory -> ZERO reload of K!
// Threadgroup = (32, 4, 1) = 128 threads, Br = 32, Bc = 32.
template <uint Dh>
inline void flash_attn_bwd_dq_sg_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *O,
    device const float *dO,
    device const float *scale_ptr,
    device const float *mask,
    device const float *lse_in,
    device float *dQ,
    device float *D_out,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup float *sK,
    threadgroup float *sV,
    threadgroup float *sS,
    threadgroup float *sDS,
    threadgroup uint *sAny)
{
    constexpr uint Br = 32u;
    constexpr uint Bc = 32u;
    constexpr uint DStride = Dh + 4u;
    constexpr uint SStride = 36u;

    uint tx = tid.x;
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tx;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                float D_i[8];
                float lse_i[8];
                // Stage Q*scale into sK, dO into sV temporarily, and compute D_i = dot(dO, O) with 0 barriers!
                for (uint r = 0u; r < 8u; ++r) {
                    uint lr = sg_id * 8u + r;
                    uint qr = q_base + lr;
                    float dot = 0.0f;
                    if (qr < p.Tq) {
                        ulong row_off = q_head_base + ulong(qr) * q_row_stride;
                        device const float *pq = Q + row_off;
                        device const float *po = O + row_off;
                        device const float *pdo = dO + row_off;
                        for (uint d = tx; d < Dh; d += 32u) {
                            float dov = pdo[d];
                            sK[lr * DStride + d] = pq[d] * scale;
                            sV[lr * DStride + d] = dov;
                            dot = fma(dov, po[d], dot);
                        }
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) {
                            sK[lr * DStride + d] = 0.0f;
                            sV[lr * DStride + d] = 0.0f;
                        }
                    }
                    D_i[r] = simd_sum(dot);
                    if (qr < p.Tq) {
                        if (tx == 0u) D_out[bh_tq + ulong(qr)] = D_i[r];
                        lse_i[r] = lse_in[bh_tq + ulong(qr)];
                    } else {
                        lse_i[r] = -INFINITY;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 q_frag[Dh / 8u];
                simdgroup_float8x8 do_frag[Dh / 8u];
                simdgroup_float8x8 dq_acc[Dh / 8u];
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    simdgroup_load(q_frag[d], sK + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                    simdgroup_load(do_frag[d], sV + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                    dq_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < 8u; ++r) {
                                uint qr = q_base + sg_id * 8u + r;
                                if (qr < p.Tq) {
                                    ulong mr = (bh_tq + ulong(qr)) % ulong(p.mask_rows);
                                    if (mask[mr * ulong(p.Tk) + ulong(k_col)] != -INFINITY) any_w = true;
                                }
                            }
                        }
                        if (!tg_any_sgs(any_w, tx, sg_id, 4u, sAny)) continue;
                    }

                    // Load K into sK and V into sV ONCE per K-tile!
                    uint total = Bc * Dh;
                    for (uint idx = lid; idx < total; idx += 128u) {
                        uint kr = idx / Dh;
                        uint d = idx - kr * Dh;
                        uint k_idx = k0 + kr;
                        if (k_idx < p.Tk) {
                            ulong off = kv_base + ulong(k_idx) * kv_row_stride + ulong(d);
                            sK[kr * DStride + d] = K[off];
                            sV[kr * DStride + d] = V[off];
                        } else {
                            sK[kr * DStride + d] = 0.0f;
                            sV[kr * DStride + d] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // 1) S = Q*scale @ K^T and dP = dO @ V^T via simdgroup_float8x8.
                    simdgroup_float8x8 s_acc[4], dp_acc[4];
                    for (uint kb = 0u; kb < 4u; ++kb) {
                        s_acc[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        dp_acc[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                    for (uint d = 0u; d < Dh / 8u; ++d) {
                        for (uint kb = 0u; kb < 4u; ++kb) {
                            simdgroup_float8x8 kf, vf;
                            simdgroup_load(kf, sK + (kb * 8u) * DStride + d * 8u, ulong(DStride), ulong2(0ul, 0ul), true);
                            simdgroup_load(vf, sV + (kb * 8u) * DStride + d * 8u, ulong(DStride), ulong2(0ul, 0ul), true);
                            simdgroup_multiply_accumulate(s_acc[kb], q_frag[d], kf, s_acc[kb]);
                            simdgroup_multiply_accumulate(dp_acc[kb], do_frag[d], vf, dp_acc[kb]);
                        }
                    }
                    for (uint kb = 0u; kb < 4u; ++kb) {
                        simdgroup_store(s_acc[kb], sS + (sg_id * 8u) * SStride + kb * 8u, ulong(SStride));
                        simdgroup_store(dp_acc[kb], sDS + (sg_id * 8u) * SStride + kb * 8u, ulong(SStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // 2) dS = P * (dP - D) * scale into sDS.
                    uint k_col = k0 + tx;
                    for (uint r = 0u; r < 8u; ++r) {
                        uint lr = sg_id * 8u + r;
                        uint qr = q_base + lr;
                        float dsv = 0.0f;
                        if (qr < p.Tq && k_col < p.Tk && lse_i[r] != -INFINITY) {
                            float mv = has_mask
                                ? mask[((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col)]
                                : 0.0f;
                            if (mv != -INFINITY) {
                                float pv = exp((sS[lr * SStride + tx] + mv) - lse_i[r]);
                                dsv = pv * (sDS[lr * SStride + tx] - D_i[r]) * scale;
                            }
                        }
                        sDS[lr * SStride + tx] = dsv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    // 3) dQ += dS @ K (sK is STILL resident — zero reload!).
                    simdgroup_float8x8 ds_frag[4];
                    for (uint kb = 0u; kb < 4u; ++kb) {
                        simdgroup_load(ds_frag[kb], sDS + (sg_id * 8u) * SStride + kb * 8u, ulong(SStride));
                    }
                    for (uint d = 0u; d < Dh / 8u; ++d) {
                        for (uint kb = 0u; kb < 4u; ++kb) {
                            simdgroup_float8x8 kf;
                            simdgroup_load(kf, sK + (kb * 8u) * DStride + d * 8u, ulong(DStride));
                            simdgroup_multiply_accumulate(dq_acc[d], ds_frag[kb], kf, dq_acc[d]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Store dQ via sK scratch.
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    simdgroup_store(dq_acc[d], sK + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) {
                    uint qr = q_base + sg_id * 8u + r;
                    if (qr < p.Tq) {
                        device float *pdq = dQ + q_head_base + ulong(qr) * q_row_stride;
                        for (uint d = tx; d < Dh; d += 32u) {
                            pdq[d] = sK[(sg_id * 8u + r) * DStride + d];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_bwd_dq_sg_d32_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[32 * 36];
    threadgroup float sV[32 * 36];
    threadgroup float sS[32 * 36];
    threadgroup float sDS[32 * 36];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_sg_impl<32u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sK, sV, sS, sDS, sAny);
}

kernel void flash_attn_bwd_dq_sg_d64_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[32 * 68];
    threadgroup float sV[32 * 68];
    threadgroup float sS[32 * 36];
    threadgroup float sDS[32 * 36];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_sg_impl<64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sK, sV, sS, sDS, sAny);
}

// FlashAttention-2 Backward Pass 2 (dK & dV) with simdgroup_float8x8 for Dh = 32, 64.
// Keeps sQ & sdO simultaneously in threadgroup memory -> ZERO reload of Q or dO!
template <uint Dh>
inline void flash_attn_bwd_dkv_sg_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *dO,
    device const float *lse,
    device const float *D,
    device const float *scale_ptr,
    device const float *mask,
    device float *dK,
    device float *dV,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup float *sQ,
    threadgroup float *sdO,
    threadgroup float *sP,
    threadgroup float *sDS,
    threadgroup float *sLse,
    threadgroup float *sD,
    threadgroup uint *sAny)
{
    constexpr uint Bc = 32u;
    constexpr uint Br = 32u;
    constexpr uint DStride = Dh + 4u;
    constexpr uint SStride = 36u;

    uint tx = tid.x;
    uint sg_id = tid.y;
    uint lid = sg_id * 32u + tx;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h_kv = tgid.y; h_kv < p.Hkv; h_kv += ntg.y) {
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);

            for (uint k_base = tgid.x * Bc; k_base < p.Tk; k_base += ntg.x * Bc) {
                // Load K into sQ, V into sdO temporarily -> into registers k_frag / v_frag.
                uint total = Bc * Dh;
                for (uint idx = lid; idx < total; idx += 128u) {
                    uint lr = idx / Dh;
                    uint d = idx - lr * Dh;
                    uint kr = k_base + lr;
                    if (kr < p.Tk) {
                        ulong off = kv_base + ulong(kr) * kv_row_stride + ulong(d);
                        sQ[lr * DStride + d] = K[off];
                        sdO[lr * DStride + d] = V[off];
                    } else {
                        sQ[lr * DStride + d] = 0.0f;
                        sdO[lr * DStride + d] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 k_frag[Dh / 8u], v_frag[Dh / 8u];
                simdgroup_float8x8 dk_acc[Dh / 8u], dv_acc[Dh / 8u];
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    simdgroup_load(k_frag[d], sQ + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                    simdgroup_load(v_frag[d], sdO + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                    dk_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    dv_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint g = 0u; g < group; ++g) {
                    uint h = h_kv * group + g;
                    ulong q_head_base = interleaved
                        ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                        : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
                    ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

                    for (uint q0 = 0u; q0 < p.Tq; q0 += Br) {
                        if (has_mask) {
                            uint q_col = q0 + tx;
                            bool any_w = false;
                            if (q_col < p.Tq) {
                                ulong mr = (bh_tq + ulong(q_col)) % ulong(p.mask_rows);
                                for (uint r = 0u; r < 8u; ++r) {
                                    uint kr = k_base + sg_id * 8u + r;
                                    if (kr < p.Tk && mask[mr * ulong(p.Tk) + ulong(kr)] != -INFINITY) any_w = true;
                                }
                            }
                            if (!tg_any_sgs(any_w, tx, sg_id, 4u, sAny)) continue;
                        }

                        uint q_col = q0 + tx;
                        if (sg_id == 0u) {
                            sLse[tx] = (q_col < p.Tq) ? lse[bh_tq + ulong(q_col)] : -INFINITY;
                            sD[tx] = (q_col < p.Tq) ? D[bh_tq + ulong(q_col)] : 0.0f;
                        }

                        // Load Q into sQ and dO into sdO ONCE!
                        for (uint idx = lid; idx < total; idx += 128u) {
                            uint qr = idx / Dh;
                            uint d = idx - qr * Dh;
                            uint q_idx = q0 + qr;
                            if (q_idx < p.Tq) {
                                ulong off = q_head_base + ulong(q_idx) * q_row_stride + ulong(d);
                                sQ[qr * DStride + d] = Q[off];
                                sdO[qr * DStride + d] = dO[off];
                            } else {
                                sQ[qr * DStride + d] = 0.0f;
                                sdO[qr * DStride + d] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        // 1) S = K @ Q^T and dP = V @ dO^T via simdgroup_float8x8.
                        simdgroup_float8x8 s_acc[4], dp_acc[4];
                        for (uint qb = 0u; qb < 4u; ++qb) {
                            s_acc[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            dp_acc[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        }
                        for (uint d = 0u; d < Dh / 8u; ++d) {
                            for (uint qb = 0u; qb < 4u; ++qb) {
                                simdgroup_float8x8 qf, dof;
                                simdgroup_load(qf, sQ + (qb * 8u) * DStride + d * 8u, ulong(DStride), ulong2(0ul, 0ul), true);
                                simdgroup_load(dof, sdO + (qb * 8u) * DStride + d * 8u, ulong(DStride), ulong2(0ul, 0ul), true);
                                simdgroup_multiply_accumulate(s_acc[qb], k_frag[d], qf, s_acc[qb]);
                                simdgroup_multiply_accumulate(dp_acc[qb], v_frag[d], dof, dp_acc[qb]);
                            }
                        }
                        for (uint qb = 0u; qb < 4u; ++qb) {
                            simdgroup_store(s_acc[qb], sP + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                            simdgroup_store(dp_acc[qb], sDS + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        // 2) Form P^T and dS^T in sP / sDS.
                        float lse_q = sLse[tx];
                        float d_q = sD[tx];
                        for (uint r = 0u; r < 8u; ++r) {
                            uint lr = sg_id * 8u + r;
                            uint kr = k_base + lr;
                            float pv = 0.0f, dsv = 0.0f;
                            if (kr < p.Tk && q_col < p.Tq && lse_q != -INFINITY) {
                                float mv = has_mask
                                    ? mask[((bh_tq + ulong(q_col)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(kr)]
                                    : 0.0f;
                                if (mv != -INFINITY) {
                                    pv = exp((sP[lr * SStride + tx] * scale + mv) - lse_q);
                                    dsv = pv * (sDS[lr * SStride + tx] - d_q) * scale;
                                }
                            }
                            sP[lr * SStride + tx] = pv;
                            sDS[lr * SStride + tx] = dsv;
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        // 3) dV += P^T @ dO and dK += dS^T @ Q (sQ & sdO STILL resident — zero reloads!).
                        simdgroup_float8x8 p_frag[4], ds_frag[4];
                        for (uint qb = 0u; qb < 4u; ++qb) {
                            simdgroup_load(p_frag[qb], sP + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                            simdgroup_load(ds_frag[qb], sDS + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                        }
                        for (uint d = 0u; d < Dh / 8u; ++d) {
                            for (uint qb = 0u; qb < 4u; ++qb) {
                                simdgroup_float8x8 qf, dof;
                                simdgroup_load(dof, sdO + (qb * 8u) * DStride + d * 8u, ulong(DStride));
                                simdgroup_load(qf, sQ + (qb * 8u) * DStride + d * 8u, ulong(DStride));
                                simdgroup_multiply_accumulate(dv_acc[d], p_frag[qb], dof, dv_acc[d]);
                                simdgroup_multiply_accumulate(dk_acc[d], ds_frag[qb], qf, dk_acc[d]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                // Store dK and dV via sQ / sdO.
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    simdgroup_store(dk_acc[d], sQ + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                    simdgroup_store(dv_acc[d], sdO + (sg_id * 8u) * DStride + d * 8u, ulong(DStride));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) {
                    uint kr = k_base + sg_id * 8u + r;
                    if (kr < p.Tk) {
                        device float *pdk = dK + kv_base + ulong(kr) * kv_row_stride;
                        device float *pdv = dV + kv_base + ulong(kr) * kv_row_stride;
                        for (uint d = tx; d < Dh; d += 32u) {
                            pdk[d] = sQ[(sg_id * 8u + r) * DStride + d];
                            pdv[d] = sdO[(sg_id * 8u + r) * DStride + d];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_bwd_dkv_sg_d32_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[32 * 36];
    threadgroup float sdO[32 * 36];
    threadgroup float sP[32 * 36];
    threadgroup float sDS[32 * 36];
    threadgroup float sLse[32];
    threadgroup float sD[32];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_sg_impl<32u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sQ, sdO, sP, sDS, sLse, sD, sAny);
}

kernel void flash_attn_bwd_dkv_sg_d64_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[32 * 68];
    threadgroup float sdO[32 * 68];
    threadgroup float sP[32 * 36];
    threadgroup float sDS[32 * 36];
    threadgroup float sLse[32];
    threadgroup float sD[32];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_sg_impl<64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sQ, sdO, sP, sDS, sLse, sD, sAny);
}

// FlashAttention-2 Backward Pass 1 (dQ) with simdgroup_float8x8 for large head dims (Dh = 128, 256).
// Streams D in 64-wide chunks through 18.2 KB threadgroup memory (well under Apple GPU's 32 KB limit)
// with Bc = 16, Br = 32 (4 simdgroups x 8 rows).
template <uint Dh>
inline void flash_attn_bwd_dq_sg_large_impl(
    device const float *Q, device const float *K, device const float *V,
    device const float *O, device const float *dO, device const float *scale_ptr,
    device const float *mask, device const float *lse_in,
    device float *dQ, device float *D_out,
    constant FlashAttnParams &p,
    uint3 tgid, uint3 tid, uint3 ntg,
    threadgroup float *sA, threadgroup float *sB,
    threadgroup float *sS, threadgroup float *sDS, threadgroup uint *sAny)
{
    constexpr uint Br = 32u;
    constexpr uint Bc = 16u;
    constexpr uint Dchunk = 64u;
    constexpr uint AStride = Dchunk + 4u; // 68
    constexpr uint SStride = 20u;

    uint tx = tid.x, sg_id = tid.y, lid = sg_id * 32u + tx;
    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                float D_i[8], lse_i[8];
                for (uint r = 0u; r < 8u; ++r) {
                    uint qr = q_base + sg_id * 8u + r;
                    float dot = 0.0f;
                    if (qr < p.Tq) {
                        ulong off = q_head_base + ulong(qr) * q_row_stride;
                        for (uint d = tx; d < Dh; d += 32u) {
                            dot = fma(O[off + d], dO[off + d], dot);
                        }
                    }
                    D_i[r] = simd_sum(dot);
                    if (qr < p.Tq) {
                        if (tx == 0u) D_out[bh_tq + ulong(qr)] = D_i[r];
                        lse_i[r] = lse_in[bh_tq + ulong(qr)];
                    } else {
                        lse_i[r] = -INFINITY;
                    }
                }

                simdgroup_float8x8 dq_acc[Dh / 8u];
                for (uint d = 0u; d < Dh / 8u; ++d) {
                    dq_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        bool any_w = false;
                        if (tx < Bc && k0 + tx < p.Tk) {
                            for (uint r = 0u; r < 8u; ++r) {
                                uint qr = q_base + sg_id * 8u + r;
                                if (qr < p.Tq) {
                                    ulong mr = (bh_tq + ulong(qr)) % ulong(p.mask_rows);
                                    if (mask[mr * ulong(p.Tk) + ulong(k0 + tx)] != -INFINITY) any_w = true;
                                }
                            }
                        }
                        if (!tg_any_sgs(any_w, tx, sg_id, 4u, sAny)) continue;
                    }

                    simdgroup_float8x8 s_acc[2], dp_acc[2];
                    for (uint kb = 0u; kb < 2u; ++kb) {
                        s_acc[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        dp_acc[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }

                    // Stream D in 64-wide chunks: S += Q_c * scale @ K_c^T, dP += dO_c @ V_c^T
                    for (uint d0 = 0u; d0 < Dh; d0 += Dchunk) {
                        for (uint idx = lid; idx < Br * Dchunk; idx += 128u) {
                            uint lr = idx / Dchunk, ld = idx - lr * Dchunk;
                            uint qr = q_base + lr;
                            sA[lr * AStride + ld] = (qr < p.Tq)
                                ? (Q[q_head_base + ulong(qr) * q_row_stride + ulong(d0 + ld)] * scale)
                                : 0.0f;
                        }
                        for (uint idx = lid; idx < Bc * Dchunk; idx += 128u) {
                            uint kr = idx / Dchunk, ld = idx - kr * Dchunk;
                            uint k_idx = k0 + kr;
                            sB[kr * AStride + ld] = (k_idx < p.Tk)
                                ? K[kv_base + ulong(k_idx) * kv_row_stride + ulong(d0 + ld)]
                                : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                            simdgroup_float8x8 qf;
                            simdgroup_load(qf, sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                            for (uint kb = 0u; kb < 2u; ++kb) {
                                simdgroup_float8x8 kf;
                                simdgroup_load(kf, sB + (kb * 8u) * AStride + dd, ulong(AStride), ulong2(0ul, 0ul), true);
                                simdgroup_multiply_accumulate(s_acc[kb], qf, kf, s_acc[kb]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint idx = lid; idx < Br * Dchunk; idx += 128u) {
                            uint lr = idx / Dchunk, ld = idx - lr * Dchunk;
                            uint qr = q_base + lr;
                            sA[lr * AStride + ld] = (qr < p.Tq)
                                ? dO[q_head_base + ulong(qr) * q_row_stride + ulong(d0 + ld)]
                                : 0.0f;
                        }
                        for (uint idx = lid; idx < Bc * Dchunk; idx += 128u) {
                            uint kr = idx / Dchunk, ld = idx - kr * Dchunk;
                            uint k_idx = k0 + kr;
                            sB[kr * AStride + ld] = (k_idx < p.Tk)
                                ? V[kv_base + ulong(k_idx) * kv_row_stride + ulong(d0 + ld)]
                                : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                            simdgroup_float8x8 dof;
                            simdgroup_load(dof, sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                            for (uint kb = 0u; kb < 2u; ++kb) {
                                simdgroup_float8x8 vf;
                                simdgroup_load(vf, sB + (kb * 8u) * AStride + dd, ulong(AStride), ulong2(0ul, 0ul), true);
                                simdgroup_multiply_accumulate(dp_acc[kb], dof, vf, dp_acc[kb]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint kb = 0u; kb < 2u; ++kb) {
                        simdgroup_store(s_acc[kb], sS + (sg_id * 8u) * SStride + kb * 8u, ulong(SStride));
                        simdgroup_store(dp_acc[kb], sDS + (sg_id * 8u) * SStride + kb * 8u, ulong(SStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    if (tx < Bc) {
                        uint k_col = k0 + tx;
                        for (uint r = 0u; r < 8u; ++r) {
                            uint lr = sg_id * 8u + r;
                            uint qr = q_base + lr;
                            float dsv = 0.0f;
                            if (qr < p.Tq && k_col < p.Tk && lse_i[r] != -INFINITY) {
                                float mv = has_mask
                                    ? mask[((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col)]
                                    : 0.0f;
                                if (mv != -INFINITY) {
                                    float pv = exp((sS[lr * SStride + tx] + mv) - lse_i[r]);
                                    dsv = pv * (sDS[lr * SStride + tx] - D_i[r]) * scale;
                                }
                            }
                            sDS[lr * SStride + tx] = dsv;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    simdgroup_float8x8 ds_frag[2];
                    for (uint kb = 0u; kb < 2u; ++kb) {
                        simdgroup_load(ds_frag[kb], sDS + (sg_id * 8u) * SStride + kb * 8u, ulong(SStride));
                    }

                    // Accumulate dQ += dS @ K in 64-wide chunks
                    for (uint d0 = 0u; d0 < Dh; d0 += Dchunk) {
                        for (uint idx = lid; idx < Bc * Dchunk; idx += 128u) {
                            uint kr = idx / Dchunk, ld = idx - kr * Dchunk;
                            uint k_idx = k0 + kr;
                            sB[kr * AStride + ld] = (k_idx < p.Tk)
                                ? K[kv_base + ulong(k_idx) * kv_row_stride + ulong(d0 + ld)]
                                : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                            uint d_tile = (d0 + dd) >> 3;
                            for (uint kb = 0u; kb < 2u; ++kb) {
                                simdgroup_float8x8 kf;
                                simdgroup_load(kf, sB + (kb * 8u) * AStride + dd, ulong(AStride));
                                simdgroup_multiply_accumulate(dq_acc[d_tile], ds_frag[kb], kf, dq_acc[d_tile]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                // Store dQ in 64-wide chunks through sA
                for (uint d0 = 0u; d0 < Dh; d0 += Dchunk) {
                    for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                        simdgroup_store(dq_acc[(d0 + dd) >> 3], sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 8u; ++r) {
                        uint qr = q_base + sg_id * 8u + r;
                        if (qr < p.Tq) {
                            device float *pdq = dQ + q_head_base + ulong(qr) * q_row_stride + ulong(d0);
                            for (uint ld = tx; ld < Dchunk; ld += 32u) {
                                pdq[ld] = sA[(sg_id * 8u + r) * AStride + ld];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

kernel void flash_attn_bwd_dq_sg_d128_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[32 * 68];
    threadgroup float sB[16 * 68];
    threadgroup float sS[32 * 20];
    threadgroup float sDS[32 * 20];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_sg_large_impl<128u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sA, sB, sS, sDS, sAny);
}

kernel void flash_attn_bwd_dq_sg_d256_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[32 * 68];
    threadgroup float sB[16 * 68];
    threadgroup float sS[32 * 20];
    threadgroup float sDS[32 * 20];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_sg_large_impl<256u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sA, sB, sS, sDS, sAny);
}

// FlashAttention-2 Backward Pass 2 (dK & dV) with simdgroup_float8x8 for large head dims (Dh = 128, 256).
// Processes outputs in 128-wide register strips (only 64 accumulator regs/thread, 18.2 KB TG memory -> zero spill!).
template <uint Dh>
inline void flash_attn_bwd_dkv_sg_large_impl(
    device const float *Q, device const float *K, device const float *V,
    device const float *dO, device const float *lse, device const float *D,
    device const float *scale_ptr, device const float *mask,
    device float *dK, device float *dV,
    constant FlashAttnParams &p,
    uint3 tgid, uint3 tid, uint3 ntg,
    threadgroup float *sA, threadgroup float *sB,
    threadgroup float *sP, threadgroup float *sDS,
    threadgroup float *sLse, threadgroup float *sD, threadgroup uint *sAny)
{
    constexpr uint Bc = 32u;
    constexpr uint Br = 16u;
    constexpr uint Dchunk = 64u;
    constexpr uint AStride = Dchunk + 4u; // 68
    constexpr uint SStride = 20u;
    constexpr uint DStrip = 128u;

    uint tx = tid.x, sg_id = tid.y, lid = sg_id * 32u + tx;
    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h_kv = tgid.y; h_kv < p.Hkv; h_kv += ntg.y) {
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);

            for (uint k_base = tgid.x * Bc; k_base < p.Tk; k_base += ntg.x * Bc) {
                for (uint dh_strip = 0u; dh_strip < Dh; dh_strip += DStrip) {
                    simdgroup_float8x8 dk_acc[DStrip / 8u], dv_acc[DStrip / 8u];
                    for (uint d = 0u; d < DStrip / 8u; ++d) {
                        dk_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        dv_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }

                    for (uint g = 0u; g < group; ++g) {
                        uint h = h_kv * group + g;
                        ulong q_head_base = interleaved
                            ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                            : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
                        ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

                        for (uint q0 = 0u; q0 < p.Tq; q0 += Br) {
                            if (has_mask) {
                                bool any_w = false;
                                if (tx < Br && q0 + tx < p.Tq) {
                                    ulong mr = (bh_tq + ulong(q0 + tx)) % ulong(p.mask_rows);
                                    for (uint r = 0u; r < 8u; ++r) {
                                        uint kr = k_base + sg_id * 8u + r;
                                        if (kr < p.Tk && mask[mr * ulong(p.Tk) + ulong(kr)] != -INFINITY) any_w = true;
                                    }
                                }
                                if (!tg_any_sgs(any_w, tx, sg_id, 4u, sAny)) continue;
                            }

                            if (sg_id == 0u && tx < Br) {
                                uint q_col = q0 + tx;
                                sLse[tx] = (q_col < p.Tq) ? lse[bh_tq + ulong(q_col)] : -INFINITY;
                                sD[tx] = (q_col < p.Tq) ? D[bh_tq + ulong(q_col)] : 0.0f;
                            }

                            simdgroup_float8x8 s_acc[2], dp_acc[2];
                            for (uint qb = 0u; qb < 2u; ++qb) {
                                s_acc[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                                dp_acc[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            }

                            // 1) Accumulate S = K @ Q^T and dP = V @ dO^T across all 64-wide chunks of Dh
                            for (uint d0 = 0u; d0 < Dh; d0 += Dchunk) {
                                for (uint idx = lid; idx < Bc * Dchunk; idx += 128u) {
                                    uint kr = idx / Dchunk, ld = idx - kr * Dchunk;
                                    uint k_idx = k_base + kr;
                                    sA[kr * AStride + ld] = (k_idx < p.Tk)
                                        ? K[kv_base + ulong(k_idx) * kv_row_stride + ulong(d0 + ld)]
                                        : 0.0f;
                                }
                                for (uint idx = lid; idx < Br * Dchunk; idx += 128u) {
                                    uint qr = idx / Dchunk, ld = idx - qr * Dchunk;
                                    uint q_idx = q0 + qr;
                                    sB[qr * AStride + ld] = (q_idx < p.Tq)
                                        ? Q[q_head_base + ulong(q_idx) * q_row_stride + ulong(d0 + ld)]
                                        : 0.0f;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);

                                for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                                    simdgroup_float8x8 kf;
                                    simdgroup_load(kf, sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                                    for (uint qb = 0u; qb < 2u; ++qb) {
                                        simdgroup_float8x8 qf;
                                        simdgroup_load(qf, sB + (qb * 8u) * AStride + dd, ulong(AStride), ulong2(0ul, 0ul), true);
                                        simdgroup_multiply_accumulate(s_acc[qb], kf, qf, s_acc[qb]);
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);

                                for (uint idx = lid; idx < Bc * Dchunk; idx += 128u) {
                                    uint kr = idx / Dchunk, ld = idx - kr * Dchunk;
                                    uint k_idx = k_base + kr;
                                    sA[kr * AStride + ld] = (k_idx < p.Tk)
                                        ? V[kv_base + ulong(k_idx) * kv_row_stride + ulong(d0 + ld)]
                                        : 0.0f;
                                }
                                for (uint idx = lid; idx < Br * Dchunk; idx += 128u) {
                                    uint qr = idx / Dchunk, ld = idx - qr * Dchunk;
                                    uint q_idx = q0 + qr;
                                    sB[qr * AStride + ld] = (q_idx < p.Tq)
                                        ? dO[q_head_base + ulong(q_idx) * q_row_stride + ulong(d0 + ld)]
                                        : 0.0f;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);

                                for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                                    simdgroup_float8x8 vf;
                                    simdgroup_load(vf, sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                                    for (uint qb = 0u; qb < 2u; ++qb) {
                                        simdgroup_float8x8 dof;
                                        simdgroup_load(dof, sB + (qb * 8u) * AStride + dd, ulong(AStride), ulong2(0ul, 0ul), true);
                                        simdgroup_multiply_accumulate(dp_acc[qb], vf, dof, dp_acc[qb]);
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }

                            for (uint qb = 0u; qb < 2u; ++qb) {
                                simdgroup_store(s_acc[qb], sP + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                                simdgroup_store(dp_acc[qb], sDS + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            if (tx < Br) {
                                uint q_col = q0 + tx;
                                float lse_q = sLse[tx];
                                float d_q = sD[tx];
                                for (uint r = 0u; r < 8u; ++r) {
                                    uint lr = sg_id * 8u + r;
                                    uint kr = k_base + lr;
                                    float pv = 0.0f, dsv = 0.0f;
                                    if (kr < p.Tk && q_col < p.Tq && lse_q != -INFINITY) {
                                        float mv = has_mask
                                            ? mask[((bh_tq + ulong(q_col)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(kr)]
                                            : 0.0f;
                                        if (mv != -INFINITY) {
                                            pv = exp((sP[lr * SStride + tx] * scale + mv) - lse_q);
                                            dsv = pv * (sDS[lr * SStride + tx] - d_q) * scale;
                                        }
                                    }
                                    sP[lr * SStride + tx] = pv;
                                    sDS[lr * SStride + tx] = dsv;
                                }
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            simdgroup_float8x8 p_frag[2], ds_frag[2];
                            for (uint qb = 0u; qb < 2u; ++qb) {
                                simdgroup_load(p_frag[qb], sP + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                                simdgroup_load(ds_frag[qb], sDS + (sg_id * 8u) * SStride + qb * 8u, ulong(SStride));
                            }

                            // 3) Accumulate dV += P^T @ dO and dK += dS^T @ Q for this 128-wide output strip
                            for (uint d_off = 0u; d_off < DStrip; d_off += Dchunk) {
                                uint d0 = dh_strip + d_off;
                                for (uint idx = lid; idx < Br * Dchunk; idx += 128u) {
                                    uint qr = idx / Dchunk, ld = idx - qr * Dchunk;
                                    uint q_idx = q0 + qr;
                                    sB[qr * AStride + ld] = (q_idx < p.Tq)
                                        ? dO[q_head_base + ulong(q_idx) * q_row_stride + ulong(d0 + ld)]
                                        : 0.0f;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                                    uint dtile = (d_off + dd) >> 3;
                                    for (uint qb = 0u; qb < 2u; ++qb) {
                                        simdgroup_float8x8 dof;
                                        simdgroup_load(dof, sB + (qb * 8u) * AStride + dd, ulong(AStride));
                                        simdgroup_multiply_accumulate(dv_acc[dtile], p_frag[qb], dof, dv_acc[dtile]);
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);

                                for (uint idx = lid; idx < Br * Dchunk; idx += 128u) {
                                    uint qr = idx / Dchunk, ld = idx - qr * Dchunk;
                                    uint q_idx = q0 + qr;
                                    sB[qr * AStride + ld] = (q_idx < p.Tq)
                                        ? Q[q_head_base + ulong(q_idx) * q_row_stride + ulong(d0 + ld)]
                                        : 0.0f;
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                                    uint dtile = (d_off + dd) >> 3;
                                    for (uint qb = 0u; qb < 2u; ++qb) {
                                        simdgroup_float8x8 qf;
                                        simdgroup_load(qf, sB + (qb * 8u) * AStride + dd, ulong(AStride));
                                        simdgroup_multiply_accumulate(dk_acc[dtile], ds_frag[qb], qf, dk_acc[dtile]);
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                    }

                    // Store this 128-wide strip of dK and dV via sA
                    for (uint d_off = 0u; d_off < DStrip; d_off += Dchunk) {
                        uint d0 = dh_strip + d_off;
                        for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                            simdgroup_store(dk_acc[(d_off + dd) >> 3], sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint r = 0u; r < 8u; ++r) {
                            uint kr = k_base + sg_id * 8u + r;
                            if (kr < p.Tk) {
                                device float *pdk = dK + kv_base + ulong(kr) * kv_row_stride + ulong(d0);
                                for (uint ld = tx; ld < Dchunk; ld += 32u) pdk[ld] = sA[(sg_id * 8u + r) * AStride + ld];
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint dd = 0u; dd < Dchunk; dd += 8u) {
                            simdgroup_store(dv_acc[(d_off + dd) >> 3], sA + (sg_id * 8u) * AStride + dd, ulong(AStride));
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint r = 0u; r < 8u; ++r) {
                            uint kr = k_base + sg_id * 8u + r;
                            if (kr < p.Tk) {
                                device float *pdv = dV + kv_base + ulong(kr) * kv_row_stride + ulong(d0);
                                for (uint ld = tx; ld < Dchunk; ld += 32u) pdv[ld] = sA[(sg_id * 8u + r) * AStride + ld];
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    }
}

kernel void flash_attn_bwd_dkv_sg_d128_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[32 * 68];
    threadgroup float sB[16 * 68];
    threadgroup float sP[32 * 20];
    threadgroup float sDS[32 * 20];
    threadgroup float sLse[16];
    threadgroup float sD[16];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_sg_large_impl<128u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sA, sB, sP, sDS, sLse, sD, sAny);
}

kernel void flash_attn_bwd_dkv_sg_d256_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[32 * 68];
    threadgroup float sB[16 * 68];
    threadgroup float sP[32 * 20];
    threadgroup float sDS[32 * 20];
    threadgroup float sLse[16];
    threadgroup float sD[16];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_sg_large_impl<256u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sA, sB, sP, sDS, sLse, sD, sAny);
}
#endif // HEME_HAS_SIMDGROUP_MATRIX

// Upgraded 0-barrier-simd FlashAttention Forward & Backward (used for Dh=256 / bwd Dh=128,256 / non-Apple7).
template <uint Dh, uint R, uint Dtile>
inline void flash_attn_fwd_impl(
    device const uchar *Q, device const uchar *K, device const uchar *V,
    device const float *scale_ptr, device const uchar *mask,
    device uchar *O, device float *LSE, constant FlashAttnParams &p,
    uint3 tgid, uint3 tid, uint3 ntg,
    threadgroup float *sQ, threadgroup float *sKV, threadgroup float *sP, threadgroup uint *sAny)
{
    uint tx = tid.x, ty = tid.y;
    uint Br = R * 4u, Bc = 32u, Dchunks = Dh / Dtile;
    uint QStride = Dh + 1u, KStride = 33u, VStride = Dtile + 1u;
    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    bool save_lse = (p.flags & 4u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh), kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                for (uint r = 0u; r < R; ++r) {
                    uint lr = ty * R + r, qr = q_base + lr;
                    if (qr < p.Tq) {
                        ulong q_off = q_head_base + ulong(qr) * q_row_stride;
                        for (uint d = tx; d < Dh; d += 32u)
                            sQ[lr * QStride + d] = load_scalar_as_f32(Q, p.q_dtype, q_off + ulong(d)) * scale;
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) sQ[lr * QStride + d] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float acc[R][Dh / 32u];
                float m_i[R], l_i[R];
                for (uint r = 0u; r < R; ++r) {
                    m_i[r] = -INFINITY; l_i[r] = 0.0f;
                    for (uint c = 0u; c < Dh / 32u; ++c) acc[r][c] = 0.0f;
                }

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < R; ++r) {
                                uint qr = q_base + ty * R + r;
                                if (qr < p.Tq) {
                                    ulong mr = (bh_tq + ulong(qr)) % ulong(p.mask_rows);
                                    if (load_scalar_as_f32(mask, p.mask_dtype, mr * ulong(p.Tk) + ulong(k_col)) != -INFINITY)
                                        any_w = true;
                                }
                            }
                        }
                        if (!tg_any_sgs(any_w, tx, ty, 4u, sAny)) continue;
                    }
                    float s[R];
                    for (uint r = 0u; r < R; ++r) s[r] = 0.0f;
                    uint k_col = k0 + tx;

                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                ulong k_off = kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u)
                                    sKV[d * KStride + kr] = load_scalar_as_f32(K, p.q_dtype, k_off + ulong(d));
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (k_col < p.Tk) {
                            for (uint d = 0u; d < Dtile; ++d) {
                                float kv = sKV[d * KStride + tx];
                                for (uint r = 0u; r < R; ++r)
                                    s[r] = fma(sQ[(ty * R + r) * QStride + d_off + d], kv, s[r]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    float alpha[R];
                    for (uint r = 0u; r < R; ++r) {
                        uint lr = ty * R + r, qr = q_base + lr;
                        float sv = -INFINITY;
                        if (qr < p.Tq && k_col < p.Tk) {
                            float mv = has_mask
                                ? load_scalar_as_f32(mask, p.mask_dtype, ((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col))
                                : 0.0f;
                            sv = (mv != -INFINITY) ? (s[r] + mv) : -INFINITY;
                        }
                        float tmax = simd_max_nan(sv);
                        float m_new = heme_max_nan(m_i[r], tmax);
                        float al = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                        float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);
                        float lsum = simd_sum(pv);
                        l_i[r] = l_i[r] * al + lsum;
                        m_i[r] = m_new;
                        alpha[r] = al;
                        sP[lr * KStride + tx] = pv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint c = 0u; c < Dh / 32u; ++c)
                        for (uint r = 0u; r < R; ++r) acc[r][c] *= alpha[r];

                    uint k_end = (p.Tk - k0 < Bc) ? (p.Tk - k0) : Bc;
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                ulong v_off = kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u)
                                    sKV[kr * VStride + d] = load_scalar_as_f32(V, p.q_dtype, v_off + ulong(d));
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint c = 0u; c < Dtile / 32u; ++c) {
                            uint d_local = tx + c * 32u, c_reg = dc * (Dtile / 32u) + c;
                            for (uint k = 0u; k < k_end; ++k) {
                                float vv = sKV[k * VStride + d_local];
                                for (uint r = 0u; r < R; ++r)
                                    acc[r][c_reg] = fma(sP[(ty * R + r) * KStride + k], vv, acc[r][c_reg]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                for (uint r = 0u; r < R; ++r) {
                    uint qr = q_base + ty * R + r;
                    if (qr < p.Tq) {
                        float inv_l = (l_i[r] == 0.0f) ? 0.0f : (1.0f / l_i[r]);
                        ulong o_off = q_head_base + ulong(qr) * q_row_stride;
                        for (uint c = 0u; c < Dh / 32u; ++c)
                            store_f32_as_scalar(O, p.out_dtype, o_off + ulong(tx + c * 32u), acc[r][c] * inv_l);
                        if (save_lse && tx == 0u)
                            LSE[bh_tq + ulong(qr)] = (l_i[r] == 0.0f) ? -INFINITY : (m_i[r] + log(l_i[r]));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_fwd_d32_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 33], sKV[32 * 33], sP[16 * 33];
    threadgroup uint sAny[4];
    flash_attn_fwd_impl<32u, 4u, 32u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sAny);
}

kernel void flash_attn_fwd_d64_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 65], sKV[64 * 33], sP[16 * 33];
    threadgroup uint sAny[4];
    flash_attn_fwd_impl<64u, 4u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sAny);
}

kernel void flash_attn_fwd_d128_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[8 * 129], sKV[64 * 33], sP[8 * 33];
    threadgroup uint sAny[4];
    flash_attn_fwd_impl<128u, 2u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sAny);
}

kernel void flash_attn_fwd_d256_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[4 * 257], sKV[64 * 33], sP[4 * 33];
    threadgroup uint sAny[4];
    flash_attn_fwd_impl<256u, 1u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sAny);
}

template <uint Dh, uint R, uint Dtile>
inline void flash_attn_bwd_dq_impl(
    device const float *Q, device const float *K, device const float *V,
    device const float *O, device const float *dO, device const float *scale_ptr,
    device const float *mask, device const float *lse_in,
    device float *dQ, device float *D_out, constant FlashAttnParams &p,
    uint3 tgid, uint3 tid, uint3 ntg,
    threadgroup float *sQ, threadgroup float *sdO, threadgroup float *sKV,
    threadgroup float *sDS, threadgroup uint *sAny)
{
    uint tx = tid.x, ty = tid.y;
    uint Br = R * 4u, Bc = 32u, Dchunks = Dh / Dtile;
    uint QStride = Dh + 1u, KStride = 33u, VStride = Dtile + 1u;
    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh), kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                float D_i[R], lse_i[R];
                for (uint r = 0u; r < R; ++r) {
                    uint lr = ty * R + r, qr = q_base + lr;
                    float dot = 0.0f;
                    if (qr < p.Tq) {
                        ulong row_off = q_head_base + ulong(qr) * q_row_stride;
                        device const float *pq = Q + row_off, *po = O + row_off, *pdo = dO + row_off;
                        for (uint d = tx; d < Dh; d += 32u) {
                            float dov = pdo[d];
                            sQ[lr * QStride + d] = pq[d] * scale;
                            sdO[lr * QStride + d] = dov;
                            dot = fma(dov, po[d], dot);
                        }
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) { sQ[lr * QStride + d] = 0.0f; sdO[lr * QStride + d] = 0.0f; }
                    }
                    D_i[r] = simd_sum(dot);
                    if (qr < p.Tq) {
                        if (tx == 0u) D_out[bh_tq + ulong(qr)] = D_i[r];
                        lse_i[r] = lse_in[bh_tq + ulong(qr)];
                    } else {
                        lse_i[r] = -INFINITY;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float acc_dq[R][Dh / 32u];
                for (uint r = 0u; r < R; ++r)
                    for (uint c = 0u; c < Dh / 32u; ++c) acc_dq[r][c] = 0.0f;

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < R; ++r) {
                                uint qr = q_base + ty * R + r;
                                if (qr < p.Tq && mask[((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col)] != -INFINITY)
                                    any_w = true;
                            }
                        }
                        if (!tg_any_sgs(any_w, tx, ty, 4u, sAny)) continue;
                    }

                    uint k_col = k0 + tx;
                    float s[R], dp[R];
                    for (uint r = 0u; r < R; ++r) { s[r] = 0.0f; dp[r] = 0.0f; }

                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                device const float *pk = K + kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pk[d];
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (k_col < p.Tk) {
                            for (uint d = 0u; d < Dtile; ++d) {
                                float kv = sKV[d * KStride + tx];
                                for (uint r = 0u; r < R; ++r) s[r] = fma(sQ[(ty * R + r) * QStride + d_off + d], kv, s[r]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                device const float *pv = V + kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pv[d];
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (k_col < p.Tk) {
                            for (uint d = 0u; d < Dtile; ++d) {
                                float vv = sKV[d * KStride + tx];
                                for (uint r = 0u; r < R; ++r) dp[r] = fma(sdO[(ty * R + r) * QStride + d_off + d], vv, dp[r]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint r = 0u; r < R; ++r) {
                        uint lr = ty * R + r, qr = q_base + lr;
                        float dsv = 0.0f;
                        if (qr < p.Tq && k_col < p.Tk && lse_i[r] != -INFINITY) {
                            float mv = has_mask ? mask[((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col)] : 0.0f;
                            if (mv != -INFINITY) {
                                float pv = exp((s[r] + mv) - lse_i[r]);
                                dsv = pv * (dp[r] - D_i[r]) * scale;
                            }
                        }
                        sDS[lr * KStride + tx] = dsv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint k_end = (p.Tk - k0 < Bc) ? (p.Tk - k0) : Bc;
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                device const float *pk = K + kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = pk[d];
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint c = 0u; c < Dtile / 32u; ++c) {
                            uint d_local = tx + c * 32u, c_reg = dc * (Dtile / 32u) + c;
                            for (uint k = 0u; k < k_end; ++k) {
                                float kv = sKV[k * VStride + d_local];
                                for (uint r = 0u; r < R; ++r)
                                    acc_dq[r][c_reg] = fma(sDS[(ty * R + r) * KStride + k], kv, acc_dq[r][c_reg]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                for (uint r = 0u; r < R; ++r) {
                    uint qr = q_base + ty * R + r;
                    if (qr < p.Tq) {
                        device float *pdq = dQ + q_head_base + ulong(qr) * q_row_stride;
                        for (uint c = 0u; c < Dh / 32u; ++c) pdq[tx + c * 32u] = acc_dq[r][c];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_bwd_dq_d32_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 33], sdO[16 * 33], sKV[32 * 33], sDS[16 * 33];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_impl<32u, 4u, 32u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sAny);
}

kernel void flash_attn_bwd_dq_d64_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 65], sdO[16 * 65], sKV[64 * 33], sDS[16 * 33];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_impl<64u, 4u, 64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sAny);
}

kernel void flash_attn_bwd_dq_d128_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[8 * 129], sdO[8 * 129], sKV[64 * 33], sDS[8 * 33];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_impl<128u, 2u, 64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sAny);
}

kernel void flash_attn_bwd_dq_d256_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[4 * 257], sdO[4 * 257], sKV[64 * 33], sDS[4 * 33];
    threadgroup uint sAny[4];
    flash_attn_bwd_dq_impl<256u, 1u, 64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sAny);
}

template <uint Dh, uint Kc, uint Dtile>
inline void flash_attn_bwd_dkv_impl(
    device const float *Q, device const float *K, device const float *V,
    device const float *dO, device const float *lse, device const float *D,
    device const float *scale_ptr, device const float *mask,
    device float *dK, device float *dV, constant FlashAttnParams &p,
    uint3 tgid, uint3 tid, uint3 ntg,
    threadgroup float *sK, threadgroup float *sV, threadgroup float *sBuf,
    threadgroup float *sP, threadgroup float *sDS,
    threadgroup float *sLse, threadgroup float *sD, threadgroup uint *sAny)
{
    uint tx = tid.x, ty = tid.y;
    uint Bc = Kc * 4u, Br = 32u, Dchunks = Dh / Dtile;
    uint KVRowStride = Dh + 1u, QStride = 33u, QRowStride = Dtile + 1u;
    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh), kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h_kv = tgid.y; h_kv < p.Hkv; h_kv += ntg.y) {
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);

            for (uint k_base = tgid.x * Bc; k_base < p.Tk; k_base += ntg.x * Bc) {
                for (uint r = 0u; r < Kc; ++r) {
                    uint lr = ty * Kc + r, kr = k_base + lr;
                    if (kr < p.Tk) {
                        device const float *pk = K + kv_base + ulong(kr) * kv_row_stride;
                        device const float *pv = V + kv_base + ulong(kr) * kv_row_stride;
                        for (uint d = tx; d < Dh; d += 32u) {
                            sK[lr * KVRowStride + d] = pk[d];
                            sV[lr * KVRowStride + d] = pv[d];
                        }
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) { sK[lr * KVRowStride + d] = 0.0f; sV[lr * KVRowStride + d] = 0.0f; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float acc_dk[Kc][Dh / 32u], acc_dv[Kc][Dh / 32u];
                for (uint r = 0u; r < Kc; ++r)
                    for (uint c = 0u; c < Dh / 32u; ++c) { acc_dk[r][c] = 0.0f; acc_dv[r][c] = 0.0f; }

                for (uint g = 0u; g < group; ++g) {
                    uint h = h_kv * group + g;
                    ulong q_head_base = interleaved
                        ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                        : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
                    ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

                    for (uint q0 = 0u; q0 < p.Tq; q0 += Br) {
                        if (has_mask) {
                            uint q_col = q0 + tx;
                            bool any_w = false;
                            if (q_col < p.Tq) {
                                ulong mr = (bh_tq + ulong(q_col)) % ulong(p.mask_rows);
                                for (uint r = 0u; r < Kc; ++r) {
                                    uint kr = k_base + ty * Kc + r;
                                    if (kr < p.Tk && mask[mr * ulong(p.Tk) + ulong(kr)] != -INFINITY) any_w = true;
                                }
                            }
                            if (!tg_any_sgs(any_w, tx, ty, 4u, sAny)) continue;
                        }

                        uint q_col = q0 + tx;
                        if (ty == 0u) {
                            sLse[tx] = (q_col < p.Tq) ? lse[bh_tq + ulong(q_col)] : -INFINITY;
                            sD[tx] = (q_col < p.Tq) ? D[bh_tq + ulong(q_col)] : 0.0f;
                        }
                        float s[Kc], dp[Kc];
                        for (uint r = 0u; r < Kc; ++r) { s[r] = 0.0f; dp[r] = 0.0f; }

                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pq = Q + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = pq[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (q_col < p.Tq) {
                                for (uint d = 0u; d < Dtile; ++d) {
                                    float qv = sBuf[d * QStride + tx];
                                    for (uint r = 0u; r < Kc; ++r) s[r] = fma(sK[(ty * Kc + r) * KVRowStride + d_off + d], qv, s[r]);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pdo = dO + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = pdo[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (q_col < p.Tq) {
                                for (uint d = 0u; d < Dtile; ++d) {
                                    float dov = sBuf[d * QStride + tx];
                                    for (uint r = 0u; r < Kc; ++r) dp[r] = fma(sV[(ty * Kc + r) * KVRowStride + d_off + d], dov, dp[r]);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        float lse_q = sLse[tx], d_q = sD[tx];
                        for (uint r = 0u; r < Kc; ++r) {
                            uint lr = ty * Kc + r, kr = k_base + lr;
                            float pv = 0.0f, dsv = 0.0f;
                            if (kr < p.Tk && q_col < p.Tq && lse_q != -INFINITY) {
                                float mv = has_mask ? mask[((bh_tq + ulong(q_col)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(kr)] : 0.0f;
                                if (mv != -INFINITY) {
                                    pv = exp((s[r] * scale + mv) - lse_q);
                                    dsv = pv * (dp[r] - d_q) * scale;
                                }
                            }
                            sP[lr * QStride + tx] = pv;
                            sDS[lr * QStride + tx] = dsv;
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        uint q_end = (p.Tq - q0 < Br) ? (p.Tq - q0) : Br;
                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pdo = dO + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = pdo[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint c = 0u; c < Dtile / 32u; ++c) {
                                uint d_local = tx + c * 32u, c_reg = dc * (Dtile / 32u) + c;
                                for (uint q = 0u; q < q_end; ++q) {
                                    float dov = sBuf[q * QRowStride + d_local];
                                    for (uint r = 0u; r < Kc; ++r)
                                        acc_dv[r][c_reg] = fma(sP[(ty * Kc + r) * QStride + q], dov, acc_dv[r][c_reg]);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pq = Q + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = pq[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint c = 0u; c < Dtile / 32u; ++c) {
                                uint d_local = tx + c * 32u, c_reg = dc * (Dtile / 32u) + c;
                                for (uint q = 0u; q < q_end; ++q) {
                                    float qv = sBuf[q * QRowStride + d_local];
                                    for (uint r = 0u; r < Kc; ++r)
                                        acc_dk[r][c_reg] = fma(sDS[(ty * Kc + r) * QStride + q], qv, acc_dk[r][c_reg]);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }

                for (uint r = 0u; r < Kc; ++r) {
                    uint kr = k_base + ty * Kc + r;
                    if (kr < p.Tk) {
                        device float *pdk = dK + kv_base + ulong(kr) * kv_row_stride;
                        device float *pdv = dV + kv_base + ulong(kr) * kv_row_stride;
                        for (uint c = 0u; c < Dh / 32u; ++c) {
                            pdk[tx + c * 32u] = acc_dk[r][c];
                            pdv[tx + c * 32u] = acc_dv[r][c];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_bwd_dkv_d32_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[16 * 33], sV[16 * 33], sBuf[32 * 33], sP[16 * 33], sDS[16 * 33], sLse[32], sD[32];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_impl<32u, 4u, 32u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sAny);
}

kernel void flash_attn_bwd_dkv_d64_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[16 * 65], sV[16 * 65], sBuf[64 * 33], sP[16 * 33], sDS[16 * 33], sLse[32], sD[32];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_impl<64u, 4u, 64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sAny);
}

kernel void flash_attn_bwd_dkv_d128_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[8 * 129], sV[8 * 129], sBuf[64 * 33], sP[8 * 33], sDS[8 * 33], sLse[32], sD[32];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_impl<128u, 2u, 64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sAny);
}

kernel void flash_attn_bwd_dkv_d256_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[4 * 257], sV[4 * 257], sBuf[64 * 33], sP[4 * 33], sDS[4 * 33], sLse[32], sD[32];
    threadgroup uint sAny[4];
    flash_attn_bwd_dkv_impl<256u, 1u, 64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sAny);
}

// --- Single-Pass Register-Cached LayerNorm, RMSNorm & Softmax (F32 / F16 / BF16) ---

// Helper for LayerNorm forward warp (cols <= 256, 0 barriers) & block (<= 2048, 2 barriers).
// NormParams.flags bits:
//   0..7: intermediate write masks (mean, centered, sq, var, stab, dev, norm, scaled)
//   8: has_residual (x_eff = x + res), 9: write_residual_sum (into buf[13]),
//   16..19: dtype (DTYPE_F32, DTYPE_F16, DTYPE_BF16).
kernel void layernorm_fwd_warp_kernel(
    device const uchar *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const uchar *gamma [[buffer(2)]],
    device const uchar *beta [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    device float *mean_out [[buffer(5)]],
    device uchar *centered_out [[buffer(6)]],
    device uchar *sq_out [[buffer(7)]],
    device float *var_out [[buffer(8)]],
    device float *stab_out [[buffer(9)]],
    device float *dev_out [[buffer(10)]],
    device uchar *norm_out [[buffer(11)]],
    device uchar *scaled_out [[buffer(12)]],
    device const uchar *res_in [[buffer(13)]],
    device uchar *res_out [[buffer(14)]],
    constant NormParams &p [[buffer(15)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    uint dt = (p.flags >> 16) & 0xfu;
    bool has_res = (p.flags & 256u) != 0u;
    bool wr_res = (p.flags & 512u) != 0u;
    float eps = eps_ptr[0];

    float4 vals[2];
    DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 v = load_f4_typed(x, dt, rbase + q);
            if (has_res) {
                v += load_f4_typed(res_in, dt, rbase + q);
                if (wr_res) store_f4_typed(res_out, dt, rbase + q, v);
            }
            vals[k] = v;
            s0 = ds_add_f(ds_add_f(s0, v.x), v.y);
            s1 = ds_add_f(ds_add_f(s1, v.z), v.w);
        }
    }
    float mean = ds_div_ulong(simd_sum_ds(ds_add(s0, s1)), p.cols);

    float vsum = 0.0f;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 c = vals[k] - mean;
            vals[k] = c;
            if ((p.flags & 2u) != 0u) store_f4_typed(centered_out, dt, rbase + q, c);
            float4 sq = c * c;
            if ((p.flags & 4u) != 0u) store_f4_typed(sq_out, dt, rbase + q, sq);
            vsum += (sq.x + sq.y) + (sq.z + sq.w);
        }
    }
    float var = simd_sum(vsum) / float(p.cols);
    float stab = var + eps;
    float dev = sqrt(stab);
    float inv_dev = 1.0f / dev;

    if (tid.x == 0u) {
        if ((p.flags & 1u) != 0u) mean_out[row] = mean;
        if ((p.flags & 8u) != 0u) var_out[row] = var;
        if ((p.flags & 16u) != 0u) stab_out[row] = stab;
        if ((p.flags & 32u) != 0u) dev_out[row] = dev;
    }

    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 n4 = vals[k] * inv_dev;
            if ((p.flags & 64u) != 0u) store_f4_typed(norm_out, dt, rbase + q, n4);
            float4 g4 = load_f4_typed(gamma, dt, q);
            float4 sc4 = n4 * g4;
            if ((p.flags & 128u) != 0u) store_f4_typed(scaled_out, dt, rbase + q, sc4);
            float4 b4 = load_f4_typed(beta, dt, q);
            store_f4_typed(out, dt, rbase + q, sc4 + b4);
        }
    }
}

kernel void layernorm_fwd_block_kernel(
    device const uchar *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const uchar *gamma [[buffer(2)]],
    device const uchar *beta [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    device float *mean_out [[buffer(5)]],
    device uchar *centered_out [[buffer(6)]],
    device uchar *sq_out [[buffer(7)]],
    device float *var_out [[buffer(8)]],
    device float *stab_out [[buffer(9)]],
    device float *dev_out [[buffer(10)]],
    device uchar *norm_out [[buffer(11)]],
    device uchar *scaled_out [[buffer(12)]],
    device const uchar *res_in [[buffer(13)]],
    device uchar *res_out [[buffer(14)]],
    constant NormParams &p [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_ds[8];
    threadgroup float s_f[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    uint dt = (p.flags >> 16) & 0xfu;
    bool has_res = (p.flags & 256u) != 0u;
    bool wr_res = (p.flags & 512u) != 0u;
    float eps = eps_ptr[0];

    float4 vals[2];
    DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 v = load_f4_typed(x, dt, rbase + q);
            if (has_res) {
                v += load_f4_typed(res_in, dt, rbase + q);
                if (wr_res) store_f4_typed(res_out, dt, rbase + q, v);
            }
            vals[k] = v;
            s0 = ds_add_f(ds_add_f(s0, v.x), v.y);
            s1 = ds_add_f(ds_add_f(s1, v.z), v.w);
        }
    }
    float mean = ds_div_ulong(tg256_sum_ds(ds_add(s0, s1), simd_lane, simd_id, s_ds), p.cols);

    float vsum = 0.0f;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 c = vals[k] - mean;
            vals[k] = c;
            if ((p.flags & 2u) != 0u) store_f4_typed(centered_out, dt, rbase + q, c);
            float4 sq = c * c;
            if ((p.flags & 4u) != 0u) store_f4_typed(sq_out, dt, rbase + q, sq);
            vsum += (sq.x + sq.y) + (sq.z + sq.w);
        }
    }
    float var = tg256_sum_f32(vsum, simd_lane, simd_id, s_f) / float(p.cols);
    float stab = var + eps;
    float dev = sqrt(stab);
    float inv_dev = 1.0f / dev;

    if (tid == 0u) {
        if ((p.flags & 1u) != 0u) mean_out[row] = mean;
        if ((p.flags & 8u) != 0u) var_out[row] = var;
        if ((p.flags & 16u) != 0u) stab_out[row] = stab;
        if ((p.flags & 32u) != 0u) dev_out[row] = dev;
    }

    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 n4 = vals[k] * inv_dev;
            if ((p.flags & 64u) != 0u) store_f4_typed(norm_out, dt, rbase + q, n4);
            float4 g4 = load_f4_typed(gamma, dt, q);
            float4 sc4 = n4 * g4;
            if ((p.flags & 128u) != 0u) store_f4_typed(scaled_out, dt, rbase + q, sc4);
            float4 b4 = load_f4_typed(beta, dt, q);
            store_f4_typed(out, dt, rbase + q, sc4 + b4);
        }
    }
}

// Arbitrary-cols LayerNorm forward (1-barrier simd reductions, optional fused residual, typed).
kernel void layernorm_fwd_kernel(
    device const uchar *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const uchar *gamma [[buffer(2)]],
    device const uchar *beta [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    device float *mean_out [[buffer(5)]],
    device uchar *centered_out [[buffer(6)]],
    device uchar *sq_out [[buffer(7)]],
    device float *var_out [[buffer(8)]],
    device float *stab_out [[buffer(9)]],
    device float *dev_out [[buffer(10)]],
    device uchar *norm_out [[buffer(11)]],
    device uchar *scaled_out [[buffer(12)]],
    device const uchar *res_in [[buffer(13)]],
    device uchar *res_out [[buffer(14)]],
    constant NormParams &p [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_ds0[8];
    threadgroup DS s_ds1[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong cols = p.cols;
    ulong base = row * cols;
    uint dt = (p.flags >> 16) & 0xfu;
    bool has_res = (p.flags & 256u) != 0u;
    bool wr_res = (p.flags & 512u) != 0u;

    DS sum_acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        float v = load_scalar_as_f32(x, dt, base + j);
        if (has_res) {
            v += load_scalar_as_f32(res_in, dt, base + j);
            if (wr_res) store_f32_as_scalar(res_out, dt, base + j, v);
        }
        sum_acc = ds_add_f(sum_acc, v);
    }
    float mean = ds_div_ulong(tg256_sum_ds(sum_acc, simd_lane, simd_id, s_ds0), cols);

    DS var_acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = load_scalar_as_f32(x, dt, idx);
        if (has_res) v += load_scalar_as_f32(res_in, dt, idx);
        float c = v - mean;
        if ((p.flags & 2u) != 0u) store_f32_as_scalar(centered_out, dt, idx, c);
        float sq = c * c;
        if ((p.flags & 4u) != 0u) store_f32_as_scalar(sq_out, dt, idx, sq);
        var_acc = ds_add_f(var_acc, sq);
    }
    float var = ds_div_ulong(tg256_sum_ds(var_acc, simd_lane, simd_id, s_ds1), cols);
    float stab = var + eps_ptr[0];
    float dev = sqrt(stab);
    float inv_dev = 1.0f / dev;

    if (tid == 0u) {
        if ((p.flags & 1u) != 0u) mean_out[row] = mean;
        if ((p.flags & 8u) != 0u) var_out[row] = var;
        if ((p.flags & 16u) != 0u) stab_out[row] = stab;
        if ((p.flags & 32u) != 0u) dev_out[row] = dev;
    }

    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = load_scalar_as_f32(x, dt, idx);
        if (has_res) v += load_scalar_as_f32(res_in, dt, idx);
        float c = v - mean;
        float n = c * inv_dev;
        if ((p.flags & 64u) != 0u) store_f32_as_scalar(norm_out, dt, idx, n);
        float sc = n * load_scalar_as_f32(gamma, dt, j);
        if ((p.flags & 128u) != 0u) store_f32_as_scalar(scaled_out, dt, idx, sc);
        store_f32_as_scalar(out, dt, idx, sc + load_scalar_as_f32(beta, dt, j));
    }
}

// Single-pass zero-barrier warp RMSNorm forward (cols <= 256, cols % 4 == 0, optional residual, typed).
kernel void rmsnorm_fwd_warp_kernel(
    device const uchar *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const uchar *scale [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    device uchar *sq_out [[buffer(4)]],
    device float *mean_sq_out [[buffer(5)]],
    device float *stab_out [[buffer(6)]],
    device float *inv_rms_out [[buffer(7)]],
    device uchar *norm_out [[buffer(8)]],
    device const uchar *res_in [[buffer(9)]],
    device uchar *res_out [[buffer(10)]],
    constant NormParams &p [[buffer(11)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    uint dt = (p.flags >> 16) & 0xfu;
    bool has_res = (p.flags & 256u) != 0u;
    bool wr_res = (p.flags & 512u) != 0u;
    float eps = eps_ptr[0];

    float4 vals[2];
    float sq_sum = 0.0f;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 v = load_f4_typed(x, dt, rbase + q);
            if (has_res) {
                v += load_f4_typed(res_in, dt, rbase + q);
                if (wr_res) store_f4_typed(res_out, dt, rbase + q, v);
            }
            vals[k] = v;
            float4 sq = v * v;
            if ((p.flags & 1u) != 0u) store_f4_typed(sq_out, dt, rbase + q, sq);
            sq_sum += (sq.x + sq.y) + (sq.z + sq.w);
        }
    }
    float mean_sq = simd_sum(sq_sum) / float(p.cols);
    float stab = mean_sq + eps;
    float inv_rms = 1.0f / sqrt(stab);

    if (tid.x == 0u) {
        if ((p.flags & 2u) != 0u) mean_sq_out[row] = mean_sq;
        if ((p.flags & 4u) != 0u) stab_out[row] = stab;
        if ((p.flags & 8u) != 0u) inv_rms_out[row] = inv_rms;
    }

    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 n4 = vals[k] * inv_rms;
            if ((p.flags & 16u) != 0u) store_f4_typed(norm_out, dt, rbase + q, n4);
            float4 s4 = load_f4_typed(scale, dt, q);
            store_f4_typed(out, dt, rbase + q, n4 * s4);
        }
    }
}

// Single-pass 1-barrier block RMSNorm forward (256 < cols <= 2048, cols % 4 == 0, optional residual, typed).
kernel void rmsnorm_fwd_block_kernel(
    device const uchar *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const uchar *scale [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    device uchar *sq_out [[buffer(4)]],
    device float *mean_sq_out [[buffer(5)]],
    device float *stab_out [[buffer(6)]],
    device float *inv_rms_out [[buffer(7)]],
    device uchar *norm_out [[buffer(8)]],
    device const uchar *res_in [[buffer(9)]],
    device uchar *res_out [[buffer(10)]],
    constant NormParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_f[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    uint dt = (p.flags >> 16) & 0xfu;
    bool has_res = (p.flags & 256u) != 0u;
    bool wr_res = (p.flags & 512u) != 0u;
    float eps = eps_ptr[0];

    float4 vals[2];
    float sq_sum = 0.0f;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 v = load_f4_typed(x, dt, rbase + q);
            if (has_res) {
                v += load_f4_typed(res_in, dt, rbase + q);
                if (wr_res) store_f4_typed(res_out, dt, rbase + q, v);
            }
            vals[k] = v;
            float4 sq = v * v;
            if ((p.flags & 1u) != 0u) store_f4_typed(sq_out, dt, rbase + q, sq);
            sq_sum += (sq.x + sq.y) + (sq.z + sq.w);
        }
    }
    float mean_sq = tg256_sum_f32(sq_sum, simd_lane, simd_id, s_f) / float(p.cols);
    float stab = mean_sq + eps;
    float inv_rms = 1.0f / sqrt(stab);

    if (tid == 0u) {
        if ((p.flags & 2u) != 0u) mean_sq_out[row] = mean_sq;
        if ((p.flags & 4u) != 0u) stab_out[row] = stab;
        if ((p.flags & 8u) != 0u) inv_rms_out[row] = inv_rms;
    }

    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 n4 = vals[k] * inv_rms;
            if ((p.flags & 16u) != 0u) store_f4_typed(norm_out, dt, rbase + q, n4);
            float4 s4 = load_f4_typed(scale, dt, q);
            store_f4_typed(out, dt, rbase + q, n4 * s4);
        }
    }
}

kernel void rmsnorm_fwd_kernel(
    device const uchar *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const uchar *scale [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    device uchar *sq_out [[buffer(4)]],
    device float *mean_sq_out [[buffer(5)]],
    device float *stab_out [[buffer(6)]],
    device float *inv_rms_out [[buffer(7)]],
    device uchar *norm_out [[buffer(8)]],
    device const uchar *res_in [[buffer(9)]],
    device uchar *res_out [[buffer(10)]],
    constant NormParams &p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_ds[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong cols = p.cols;
    ulong base = row * cols;
    uint dt = (p.flags >> 16) & 0xfu;
    bool has_res = (p.flags & 256u) != 0u;
    bool wr_res = (p.flags & 512u) != 0u;

    DS sq_acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = load_scalar_as_f32(x, dt, idx);
        if (has_res) {
            v += load_scalar_as_f32(res_in, dt, idx);
            if (wr_res) store_f32_as_scalar(res_out, dt, idx, v);
        }
        float sq = v * v;
        if ((p.flags & 1u) != 0u) store_f32_as_scalar(sq_out, dt, idx, sq);
        sq_acc = ds_add_f(sq_acc, sq);
    }
    float mean_sq = ds_div_ulong(tg256_sum_ds(sq_acc, simd_lane, simd_id, s_ds), cols);
    float stab = mean_sq + eps_ptr[0];
    float inv_rms = 1.0f / sqrt(stab);

    if (tid == 0u) {
        if ((p.flags & 2u) != 0u) mean_sq_out[row] = mean_sq;
        if ((p.flags & 4u) != 0u) stab_out[row] = stab;
        if ((p.flags & 8u) != 0u) inv_rms_out[row] = inv_rms;
    }

    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = load_scalar_as_f32(x, dt, idx);
        if (has_res) v += load_scalar_as_f32(res_in, dt, idx);
        float n = v * inv_rms;
        if ((p.flags & 16u) != 0u) store_f32_as_scalar(norm_out, dt, idx, n);
        store_f32_as_scalar(out, dt, idx, n * load_scalar_as_f32(scale, dt, j));
    }
}

// Fused LayerNorm/RMSNorm backward d_gamma (+ optional d_beta) with DS compensated sums.
// Vectorized float4 version for cols % 4 == 0 (16x16 TG -> 64 cols/TG).
kernel void norm_bwd_dgb_vec4_kernel(
    device const float4 *dy [[buffer(0)]],
    device const float4 *norm [[buffer(1)]],
    device float4 *dgamma [[buffer(2)]],
    device float4 *dbeta [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup DS s_dg0[16][16], s_dg1[16][16], s_dg2[16][16], s_dg3[16][16];
    threadgroup DS s_db0[16][16], s_db1[16][16], s_db2[16][16], s_db3[16][16];
    uint tx = tid.x, ty = tid.y;
    bool has_db = (p.flags & 1u) != 0u;
    ulong quads = p.cols >> 2;

    for (ulong q_base = ulong(tgid.x) * 16ul; q_base < quads; q_base += ulong(ntg.x) * 16ul) {
        ulong q = q_base + ulong(tx);
        DS g0 = {0.0f, 0.0f}, g1 = {0.0f, 0.0f}, g2 = {0.0f, 0.0f}, g3 = {0.0f, 0.0f};
        DS b0 = {0.0f, 0.0f}, b1 = {0.0f, 0.0f}, b2 = {0.0f, 0.0f}, b3 = {0.0f, 0.0f};
        if (q < quads) {
            for (ulong r = ulong(ty); r < p.rows; r += 16ul) {
                ulong idx = r * quads + q;
                float4 d = dy[idx];
                float4 n = norm[idx];
                float4 dn = d * n;
                g0 = ds_add_f(g0, dn.x); g1 = ds_add_f(g1, dn.y);
                g2 = ds_add_f(g2, dn.z); g3 = ds_add_f(g3, dn.w);
                if (has_db) {
                    b0 = ds_add_f(b0, d.x); b1 = ds_add_f(b1, d.y);
                    b2 = ds_add_f(b2, d.z); b3 = ds_add_f(b3, d.w);
                }
            }
        }
        s_dg0[ty][tx] = g0; s_dg1[ty][tx] = g1; s_dg2[ty][tx] = g2; s_dg3[ty][tx] = g3;
        if (has_db) {
            s_db0[ty][tx] = b0; s_db1[ty][tx] = b1; s_db2[ty][tx] = b2; s_db3[ty][tx] = b3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 8u; st > 0u; st >>= 1u) {
            if (ty < st) {
                s_dg0[ty][tx] = ds_add(s_dg0[ty][tx], s_dg0[ty + st][tx]);
                s_dg1[ty][tx] = ds_add(s_dg1[ty][tx], s_dg1[ty + st][tx]);
                s_dg2[ty][tx] = ds_add(s_dg2[ty][tx], s_dg2[ty + st][tx]);
                s_dg3[ty][tx] = ds_add(s_dg3[ty][tx], s_dg3[ty + st][tx]);
                if (has_db) {
                    s_db0[ty][tx] = ds_add(s_db0[ty][tx], s_db0[ty + st][tx]);
                    s_db1[ty][tx] = ds_add(s_db1[ty][tx], s_db1[ty + st][tx]);
                    s_db2[ty][tx] = ds_add(s_db2[ty][tx], s_db2[ty + st][tx]);
                    s_db3[ty][tx] = ds_add(s_db3[ty][tx], s_db3[ty + st][tx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ty == 0u && q < quads) {
            dgamma[q] = float4(ds_to_float(s_dg0[0][tx]), ds_to_float(s_dg1[0][tx]),
                               ds_to_float(s_dg2[0][tx]), ds_to_float(s_dg3[0][tx]));
            if (has_db) {
                dbeta[q] = float4(ds_to_float(s_db0[0][tx]), ds_to_float(s_db1[0][tx]),
                                  ds_to_float(s_db2[0][tx]), ds_to_float(s_db3[0][tx]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused LayerNorm/RMSNorm backward d_gamma (+ optional d_beta) with DS compensated sums.
kernel void norm_bwd_dgb_kernel(
    device const float *dy [[buffer(0)]],
    device const float *norm [[buffer(1)]],
    device float *dgamma [[buffer(2)]],
    device float *dbeta [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup DS s_dg[16][16];
    threadgroup DS s_db[16][16];
    uint tx = tid.x, ty = tid.y;
    bool has_db = (p.flags & 1u) != 0u;

    for (ulong col_base = ulong(tgid.x) * 16ul; col_base < p.cols; col_base += ulong(ntg.x) * 16ul) {
        ulong col = col_base + ulong(tx);
        DS g_acc = {0.0f, 0.0f};
        DS b_acc = {0.0f, 0.0f};
        if (col < p.cols) {
            for (ulong r = ulong(ty); r < p.rows; r += 16ul) {
                ulong idx = r * p.cols + col;
                float d = dy[idx];
                g_acc = ds_add_f(g_acc, d * norm[idx]);
                if (has_db) b_acc = ds_add_f(b_acc, d);
            }
        }
        s_dg[ty][tx] = g_acc;
        s_db[ty][tx] = b_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 8u; stride > 0u; stride >>= 1u) {
            if (ty < stride) {
                s_dg[ty][tx] = ds_add(s_dg[ty][tx], s_dg[ty + stride][tx]);
                if (has_db) s_db[ty][tx] = ds_add(s_db[ty][tx], s_db[ty + stride][tx]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ty == 0u && col < p.cols) {
            dgamma[col] = ds_to_float(s_dg[0][tx]);
            if (has_db) dbeta[col] = ds_to_float(s_db[0][tx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Register-cached zero-barrier warp LayerNorm backward d_x (cols <= 256, cols % 4 == 0).
kernel void layernorm_bwd_dx_warp_kernel(
    device const float4 *dy [[buffer(0)]],
    device const float4 *norm [[buffer(1)]],
    device const float *dev [[buffer(2)]],
    device const float4 *gamma [[buffer(3)]],
    device const float *scale1_ptr [[buffer(4)]],
    device const float *scale2_ptr [[buffer(5)]],
    device float4 *dx [[buffer(6)]],
    constant NormParams &p [[buffer(7)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    float s1_scale = scale2_ptr[0];
    float s2_scale = scale1_ptr[0];

    float4 dg_reg[2], nv_reg[2];
    DS s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 dg = dy[rbase + q] * gamma[q];
            float4 nv = norm[rbase + q];
            dg_reg[k] = dg;
            nv_reg[k] = nv;
            s1 = ds_add_f(ds_add_f(ds_add_f(ds_add_f(s1, dg.x), dg.y), dg.z), dg.w);
            float4 p4 = dg * nv;
            s2 = ds_add_f(ds_add_f(ds_add_f(ds_add_f(s2, p4.x), p4.y), p4.z), p4.w);
        }
    }
    float m1 = ds_to_float(simd_sum_ds(s1)) * s1_scale;
    float m2 = ds_to_float(simd_sum_ds(s2)) * s2_scale;
    float inv_d = 1.0f / dev[row];
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            dx[rbase + q] = (dg_reg[k] - m1 - nv_reg[k] * m2) * inv_d;
        }
    }
}

// Register-cached 2-barrier block LayerNorm backward d_x (256 < cols <= 2048, cols % 4 == 0).
kernel void layernorm_bwd_dx_block_kernel(
    device const float4 *dy [[buffer(0)]],
    device const float4 *norm [[buffer(1)]],
    device const float *dev [[buffer(2)]],
    device const float4 *gamma [[buffer(3)]],
    device const float *scale1_ptr [[buffer(4)]],
    device const float *scale2_ptr [[buffer(5)]],
    device float4 *dx [[buffer(6)]],
    constant NormParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s1_w[8], s2_w[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    float s1_scale = scale2_ptr[0];
    float s2_scale = scale1_ptr[0];

    float4 dg_reg[2], nv_reg[2];
    DS s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 dg = dy[rbase + q] * gamma[q];
            float4 nv = norm[rbase + q];
            dg_reg[k] = dg; nv_reg[k] = nv;
            s1 = ds_add_f(ds_add_f(ds_add_f(ds_add_f(s1, dg.x), dg.y), dg.z), dg.w);
            float4 p4 = dg * nv;
            s2 = ds_add_f(ds_add_f(ds_add_f(ds_add_f(s2, p4.x), p4.y), p4.z), p4.w);
        }
    }
    float m1 = ds_to_float(tg256_sum_ds(s1, simd_lane, simd_id, s1_w)) * s1_scale;
    float m2 = ds_to_float(tg256_sum_ds(s2, simd_lane, simd_id, s2_w)) * s2_scale;
    float inv_d = 1.0f / dev[row];
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) dx[rbase + q] = (dg_reg[k] - m1 - nv_reg[k] * m2) * inv_d;
    }
}

kernel void layernorm_bwd_dx_kernel(
    device const float *dy [[buffer(0)]],
    device const float *norm [[buffer(1)]],
    device const float *dev [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    device const float *scale1_ptr [[buffer(4)]],
    device const float *scale2_ptr [[buffer(5)]],
    device float *dx [[buffer(6)]],
    constant NormParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s1_w[8];
    threadgroup DS s2_w[8];
    float s1_scale = scale2_ptr[0];
    float s2_scale = scale1_ptr[0];
    ulong cols = p.cols;

    for (ulong row = ulong(tgid); row < p.rows; row += ulong(ntg)) {
        ulong base = row * cols;
        DS s1 = {0.0f, 0.0f};
        DS s2 = {0.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * gamma[j];
            s1 = ds_add_f(s1, dg);
            s2 = ds_add_f(s2, dg * norm[idx]);
        }
        float m1 = ds_to_float(tg256_sum_ds(s1, simd_lane, simd_id, s1_w)) * s1_scale;
        float m2 = ds_to_float(tg256_sum_ds(s2, simd_lane, simd_id, s2_w)) * s2_scale;
        float inv_d = 1.0f / dev[row];
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * gamma[j];
            dx[idx] = (dg - m1 - norm[idx] * m2) * inv_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Register-cached zero-barrier warp RMSNorm backward d_x (cols <= 256, cols % 4 == 0).
kernel void rmsnorm_bwd_dx_warp_kernel(
    device const float4 *dy [[buffer(0)]],
    device const float4 *norm [[buffer(1)]],
    device const float *inv_rms [[buffer(2)]],
    device const float4 *scale [[buffer(3)]],
    device const float *coeff1_ptr [[buffer(4)]],
    device const float *coeff2_ptr [[buffer(5)]],
    device float4 *dx [[buffer(6)]],
    constant NormParams &p [[buffer(7)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    float scale_m2 = 2.0f * coeff1_ptr[0] * coeff2_ptr[0];

    float4 dg_reg[2], nv_reg[2];
    DS s2 = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 dg = dy[rbase + q] * scale[q];
            float4 nv = norm[rbase + q];
            dg_reg[k] = dg;
            nv_reg[k] = nv;
            float4 p4 = dg * nv;
            s2 = ds_add_f(ds_add_f(ds_add_f(ds_add_f(s2, p4.x), p4.y), p4.z), p4.w);
        }
    }
    float m2 = ds_to_float(simd_sum_ds(s2)) * scale_m2;
    float r = inv_rms[row];
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            dx[rbase + q] = (dg_reg[k] + nv_reg[k] * m2) * r;
        }
    }
}

// Register-cached 1-barrier block RMSNorm backward d_x (256 < cols <= 2048, cols % 4 == 0).
kernel void rmsnorm_bwd_dx_block_kernel(
    device const float4 *dy [[buffer(0)]],
    device const float4 *norm [[buffer(1)]],
    device const float *inv_rms [[buffer(2)]],
    device const float4 *scale [[buffer(3)]],
    device const float *coeff1_ptr [[buffer(4)]],
    device const float *coeff2_ptr [[buffer(5)]],
    device float4 *dx [[buffer(6)]],
    constant NormParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s2_w[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    float scale_m2 = 2.0f * coeff1_ptr[0] * coeff2_ptr[0];

    float4 dg_reg[2], nv_reg[2];
    DS s2 = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 dg = dy[rbase + q] * scale[q];
            float4 nv = norm[rbase + q];
            dg_reg[k] = dg; nv_reg[k] = nv;
            float4 p4 = dg * nv;
            s2 = ds_add_f(ds_add_f(ds_add_f(ds_add_f(s2, p4.x), p4.y), p4.z), p4.w);
        }
    }
    float m2 = ds_to_float(tg256_sum_ds(s2, simd_lane, simd_id, s2_w)) * scale_m2;
    float r = inv_rms[row];
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) dx[rbase + q] = (dg_reg[k] + nv_reg[k] * m2) * r;
    }
}

kernel void rmsnorm_bwd_dx_kernel(
    device const float *dy [[buffer(0)]],
    device const float *norm [[buffer(1)]],
    device const float *inv_rms [[buffer(2)]],
    device const float *scale [[buffer(3)]],
    device const float *coeff1_ptr [[buffer(4)]],
    device const float *coeff2_ptr [[buffer(5)]],
    device float *dx [[buffer(6)]],
    constant NormParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s2_w[8];
    float scale_m2 = 2.0f * coeff1_ptr[0] * coeff2_ptr[0];
    ulong cols = p.cols;

    for (ulong row = ulong(tgid); row < p.rows; row += ulong(ntg)) {
        ulong base = row * cols;
        DS s2 = {0.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * scale[j];
            s2 = ds_add_f(s2, dg * norm[idx]);
        }
        float m2 = ds_to_float(tg256_sum_ds(s2, simd_lane, simd_id, s2_w)) * scale_m2;
        float r = inv_rms[row];
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * scale[j];
            dx[idx] = (dg + norm[idx] * m2) * r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Single-pass zero-barrier warp fused Softmax (cols <= 256, cols % 4 == 0): 1 global read, 1 exp()!
kernel void softmax_fused_warp_kernel(
    device const float4 *x [[buffer(0)]],
    device const float *scale_ptr [[buffer(1)]],
    device const float4 *mask [[buffer(2)]],
    device float4 *exp_out [[buffer(3)]],
    device float4 *scaled_out [[buffer(4)]],
    device float4 *masked_out [[buffer(5)]],
    device float4 *log_out [[buffer(6)]],
    constant SoftmaxFusedParams &p [[buffer(7)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    bool has_scale = (p.flags & 1u) != 0u;
    bool has_mask = (p.flags & 2u) != 0u;
    bool write_log = (p.flags & 16u) != 0u;
    float sc = has_scale ? scale_ptr[0] : 1.0f;
    ulong mbase = has_mask ? ((row % p.mask_rows) * quads) : 0ul;

    float4 vals[2];
    float lmax = -INFINITY;
    bool has_val = false;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 v = x[rbase + q];
            if (has_scale) {
                v *= sc;
                if ((p.flags & 4u) != 0u) scaled_out[rbase + q] = v;
            }
            if (has_mask) {
                v += mask[mbase + q];
                if ((p.flags & 8u) != 0u) masked_out[rbase + q] = v;
            }
            vals[k] = v;
            float m0 = heme_max_nan(heme_max_nan(v.x, v.y), heme_max_nan(v.z, v.w));
            lmax = has_val ? heme_max_nan(lmax, m0) : m0;
            has_val = true;
        }
    }
    bool valid = false;
    float peak = simd_max_nan_valid(lmax, has_val, valid);

    float4 exps[2];
    DS lsum = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 d = vals[k] - peak;
            vals[k] = d;
            float4 e = exp(d);
            exps[k] = e;
            lsum = ds_add_f(ds_add_f(ds_add_f(ds_add_f(lsum, e.x), e.y), e.z), e.w);
        }
    }
    float total = ds_to_float(simd_sum_ds(lsum));
    float inv_sum = 1.0f / total;
    float shift = write_log ? log(total) : 0.0f;

    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            if (write_log) {
                float4 lp = vals[k] - shift;
                log_out[rbase + q] = lp;
                exp_out[rbase + q] = exp(lp);
            } else {
                exp_out[rbase + q] = exps[k] * inv_sum;
            }
        }
    }
}

// Single-pass 2-barrier block fused Softmax (256 < cols <= 2048, cols % 4 == 0).
kernel void softmax_fused_block_kernel(
    device const float4 *x [[buffer(0)]],
    device const float *scale_ptr [[buffer(1)]],
    device const float4 *mask [[buffer(2)]],
    device float4 *exp_out [[buffer(3)]],
    device float4 *scaled_out [[buffer(4)]],
    device float4 *masked_out [[buffer(5)]],
    device float4 *log_out [[buffer(6)]],
    constant SoftmaxFusedParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8];
    threadgroup uchar s_v[8];
    threadgroup DS s_w[8];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    bool has_scale = (p.flags & 1u) != 0u;
    bool has_mask = (p.flags & 2u) != 0u;
    bool write_log = (p.flags & 16u) != 0u;
    float sc = has_scale ? scale_ptr[0] : 1.0f;
    ulong mbase = has_mask ? ((row % p.mask_rows) * quads) : 0ul;

    float4 vals[2];
    float lmax = -INFINITY;
    bool has_val = false;
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 v = x[rbase + q];
            if (has_scale) {
                v *= sc;
                if ((p.flags & 4u) != 0u) scaled_out[rbase + q] = v;
            }
            if (has_mask) {
                v += mask[mbase + q];
                if ((p.flags & 8u) != 0u) masked_out[rbase + q] = v;
            }
            vals[k] = v;
            float m0 = heme_max_nan(heme_max_nan(v.x, v.y), heme_max_nan(v.z, v.w));
            lmax = has_val ? heme_max_nan(lmax, m0) : m0;
            has_val = true;
        }
    }
    float peak = tg256_max_nan(lmax, has_val, simd_lane, simd_id, s_m, s_v);

    float4 exps[2];
    DS lsum = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            float4 d = vals[k] - peak;
            vals[k] = d;
            float4 e = exp(d);
            exps[k] = e;
            lsum = ds_add_f(ds_add_f(ds_add_f(ds_add_f(lsum, e.x), e.y), e.z), e.w);
        }
    }
    float total = ds_to_float(tg256_sum_ds(lsum, simd_lane, simd_id, s_w));
    float inv_sum = 1.0f / total;
    float shift = write_log ? log(total) : 0.0f;

    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid) + ulong(k) * ulong(TG_SIZE);
        if (q < quads) {
            if (write_log) {
                float4 lp = vals[k] - shift;
                log_out[rbase + q] = lp;
                exp_out[rbase + q] = exp(lp);
            } else {
                exp_out[rbase + q] = exps[k] * inv_sum;
            }
        }
    }
}

kernel void softmax_fused_kernel(
    device const float *x [[buffer(0)]],
    device const float *scale_ptr [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *exp_out [[buffer(3)]],
    device float *scaled_out [[buffer(4)]],
    device float *masked_out [[buffer(5)]],
    device float *log_out [[buffer(6)]],
    constant SoftmaxFusedParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_m[8];
    threadgroup uchar s_v[8];
    threadgroup DS s_w[8];

    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong cols = p.cols;
    ulong base = row * cols;
    bool has_scale = (p.flags & 1u) != 0u;
    bool has_mask = (p.flags & 2u) != 0u;
    float sc = has_scale ? scale_ptr[0] : 1.0f;
    ulong mbase = has_mask ? ((row % p.mask_rows) * cols) : 0ul;

    float local_max = -INFINITY;
    bool has_val = false;
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        if (has_scale) {
            v = v * sc;
            if ((p.flags & 4u) != 0u) scaled_out[idx] = v;
        }
        if (has_mask) {
            v = v + mask[mbase + j];
            if ((p.flags & 8u) != 0u) masked_out[idx] = v;
        }
        local_max = has_val ? heme_max_nan(local_max, v) : v;
        has_val = true;
    }
    float peak = tg256_max_nan(local_max, has_val, simd_lane, simd_id, s_m, s_v);

    DS local_sum = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        if (has_scale) v = v * sc;
        if (has_mask) v = v + mask[mbase + j];
        local_sum = ds_add_f(local_sum, exp(v - peak));
    }
    float shift = log(ds_to_float(tg256_sum_ds(local_sum, simd_lane, simd_id, s_w)));

    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        if (has_scale) v = v * sc;
        if (has_mask) v = v + mask[mbase + j];
        float lp = (v - peak) - shift;
        if ((p.flags & 16u) != 0u) log_out[idx] = lp;
        exp_out[idx] = exp(lp);
    }
}

// Zero-barrier register-cached warp Softmax backward (cols <= 256, cols % 4 == 0).
kernel void softmax_bwd_warp_kernel(
    device const float4 *dp [[buffer(0)]],
    device const float4 *probs [[buffer(1)]],
    device const float *scale_ptr [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    constant SoftmaxBwdParams &p [[buffer(4)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    ulong row = ulong(tgid2.x) * 4ul + ulong(tid.y);
    if (row >= p.rows) return;
    ulong quads = p.cols >> 2;
    ulong rbase = row * quads;
    float sc = (p.has_scale != 0u) ? scale_ptr[0] : 1.0f;

    float4 dp_r[2], pr_r[2];
    DS acc = {0.0f, 0.0f};
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            float4 d = dp[rbase + q];
            float4 pr = probs[rbase + q];
            dp_r[k] = d; pr_r[k] = pr;
            float4 p4 = d * pr;
            acc = ds_add_f(ds_add_f(ds_add_f(ds_add_f(acc, p4.x), p4.y), p4.z), p4.w);
        }
    }
    float dot = ds_to_float(simd_sum_ds(acc));
    for (uint k = 0u; k < 2u; ++k) {
        ulong q = ulong(tid.x) + ulong(k) * 32ul;
        if (q < quads) {
            out[rbase + q] = (dp_r[k] * pr_r[k] - pr_r[k] * dot) * sc;
        }
    }
}

kernel void softmax_bwd_kernel(
    device const float *dp [[buffer(0)]],
    device const float *probs [[buffer(1)]],
    device const float *scale_ptr [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SoftmaxBwdParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_w[8];
    float sc = (p.has_scale != 0u) ? scale_ptr[0] : 1.0f;
    ulong cols = p.cols;

    for (ulong row = ulong(tgid); row < p.rows; row += ulong(ntg)) {
        ulong base = row * cols;
        DS acc = {0.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            acc = ds_add_f(acc, dp[idx] * probs[idx]);
        }
        float dot = ds_to_float(tg256_sum_ds(acc, simd_lane, simd_id, s_w));
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float pr = probs[idx];
            out[idx] = (dp[idx] * pr - pr * dot) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- Fused Pointwise, Activation, SwiGLU/GeGLU, ReLU-Bwd & MSE Kernels ---

// SwiGLU / GeGLU: out = act(gate) * up (F32 / F16 / BF16, float4 vectorized).
kernel void swiglu_vec4_kernel(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant SwiGluParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    ulong act_op = (p.is_gelu != 0u) ? OP_GELU : OP_SILU;
    if (q < quads) {
        float4 g = load_f4_typed(gate, p.dtype, q);
        float4 u = load_f4_typed(up, p.dtype, q);
        float4 a = float4(apply_unary(act_op, g.x), apply_unary(act_op, g.y),
                          apply_unary(act_op, g.z), apply_unary(act_op, g.w));
        store_f4_typed(out, p.dtype, q, a * u);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float g = load_scalar_as_f32(gate, p.dtype, i);
            float u = load_scalar_as_f32(up, p.dtype, i);
            store_f32_as_scalar(out, p.dtype, i, apply_unary(act_op, g) * u);
        }
    }
}

// Fused 2D row/col broadcast binary + unary (F32 / F16 / BF16, float4 vectorized).
// p.flags: bit 0 = col_bcast, bit 1 = write_mid.
kernel void broadcast2d_unary_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *mid_out [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant Bcast2DParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    ulong quads = p.cols >> 2;
    ulong q = ulong(gid.x);
    ulong r = ulong(gid.y);
    if (q >= quads || r >= p.rows) return;
    ulong idx = r * quads + q;
    ulong bin_op = ulong(p.op);
    ulong un_op = ulong(p.op2);
    float4 x = load_f4_typed(a, p.dtype, idx);
    float4 m;
    if ((p.flags & 1u) == 0u) {
        float4 y = load_f4_typed(b, p.dtype, q);
        m = float4(apply_binary(bin_op, x.x, y.x), apply_binary(bin_op, x.y, y.y),
                   apply_binary(bin_op, x.z, y.z), apply_binary(bin_op, x.w, y.w));
    } else {
        float s = load_scalar_as_f32(b, p.dtype, r);
        m = float4(apply_binary(bin_op, x.x, s), apply_binary(bin_op, x.y, s),
                   apply_binary(bin_op, x.z, s), apply_binary(bin_op, x.w, s));
    }
    if ((p.flags & 2u) != 0u) store_f4_typed(mid_out, p.dtype, idx, m);
    float4 res = float4(apply_unary(un_op, m.x), apply_unary(un_op, m.y),
                        apply_unary(un_op, m.z), apply_unary(un_op, m.w));
    store_f4_typed(out, p.dtype, idx, res);
}

// Fused scalar scale + 2D row add (float4). p.flags bit 1 = write_scaled.
kernel void scale_add_row_vec4_kernel(
    device const float4 *x [[buffer(0)]],
    device const float *scale_ptr [[buffer(1)]],
    device const float4 *row_b [[buffer(2)]],
    device float4 *scaled_out [[buffer(3)]],
    device float4 *out [[buffer(4)]],
    constant Bcast2DParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    ulong quads = p.cols >> 2;
    ulong q = ulong(gid.x);
    ulong r = ulong(gid.y);
    if (q >= quads || r >= p.rows) return;
    ulong idx = r * quads + q;
    float sc = scale_ptr[0];
    float4 s4 = x[idx] * sc;
    if ((p.flags & 2u) != 0u) scaled_out[idx] = s4;
    out[idx] = s4 + row_b[q];
}

// Fused scalar binary op + broadcast fill (float4). p.op2 bit 0 = write_scalar.
kernel void scalar_op_fill_vec4_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *scalar_out [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Bcast2DParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    float v = apply_binary(ulong(p.op), a[0], b[0]);
    if (gid == 0u && (p.flags & 2u) != 0u) scalar_out[0] = v;
    ulong count = p.rows;
    ulong q = ulong(gid);
    ulong quads = count >> 2;
    if (q < quads && (p.flags & 1u) != 0u) {
        ((device float4 *)out)[q] = float4(v);
        return;
    }
    ulong base = q << 2;
    for (ulong k = 0ul; k < 4ul && base + k < count; ++k) {
        out[base + k] = v;
    }
}

// Fused consecutive flat elementwise pair (6 modes matching CUDA flat_pair_kernel, float4).
inline float eval_flat_pair(uint mode, ulong op1, ulong op2, float va, float vb, float vc, float sc) {
    if (mode == 0u) return apply_unary(op2, apply_binary(op1, va, vb));
    if (mode == 1u) return apply_binary(op2, apply_unary(op1, va), vb);
    if (mode == 2u) return apply_binary(op2, vb, apply_unary(op1, va));
    if (mode == 3u) return apply_binary(op2, apply_binary(op1, va, vb), vc);
    if (mode == 4u) return apply_binary(op2, vc, apply_binary(op1, va, vb));
    return apply_binary(op2, apply_binary(op1, va, vb), sc);
}

kernel void flat_pair_vec4_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device const uchar *c [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant FlatPairParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    ulong op1 = ulong(p.op1), op2 = ulong(p.op2);
    bool need_c = (p.mode == 3u || p.mode == 4u);
    float sc = (p.mode == 5u) ? load_scalar_as_f32(c, p.dtype, 0ul) : 0.0f;
    if (q < quads) {
        float4 xa = load_f4_typed(a, p.dtype, q);
        float4 xb = load_f4_typed(b, p.dtype, q);
        float4 xc = need_c ? load_f4_typed(c, p.dtype, q) : float4(0.0f);
        float4 res = float4(
            eval_flat_pair(p.mode, op1, op2, xa.x, xb.x, xc.x, sc),
            eval_flat_pair(p.mode, op1, op2, xa.y, xb.y, xc.y, sc),
            eval_flat_pair(p.mode, op1, op2, xa.z, xb.z, xc.z, sc),
            eval_flat_pair(p.mode, op1, op2, xa.w, xb.w, xc.w, sc));
        store_f4_typed(out, p.dtype, q, res);
        return;
    }
    if (q == quads) {
        for (ulong i = quads << 2; i < p.count; ++i) {
            float va = load_scalar_as_f32(a, p.dtype, i);
            float vb = load_scalar_as_f32(b, p.dtype, i);
            float vc = need_c ? load_scalar_as_f32(c, p.dtype, i) : 0.0f;
            store_f32_as_scalar(out, p.dtype, i, eval_flat_pair(p.mode, op1, op2, va, vb, vc, sc));
        }
    }
}

// Fused ReLU backward: mask = positive(act); dx = dy * mask (float4).
kernel void relu_bwd_vec4_kernel(
    device const float *dy [[buffer(0)]],
    device const float *act [[buffer(1)]],
    device float *mask_out [[buffer(2)]],
    device float *dx_out [[buffer(3)]],
    constant OptStepParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    bool wr_mask = (p.flags & 1u) != 0u;
    bool vec_ok = (p.flags & 2u) != 0u;
    if (vec_ok && q < quads) {
        float4 g = ((device const float4 *)dy)[q];
        float4 a = ((device const float4 *)act)[q];
        float4 m = select(float4(0.0f), float4(1.0f), a > float4(0.0f));
        if (wr_mask) ((device float4 *)mask_out)[q] = m;
        ((device float4 *)dx_out)[q] = g * m;
        return;
    }
    ulong base = q << 2;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        ulong i = base + k;
        float m = act[i] > 0.0f ? 1.0f : 0.0f;
        if (wr_mask) mask_out[i] = m;
        dx_out[i] = dy[i] * m;
    }
}

// Fused MSE forward + backward (7 ops -> 1 kernel, single-stage for n <= 16384).
kernel void mse_fwd_bwd_kernel(
    device const float *y [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device const float *seed_ptr [[buffer(2)]],
    device const float *inv_n_ptr [[buffer(3)]],
    device float *loss_out [[buffer(4)]],
    device float *dy_out [[buffer(5)]],
    constant MseParams &p [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_w[8];
    float scale = 2.0f * seed_ptr[0] * inv_n_ptr[0];
    ulong n = p.count;
    ulong quads = n >> 2;
    DS local_s = {0.0f, 0.0f};
    if (quads > 0ul && ((p.parts & 1ul) != 0ul)) {
        device const float4 *py = (device const float4 *)y;
        device const float4 *pt = (device const float4 *)target;
        device float4 *pdy = (device float4 *)dy_out;
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
        for (ulong i = ulong(tid); i < quads; i += ulong(TG_SIZE)) {
            float4 r = py[i] - pt[i];
            pdy[i] = r * scale;
            s0 = ds_add_f(s0, r.x * r.x);
            s1 = ds_add_f(s1, r.y * r.y);
            s2 = ds_add_f(s2, r.z * r.z);
            s3 = ds_add_f(s3, r.w * r.w);
        }
        local_s = ds_add(ds_add(s0, s1), ds_add(s2, s3));
        for (ulong i = (quads << 2) + ulong(tid); i < n; i += ulong(TG_SIZE)) {
            float r = y[i] - target[i];
            dy_out[i] = r * scale;
            local_s = ds_add_f(local_s, r * r);
        }
    } else {
        for (ulong i = ulong(tid); i < n; i += ulong(TG_SIZE)) {
            float r = y[i] - target[i];
            dy_out[i] = r * scale;
            local_s = ds_add_f(local_s, r * r);
        }
    }
    DS total = tg256_sum_ds(local_s, simd_lane, simd_id, s_w);
    if (tid == 0u) loss_out[0] = ds_div_ulong(total, n);
}

// Two-stage MSE forward + backward Stage 1 for n > 16384.
kernel void mse_fwd_bwd_part_kernel(
    device const float *y [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device const float *seed_ptr [[buffer(2)]],
    device const float *inv_n_ptr [[buffer(3)]],
    device DS *partial [[buffer(4)]],
    device float *dy_out [[buffer(5)]],
    constant MseParams &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DS s_w[8];
    float scale = 2.0f * seed_ptr[0] * inv_n_ptr[0];
    ulong n = p.count;
    ulong parts = p.parts;
    ulong part = ulong(tgid);
    if (part >= parts) return;
    ulong stride = parts * ulong(TG_SIZE);
    DS local_s = {0.0f, 0.0f};
    for (ulong i = part * ulong(TG_SIZE) + ulong(tid); i < n; i += stride) {
        float r = y[i] - target[i];
        dy_out[i] = r * scale;
        local_s = ds_add_f(local_s, r * r);
    }
    DS total = tg256_sum_ds(local_s, simd_lane, simd_id, s_w);
    if (tid == 0u) partial[part] = total;
}

// --- Vectorized Optimizers (Individual + Metal 3 Multi-Tensor Adam/SGD + MLP2 Whole-Graph) ---

kernel void adam_powers_kernel(
    device const float *p1 [[buffer(0)]],
    device const float *b1 [[buffer(1)]],
    device const float *one [[buffer(2)]],
    device const float *p2 [[buffer(3)]],
    device const float *b2 [[buffer(4)]],
    device float *p1_out [[buffer(5)]],
    device float *c1_out [[buffer(6)]],
    device float *p2_out [[buffer(7)]],
    device float *c2_out [[buffer(8)]],
    device atomic_int *invalid [[buffer(9)]],
    constant AdamPowersParams &p [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    float o = one[0];
    float n1 = p1[0] * b1[0];
    float n2 = p2[0] * b2[0];
    p1_out[0] = n1;
    c1_out[0] = o - n1;
    p2_out[0] = n2;
    c2_out[0] = o - n2;
    if ((((p.flags & 1u) != 0u) && !isfinite(n1)) ||
        (((p.flags & 2u) != 0u) && !isfinite(n2))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

inline bool adam_update_elem(
    float g, float m, float v, float w,
    thread float &mn, thread float &vn, thread float &wn,
    float a1, float a2, float b1, float b2, float inv_c1, float inv_c2,
    float eps, float lr, float wd, bool has_wd, bool chk_m, bool chk_v, bool chk_w)
{
    mn = m * b1 + g * a1;
    vn = v * b2 + (g * g) * a2;
    float dir = (mn * inv_c1) / (sqrt(vn * inv_c2) + eps);
    float delta = has_wd ? (dir + w * wd) : dir;
    wn = w - delta * lr;
    return (chk_m && !isfinite(mn)) || (chk_v && !isfinite(vn)) || (chk_w && !isfinite(wn));
}

// Vectorized Adam/AdamW single-tensor kernel (float4 + precomputed inv_c1/inv_c2 + simd_any).
kernel void adam_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *w_in [[buffer(3)]],
    device float *m_out [[buffer(4)]],
    device float *v_out [[buffer(5)]],
    device float *w_out [[buffer(6)]],
    device const float *a1_ptr [[buffer(7)]],
    device const float *a2_ptr [[buffer(8)]],
    device const float *b1_ptr [[buffer(9)]],
    device const float *b2_ptr [[buffer(10)]],
    device const float *c1_ptr [[buffer(11)]],
    device const float *c2_ptr [[buffer(12)]],
    device const float *eps_ptr [[buffer(13)]],
    device const float *lr_ptr [[buffer(14)]],
    device const float *wd_ptr [[buffer(15)]],
    device atomic_int *invalid [[buffer(16)]],
    constant OptStepParams &p [[buffer(17)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float a1 = a1_ptr[0], a2 = a2_ptr[0], b1 = b1_ptr[0], b2 = b2_ptr[0];
    float inv_c1 = 1.0f / c1_ptr[0], inv_c2 = 1.0f / c2_ptr[0];
    float eps = eps_ptr[0], lr = lr_ptr[0];
    bool has_wd = (p.flags & 1u) != 0u;
    float wd = has_wd ? wd_ptr[0] : 0.0f;
    bool chk_m = (p.flags & 2u) != 0u;
    bool chk_v = (p.flags & 4u) != 0u;
    bool chk_w = (p.flags & 8u) != 0u;
    bool vec_ok = (p.flags & 16u) != 0u;

    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    bool bad = false;

    if (vec_ok && q < quads) {
        float4 g = ((device const float4 *)grad)[q];
        float4 m = ((device const float4 *)m_in)[q];
        float4 v = ((device const float4 *)v_in)[q];
        float4 w = ((device const float4 *)w_in)[q];
        float mx, my, mz, mw, vx, vy, vz, vw, wx, wy, wz, ww;
        if (adam_update_elem(g.x, m.x, v.x, w.x, mx, vx, wx, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
        if (adam_update_elem(g.y, m.y, v.y, w.y, my, vy, wy, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
        if (adam_update_elem(g.z, m.z, v.z, w.z, mz, vz, wz, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
        if (adam_update_elem(g.w, m.w, v.w, w.w, mw, vw, ww, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
        ((device float4 *)m_out)[q] = float4(mx, my, mz, mw);
        ((device float4 *)v_out)[q] = float4(vx, vy, vz, vw);
        ((device float4 *)w_out)[q] = float4(wx, wy, wz, ww);
    } else {
        ulong base = q << 2;
        for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
            ulong i = base + k;
            float mn, vn, wn;
            if (adam_update_elem(grad[i], m_in[i], v_in[i], w_in[i], mn, vn, wn,
                                 a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            m_out[i] = mn; v_out[i] = vn; w_out[i] = wn;
        }
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void amsgrad_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *vmax_in [[buffer(3)]],
    device const float *w_in [[buffer(4)]],
    device float *m_out [[buffer(5)]],
    device float *v_out [[buffer(6)]],
    device float *vmax_out [[buffer(7)]],
    device float *w_out [[buffer(8)]],
    device const float *a1_ptr [[buffer(9)]],
    device const float *a2_ptr [[buffer(10)]],
    device const float *b1_ptr [[buffer(11)]],
    device const float *b2_ptr [[buffer(12)]],
    device const float *c1_ptr [[buffer(13)]],
    device const float *c2_ptr [[buffer(14)]],
    device const float *eps_ptr [[buffer(15)]],
    device const float *lr_ptr [[buffer(16)]],
    device const float *wd_ptr [[buffer(17)]],
    device atomic_int *invalid [[buffer(18)]],
    constant OptStepParams &p [[buffer(19)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float a1 = a1_ptr[0], a2 = a2_ptr[0], b1 = b1_ptr[0], b2 = b2_ptr[0];
    float inv_c1 = 1.0f / c1_ptr[0], inv_c2 = 1.0f / c2_ptr[0];
    float eps = eps_ptr[0], lr = lr_ptr[0];
    bool has_wd = (p.flags & 1u) != 0u;
    float wd = has_wd ? wd_ptr[0] : 0.0f;
    ulong base = ulong(gid) << 2;
    bool bad = false;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        ulong i = base + k;
        float g = grad[i];
        float mn = m_in[i] * b1 + g * a1;
        float vn = v_in[i] * b2 + (g * g) * a2;
        float vmn = heme_max_nan(vmax_in[i], vn);
        float dir = (mn * inv_c1) / (sqrt(vmn * inv_c2) + eps);
        float w = w_in[i];
        float delta = has_wd ? (dir + w * wd) : dir;
        float wn = w - delta * lr;
        m_out[i] = mn; v_out[i] = vn; vmax_out[i] = vmn; w_out[i] = wn;
        if ((((p.flags & 2u) != 0u) && !isfinite(mn)) ||
            (((p.flags & 4u) != 0u) && !isfinite(vn)) ||
            (((p.flags & 8u) != 0u) && !isfinite(vmn)) ||
            (((p.flags & 16u) != 0u) && !isfinite(wn))) bad = true;
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void lion_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *w_in [[buffer(2)]],
    device float *m_out [[buffer(3)]],
    device float *w_out [[buffer(4)]],
    device const float *b1_ptr [[buffer(5)]],
    device const float *a1_ptr [[buffer(6)]],
    device const float *b2_ptr [[buffer(7)]],
    device const float *a2_ptr [[buffer(8)]],
    device const float *lr_ptr [[buffer(9)]],
    device const float *wd_ptr [[buffer(10)]],
    device atomic_int *invalid [[buffer(11)]],
    constant OptStepParams &p [[buffer(12)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float b1 = b1_ptr[0], a1 = a1_ptr[0], b2 = b2_ptr[0], a2 = a2_ptr[0];
    float lr = lr_ptr[0];
    bool has_wd = (p.flags & 1u) != 0u;
    float wd = has_wd ? wd_ptr[0] : 0.0f;
    ulong base = ulong(gid) << 2;
    bool bad = false;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        ulong i = base + k;
        float g = grad[i], m = m_in[i], w = w_in[i];
        float interp = m * b1 + g * a1;
        float dir = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : (interp == 0.0f ? 0.0f : interp));
        float mn = m * b2 + g * a2;
        float delta = has_wd ? (dir + w * wd) : dir;
        float wn = w - delta * lr;
        m_out[i] = mn; w_out[i] = wn;
        if ((((p.flags & 2u) != 0u) && !isfinite(mn)) ||
            (((p.flags & 4u) != 0u) && !isfinite(wn))) bad = true;
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void adagrad_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *acc_in [[buffer(1)]],
    device const float *w_in [[buffer(2)]],
    device float *acc_out [[buffer(3)]],
    device float *w_out [[buffer(4)]],
    device const float *eps_ptr [[buffer(5)]],
    device const float *lr_ptr [[buffer(6)]],
    device const float *wd_ptr [[buffer(7)]],
    device atomic_int *invalid [[buffer(8)]],
    constant OptStepParams &p [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float eps = eps_ptr[0], lr = lr_ptr[0];
    bool has_wd = (p.flags & 1u) != 0u;
    float wd = has_wd ? wd_ptr[0] : 0.0f;
    ulong base = ulong(gid) << 2;
    bool bad = false;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        ulong i = base + k;
        float g = grad[i], w = w_in[i];
        float an = acc_in[i] + g * g;
        float dir = g / (sqrt(an) + eps);
        float delta = has_wd ? (dir + w * wd) : dir;
        float wn = w - delta * lr;
        acc_out[i] = an; w_out[i] = wn;
        if ((((p.flags & 2u) != 0u) && !isfinite(an)) ||
            (((p.flags & 4u) != 0u) && !isfinite(wn))) bad = true;
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void rmsprop_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *sq_in [[buffer(1)]],
    device const float *gavg_in [[buffer(2)]],
    device const float *mom_in [[buffer(3)]],
    device const float *w_in [[buffer(4)]],
    device float *sq_out [[buffer(5)]],
    device float *gavg_out [[buffer(6)]],
    device float *mom_out [[buffer(7)]],
    device float *w_out [[buffer(8)]],
    device const float *alpha_ptr [[buffer(9)]],
    device const float *oma_ptr [[buffer(10)]],
    device const float *floor_ptr [[buffer(11)]],
    device const float *eps_ptr [[buffer(12)]],
    device const float *mom_ptr [[buffer(13)]],
    device const float *lr_ptr [[buffer(14)]],
    device const float *wd_ptr [[buffer(15)]],
    device atomic_int *invalid [[buffer(16)]],
    constant OptStepParams &p [[buffer(17)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    bool centered = (p.flags & 1u) != 0u;
    bool has_mom = (p.flags & 2u) != 0u;
    bool has_wd = (p.flags & 4u) != 0u;
    float alpha = alpha_ptr[0], oma = oma_ptr[0], eps = eps_ptr[0], lr = lr_ptr[0];
    float vfloor = centered ? floor_ptr[0] : 0.0f;
    float mom_c = has_mom ? mom_ptr[0] : 0.0f;
    float wd = has_wd ? wd_ptr[0] : 0.0f;
    ulong base = ulong(gid) << 2;
    bool bad = false;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        ulong i = base + k;
        float g = grad[i], w = w_in[i];
        float sqn = sq_in[i] * alpha + (g * g) * oma;
        sq_out[i] = sqn;
        float var = sqn;
        if (centered) {
            float gan = gavg_in[i] * alpha + g * oma;
            gavg_out[i] = gan;
            if (((p.flags & 16u) != 0u) && !isfinite(gan)) bad = true;
            var = heme_max_nan(sqn - gan * gan, vfloor);
        }
        float step_dir = g / (sqrt(var) + eps);
        float dir = step_dir;
        if (has_mom) {
            dir = mom_in[i] * mom_c + step_dir;
            mom_out[i] = dir;
            if (((p.flags & 32u) != 0u) && !isfinite(dir)) bad = true;
        }
        float delta = has_wd ? (dir + w * wd) : dir;
        float wn = w - delta * lr;
        w_out[i] = wn;
        if ((((p.flags & 8u) != 0u) && !isfinite(sqn)) ||
            (((p.flags & 64u) != 0u) && !isfinite(wn))) bad = true;
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void sgd_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *w_in [[buffer(2)]],
    device float *m_out [[buffer(3)]],
    device float *w_out [[buffer(4)]],
    device const float *beta_ptr [[buffer(5)]],
    device const float *lr_ptr [[buffer(6)]],
    device const float *wd_ptr [[buffer(7)]],
    device atomic_int *invalid [[buffer(8)]],
    constant OptStepParams &p [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    bool has_mom = (p.flags & 1u) != 0u;
    bool chk_m = (p.flags & 2u) != 0u;
    bool chk_w = (p.flags & 4u) != 0u;
    bool has_wd = (p.flags & 8u) != 0u;
    float beta = has_mom ? beta_ptr[0] : 0.0f;
    float lr = lr_ptr[0];
    float wd = has_wd ? wd_ptr[0] : 0.0f;
    ulong base = ulong(gid) << 2;
    bool bad = false;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        ulong i = base + k;
        float g = grad[i], w = w_in[i];
        float dir = g;
        if (has_mom) {
            dir = m_in[i] * beta + g;
            m_out[i] = dir;
            if (chk_m && !isfinite(dir)) bad = true;
        }
        float delta = has_wd ? (dir + w * wd) : dir;
        float wn = w - delta * lr;
        w_out[i] = wn;
        if (chk_w && !isfinite(wn)) bad = true;
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

#if HEME_HAS_GPU_ADDR

// Metal 3 Tier-2 Multi-Tensor Adam / AdamW (fuses powers + up to 16 tensors into ONE launch!).
kernel void adam_multi_step_kernel(
    device atomic_int *invalid [[buffer(0)]],
    constant AdamMultiParamsMetal &batch [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float b1 = batch.b1[0], b2 = batch.b2[0];
    float c1, c2;
    if (batch.has_powers != 0u) {
        float o = batch.one[0];
        float n1 = batch.p1[0] * b1;
        c1 = o - n1;
        float n2 = batch.p2[0] * b2;
        c2 = o - n2;
        if (tgid == 0u && tid == 0u) {
            batch.p1_out[0] = n1;
            batch.c1_out[0] = c1;
            batch.p2_out[0] = n2;
            batch.c2_out[0] = c2;
            if ((((batch.pow_flags & 1u) != 0u) && !isfinite(n1)) ||
                (((batch.pow_flags & 2u) != 0u) && !isfinite(n2))) {
                atomic_store_explicit(invalid, 1, memory_order_relaxed);
            }
        }
        if (batch.count == 0u) return;
    } else {
        c1 = batch.c1_in[0];
        c2 = batch.c2_in[0];
    }

    uint sel = 0u;
    for (uint k = 1u; k < MAX_MULTI_OPT_BATCH; ++k) {
        if (k < batch.count && tgid >= batch.t[k].tg_start) sel = k;
    }
    AdamTensorDescMetal d = batch.t[sel];
    uint local_tg = tgid - d.tg_start;
    ulong stride = ulong(d.num_tgs) * ulong(TG_SIZE);
    ulong n = d.n;
    float a1 = batch.a1[0], a2 = batch.a2[0];
    float eps = batch.eps[0], lr = batch.lr[0];
    bool has_wd = (batch.has_wd != 0u);
    float wd = has_wd ? batch.wd[0] : 0.0f;
    float inv_c1 = 1.0f / c1, inv_c2 = 1.0f / c2;
    bool chk_m = (d.flags & 1u) != 0u;
    bool chk_v = (d.flags & 2u) != 0u;
    bool chk_w = (d.flags & 4u) != 0u;
    bool vec4 = (d.flags & 8u) != 0u;
    ulong idx0 = ulong(local_tg) * ulong(TG_SIZE) + ulong(tid);
    bool bad = false;

    if (vec4) {
        ulong quads = n >> 2;
        device const float4 *pg = (device const float4 *)d.grad;
        device const float4 *pm = (device const float4 *)d.m_in;
        device const float4 *pv = (device const float4 *)d.v_in;
        device const float4 *pw = (device const float4 *)d.w_in;
        device float4 *om = (device float4 *)d.m_out;
        device float4 *ov = (device float4 *)d.v_out;
        device float4 *ow = (device float4 *)d.w_out;
        for (ulong i = idx0; i < quads; i += stride) {
            float4 g4 = pg[i], m4 = pm[i], v4 = pv[i], w4 = pw[i];
            float mx, my, mz, mw, vx, vy, vz, vw, wx, wy, wz, ww;
            if (adam_update_elem(g4.x, m4.x, v4.x, w4.x, mx, vx, wx, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            if (adam_update_elem(g4.y, m4.y, v4.y, w4.y, my, vy, wy, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            if (adam_update_elem(g4.z, m4.z, v4.z, w4.z, mz, vz, wz, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            if (adam_update_elem(g4.w, m4.w, v4.w, w4.w, mw, vw, ww, a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            om[i] = float4(mx, my, mz, mw);
            ov[i] = float4(vx, vy, vz, vw);
            ow[i] = float4(wx, wy, wz, ww);
        }
        for (ulong i = (quads << 2) + idx0; i < n; i += stride) {
            float mn, vn, wn;
            if (adam_update_elem(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn,
                                 a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            d.m_out[i] = mn; d.v_out[i] = vn; d.w_out[i] = wn;
        }
    } else {
        for (ulong i = idx0; i < n; i += stride) {
            float mn, vn, wn;
            if (adam_update_elem(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn,
                                 a1, a2, b1, b2, inv_c1, inv_c2, eps, lr, wd, has_wd, chk_m, chk_v, chk_w)) bad = true;
            d.m_out[i] = mn; d.v_out[i] = vn; d.w_out[i] = wn;
        }
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Metal 3 Tier-2 Multi-Tensor SGD / SGD+momentum+WD (up to 16 tensors in ONE launch!).
kernel void sgd_multi_step_kernel(
    device atomic_int *invalid [[buffer(0)]],
    constant SgdMultiParamsMetal &batch [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    uint sel = 0u;
    for (uint k = 1u; k < MAX_MULTI_OPT_BATCH; ++k) {
        if (k < batch.count && tgid >= batch.t[k].tg_start) sel = k;
    }
    SgdTensorDescMetal d = batch.t[sel];
    uint local_tg = tgid - d.tg_start;
    ulong stride = ulong(d.num_tgs) * ulong(TG_SIZE);
    ulong n = d.n;
    bool has_mom = (d.flags & 1u) != 0u;
    bool chk_m = (d.flags & 2u) != 0u;
    bool chk_w = (d.flags & 4u) != 0u;
    bool has_wd = (d.flags & 8u) != 0u;
    bool vec4 = (d.flags & 16u) != 0u;
    float beta = has_mom ? batch.beta[0] : 0.0f;
    float lr = batch.lr[0];
    float wd = has_wd ? batch.wd[0] : 0.0f;
    ulong idx0 = ulong(local_tg) * ulong(TG_SIZE) + ulong(tid);
    bool bad = false;

    if (vec4) {
        ulong quads = n >> 2;
        device const float4 *pg = (device const float4 *)d.grad;
        device const float4 *pm = (device const float4 *)d.m_in;
        device const float4 *pw = (device const float4 *)d.w_in;
        device float4 *om = (device float4 *)d.m_out;
        device float4 *ow = (device float4 *)d.w_out;
        for (ulong i = idx0; i < quads; i += stride) {
            float4 g4 = pg[i], w4 = pw[i];
            float4 dir = g4;
            if (has_mom) {
                dir = pm[i] * beta + g4;
                om[i] = dir;
                if (chk_m && (!isfinite(dir.x) || !isfinite(dir.y) || !isfinite(dir.z) || !isfinite(dir.w))) bad = true;
            }
            float4 delta = has_wd ? (dir + w4 * wd) : dir;
            float4 wn4 = w4 - delta * lr;
            ow[i] = wn4;
            if (chk_w && (!isfinite(wn4.x) || !isfinite(wn4.y) || !isfinite(wn4.z) || !isfinite(wn4.w))) bad = true;
        }
        for (ulong i = (quads << 2) + idx0; i < n; i += stride) {
            float g = d.grad[i], w = d.w_in[i], dir = g;
            if (has_mom) {
                dir = d.m_in[i] * beta + g;
                d.m_out[i] = dir;
                if (chk_m && !isfinite(dir)) bad = true;
            }
            float delta = has_wd ? (dir + w * wd) : dir;
            float wn = w - delta * lr;
            d.w_out[i] = wn;
            if (chk_w && !isfinite(wn)) bad = true;
        }
    } else {
        for (ulong i = idx0; i < n; i += stride) {
            float g = d.grad[i], w = d.w_in[i], dir = g;
            if (has_mom) {
                dir = d.m_in[i] * beta + g;
                d.m_out[i] = dir;
                if (chk_m && !isfinite(dir)) bad = true;
            }
            float delta = has_wd ? (dir + w * wd) : dir;
            float wn = w - delta * lr;
            d.w_out[i] = wn;
            if (chk_w && !isfinite(wn)) bad = true;
        }
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Whole-graph single-threadgroup 2-layer ReLU MLP + MSE + Adam/AdamW training kernel!
// Turns ~40 ops + 14 updates + validation into ONE single dispatch!
// Requires B*(In+1) + B*(Hid+1) + Hid*(Out+1) + B*(Out+1) <= 7168 floats (28 KB).
kernel void mlp2_train_small_kernel(
    device atomic_int *invalid [[buffer(0)]],
    device HostValidation *val_out [[buffer(1)]],
    constant Mlp2TrainParamsMetal &p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[7168];
    threadgroup DS s_ds[8];
    threadgroup uint s_bad[8];

    constexpr uint nt = TG_SIZE;
    uint B = p.B, In = p.In, Hid = p.Hid, Out = p.Out;
    uint in_s = In + 1u, hid_s = Hid + 1u, out_s = Out + 1u;
    uint ih = In * Hid, ho = Hid * Out;
    threadgroup float *sX = smem;
    threadgroup float *sH1 = sX + B * in_s;
    threadgroup float *sW2 = sH1 + B * hid_s;
    threadgroup float *sDY = sW2 + Hid * out_s;

    // 0. Load X and W2 into padded threadgroup memory.
    uint bi = B * In;
    for (uint idx = tid; idx < bi; idx += nt) {
        uint r = idx / In, k = idx - r * In;
        sX[r * in_s + k] = p.x[idx];
    }
    for (uint idx = tid; idx < ho; idx += nt) {
        uint h = idx / Out, o = idx - h * Out;
        sW2[h * out_s + o] = p.W2[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Forward Layer 1 + ReLU.
    uint bh = B * Hid;
    for (uint idx = tid; idx < bh; idx += nt) {
        uint r = idx / Hid, h = idx - r * Hid;
        float acc = p.b1[h];
        for (uint k = 0u; k < In; ++k) acc = fma(sX[r * in_s + k], p.W1[k * Hid + h], acc);
        sH1[r * hid_s + h] = acc < 0.0f ? 0.0f : acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Forward Layer 2 + MSE loss + d_y.
    uint bo = B * Out;
    float dscale = 2.0f * p.seed[0] * p.inv_n[0];
    DS loss_local = {0.0f, 0.0f};
    for (uint idx = tid; idx < bo; idx += nt) {
        uint r = idx / Out, o = idx - r * Out;
        float acc = p.b2[o];
        for (uint h = 0u; h < Hid; ++h) acc = fma(sH1[r * hid_s + h], sW2[h * out_s + o], acc);
        float res = acc - p.target[idx];
        sDY[r * out_s + o] = res * dscale;
        loss_local = ds_add_f(loss_local, res * res);
    }
    float loss_val = ds_div_ulong(tg256_sum_ds(loss_local, simd_lane, simd_id, s_ds), ulong(bo));
    if (tid == 0u) p.loss_out[0] = loss_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Adam powers + dW2 / db2 + Adam updates for Layer 2.
    float b1c = p.b1c[0], b2c = p.b2c[0];
    float a1 = p.a1[0], a2 = p.a2[0];
    float one = p.one[0];
    float n1 = p.p1[0] * b1c, c1 = one - n1;
    float n2 = p.p2[0] * b2c, c2 = one - n2;
    float inv_c1 = 1.0f / c1, inv_c2 = 1.0f / c2;
    float eps = p.eps[0], lr = p.lr[0];
    bool has_wd = (p.has_wd != 0u);
    float wd = has_wd ? p.wd[0] : 0.0f;

    bool local_bad = false;
    if (tid == 0u) {
        p.p1_out[0] = n1; p.c1_out[0] = c1;
        p.p2_out[0] = n2; p.c2_out[0] = c2;
        if ((((p.check_flags & 1u) != 0u) && !isfinite(n1)) ||
            (((p.check_flags & 2u) != 0u) && !isfinite(n2))) local_bad = true;
    }

    uint f_w2 = (p.check_flags >> 8) & 7u;
    for (uint idx = tid; idx < ho; idx += nt) {
        uint h = idx / Out, o = idx - h * Out;
        float g = 0.0f;
        for (uint r = 0u; r < B; ++r) g = fma(sH1[r * hid_s + h], sDY[r * out_s + o], g);
        float mn, vn, wn;
        if (adam_update_elem(
            g, p.mW2[idx], p.vW2[idx], sW2[h * out_s + o], mn, vn, wn,
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd,
            (f_w2 & 1u) != 0u, (f_w2 & 2u) != 0u, (f_w2 & 4u) != 0u)) local_bad = true;
        p.mW2_out[idx] = mn; p.vW2_out[idx] = vn; p.W2_out[idx] = wn;
    }
    uint f_b2 = (p.check_flags >> 11) & 7u;
    for (uint o = tid; o < Out; o += nt) {
        DS gs = {0.0f, 0.0f};
        for (uint r = 0u; r < B; ++r) gs = ds_add_f(gs, sDY[r * out_s + o]);
        float mn, vn, wn;
        if (adam_update_elem(
            ds_to_float(gs), p.mb2[o], p.vb2[o], p.b2[o], mn, vn, wn,
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd,
            (f_b2 & 1u) != 0u, (f_b2 & 2u) != 0u, (f_b2 & 4u) != 0u)) local_bad = true;
        p.mb2_out[o] = mn; p.vb2_out[o] = vn; p.b2_out[o] = wn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Backward Layer 2 + ReLU in-place into sH1.
    for (uint idx = tid; idx < bh; idx += nt) {
        uint r = idx / Hid, h = idx - r * Hid;
        if (sH1[r * hid_s + h] > 0.0f) {
            float g = 0.0f;
            for (uint o = 0u; o < Out; ++o) g = fma(sDY[r * out_s + o], sW2[h * out_s + o], g);
            sH1[r * hid_s + h] = g;
        } else {
            sH1[r * hid_s + h] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. dW1 / db1 + Adam updates for Layer 1.
    uint f_w1 = (p.check_flags >> 2) & 7u;
    for (uint idx = tid; idx < ih; idx += nt) {
        uint k = idx / Hid, h = idx - k * Hid;
        float g = 0.0f;
        for (uint r = 0u; r < B; ++r) g = fma(sX[r * in_s + k], sH1[r * hid_s + h], g);
        float mn, vn, wn;
        if (adam_update_elem(
            g, p.mW1[idx], p.vW1[idx], p.W1[idx], mn, vn, wn,
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd,
            (f_w1 & 1u) != 0u, (f_w1 & 2u) != 0u, (f_w1 & 4u) != 0u)) local_bad = true;
        p.mW1_out[idx] = mn; p.vW1_out[idx] = vn; p.W1_out[idx] = wn;
    }
    uint f_b1 = (p.check_flags >> 5) & 7u;
    for (uint h = tid; h < Hid; h += nt) {
        DS gs = {0.0f, 0.0f};
        for (uint r = 0u; r < B; ++r) gs = ds_add_f(gs, sH1[r * hid_s + h]);
        float mn, vn, wn;
        if (adam_update_elem(
            ds_to_float(gs), p.mb1[h], p.vb1[h], p.b1[h], mn, vn, wn,
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd,
            (f_b1 & 1u) != 0u, (f_b1 & 2u) != 0u, (f_b1 & 4u) != 0u)) local_bad = true;
        p.mb1_out[h] = mn; p.vb1_out[h] = vn; p.b1_out[h] = wn;
    }

    bool any_bad = tg_any_sgs(local_bad, simd_lane, simd_id, 8u, s_bad);
    if (tid == 0u) {
        int failed = (any_bad || !isfinite(loss_val)) ? 1 : 0;
        atomic_store_explicit(invalid, failed, memory_order_relaxed);
        val_out->failed = failed;
        val_out->loss = loss_val;
    }
}

#endif // HEME_HAS_GPU_ADDR

// --- Vectorized Device-Side Finiteness Validation (float4 + simd_any) ---

kernel void finite_kernel(
    device const float *x [[buffer(0)]],
    device atomic_int *invalid [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    ulong q = ulong(gid);
    ulong quads = p.count >> 2;
    bool bad = false;
    if (q < quads && ((p.pad & 1ul) != 0ul)) {
        float4 v = ((device const float4 *)x)[q];
        bad = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
    } else {
        ulong base = q << 2;
        for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
            if (!isfinite(x[base + k])) bad = true;
        }
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void finite_typed_kernel(
    device const uchar *x [[buffer(0)]],
    device atomic_int *invalid [[buffer(1)]],
    constant FiniteTypedParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    ulong i = ulong(gid);
    bool bad = false;
    if (i < p.count) {
        if (p.dtype == DTYPE_F64) {
            bad = !f64_bits_is_finite(((device const ulong *)x)[i]);
        } else {
            bad = !isfinite(load_scalar_as_f32(x, p.dtype, i));
        }
    }
    if (simd_any(bad) && simd_lane == 0u) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void pack_validation_kernel(
    device const int *invalid [[buffer(0)]],
    device const uchar *objective [[buffer(1)]],
    device HostValidation *out [[buffer(2)]],
    constant FiniteTypedParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    float loss = load_scalar_as_f32(objective, p.dtype, 0ul);
    bool obj_ok = (p.dtype == DTYPE_F64)
        ? f64_bits_is_finite(((device const ulong *)objective)[0])
        : isfinite(loss);
    int bad = (invalid[0] != 0 || !obj_ok) ? 1 : 0;
    out->failed = bad;
    out->loss = loss;
}

// --- ABI v4.1 Packed Variable-Length FlashAttention (`HE_OP_FLASH_ATTN_VARLEN`) ---

inline float metal_philox_uniform(ulong seed, ulong subseq, ulong index) {
    uint c0 = uint(index);
    uint c1 = uint(index >> 32) ^ uint(subseq);
    uint k0 = uint(seed);
    uint k1 = uint(seed >> 32) ^ uint(subseq >> 32);
    for (int round = 0; round < 10; ++round) {
        ulong prod = ulong(0xD256D193u) * ulong(c0);
        uint hi = uint(prod >> 32);
        uint lo = uint(prod);
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += 0x9E3779B9u;
    }
    return float((c0 ^ k1) >> 8) * 5.9604644775390625e-8f;
}

kernel void flash_attn_varlen_kernel(
    device const uchar *Q [[buffer(0)]],
    device const uchar *KV [[buffer(1)]],
    device const uchar *cu_seqlens [[buffer(2)]],
    device uchar *O [[buffer(3)]],
    constant FlashVarlenParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong row = ulong(gid);
    if (row >= ulong(p.total_q) * ulong(p.Hq)) return;
    uint tq_g = uint(row / ulong(p.Hq));
    uint h = uint(row % ulong(p.Hq));
    uint h_kv = h / (p.Hq / p.Hkv);

    uint q_lo = 0u, q_hi = 0u, k_lo = 0u, k_hi = 0u, seq_id = 0u;
    bool found = false;
    for (uint s = 0u; s < p.num_seqs; ++s) {
        long ql = load_scalar_as_i64(cu_seqlens, p.cu_dtype, ulong(s));
        long qh = load_scalar_as_i64(cu_seqlens, p.cu_dtype, ulong(s + 1u));
        if (long(tq_g) >= ql && long(tq_g) < qh) {
            seq_id = s;
            q_lo = uint(ql);
            q_hi = uint(qh);
            k_lo = uint(load_scalar_as_i64(cu_seqlens, p.cu_dtype, ulong(p.num_seqs + 1u + s)));
            k_hi = uint(load_scalar_as_i64(cu_seqlens, p.cu_dtype, ulong(p.num_seqs + 1u + s + 1u)));
            found = true;
            break;
        }
    }
    ulong q_off = row * ulong(p.Dh);
    if (!found || k_hi <= k_lo) {
        for (uint d = 0u; d < p.Dh; ++d) store_f32_as_scalar(O, p.out_dtype, q_off + ulong(d), 0.0f);
        return;
    }
    uint seq_q = q_hi - q_lo;
    uint seq_k = k_hi - k_lo;
    uint local_q = tq_g - q_lo;
    uint q_pos = local_q + (seq_k >= seq_q ? (seq_k - seq_q) : 0u);
    ulong kv_plane = ulong(p.total_k) * ulong(p.Hkv) * ulong(p.Dh);
    float drop_scale = (p.dropout_p > 0.0f && p.dropout_p < 1.0f) ? (1.0f / (1.0f - p.dropout_p)) : 1.0f;
    ulong subseq = ulong(seq_id) * ulong(p.Hq) + ulong(h);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[256];
    for (uint d = 0u; d < p.Dh; ++d) acc[d] = 0.0f;

    for (uint lk = 0u; lk < seq_k; ++lk) {
        if (p.causal != 0u && lk > q_pos) break;
        if (p.window_size > 0u) {
            if (lk + p.window_size <= q_pos) continue;
            if (p.causal == 0u && q_pos + p.window_size <= lk) continue;
        }
        ulong tk_g = ulong(k_lo + lk);
        ulong k_off = (tk_g * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Dh);
        ulong v_off = kv_plane + k_off;
        float dot = 0.0f;
        for (uint d = 0u; d < p.Dh; ++d) {
            dot = fma(load_scalar_as_f32(Q, p.q_dtype, q_off + ulong(d)),
                      load_scalar_as_f32(KV, p.kv_dtype, k_off + ulong(d)), dot);
        }
        float sc = dot * p.scale;
        float m_new = (m_i > sc) ? m_i : sc;
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float pr = exp(sc - m_new);
        l_i = l_i * alpha + pr;
        float w = pr;
        if (p.dropout_p > 0.0f) {
            float u = metal_philox_uniform(p.dropout_seed, subseq, ulong(local_q) * ulong(seq_k) + ulong(lk));
            w = (u < p.dropout_p) ? 0.0f : (pr * drop_scale);
        }
        for (uint d = 0u; d < p.Dh; ++d) {
            acc[d] = fma(w, load_scalar_as_f32(KV, p.kv_dtype, v_off + ulong(d)), acc[d] * alpha);
        }
        m_i = m_new;
    }
    float inv_l = (l_i == 0.0f) ? 0.0f : (1.0f / l_i);
    for (uint d = 0u; d < p.Dh; ++d) {
        store_f32_as_scalar(O, p.out_dtype, q_off + ulong(d), acc[d] * inv_l);
    }
}

// --- Fused Row-Wise Cross-Entropy (`-sum(log_softmax(logits) * targets, axis=-1)`) ---

kernel void cross_entropy_rows_kernel(
    device const float *logits [[buffer(0)]],
    device const float *targets [[buffer(1)]],
    device float *log_probs_out [[buffer(2)]],
    device float *row_loss_out [[buffer(3)]],
    constant CrossEntropyRowsParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    ulong r = ulong(tgid);
    if (r >= p.rows) return;
    device const float *lr = logits + r * p.cols;
    device const float *tr = targets + r * p.cols;
    threadgroup float sdata[TG_SIZE];

    float mx = -INFINITY;
    for (ulong c = ulong(tid); c < p.cols; c += ulong(TG_SIZE)) {
        float v = lr[c];
        if (isnan(v) || isnan(mx)) mx = NAN;
        else if (v > mx) mx = v;
    }
    sdata[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float o = sdata[tid + s];
            if (isnan(o) || isnan(sdata[tid])) sdata[tid] = NAN;
            else if (o > sdata[tid]) sdata[tid] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = sdata[0];

    float se = 0.0f;
    for (ulong c = ulong(tid); c < p.cols; c += ulong(TG_SIZE)) se += exp(lr[c] - mx);
    sdata[tid] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float lse = mx + log(sdata[0]);

    float loss = 0.0f;
    for (ulong c = ulong(tid); c < p.cols; c += ulong(TG_SIZE)) {
        float lp = lr[c] - lse;
        if (p.write_log_probs != 0u) log_probs_out[r * p.cols + c] = lp;
        loss -= lp * tr[c];
    }
    sdata[tid] = loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) row_loss_out[r] = sdata[0];
}

// --- Native Exact Integer Kernels (zero f32_tmp truncation for I64/U64/I32/U32/I16/U16/I8/U8/BOOL) ---

inline ulong int_pow(ulong base, ulong exp) {
    ulong acc = 1ul;
    for (; exp != 0ul; exp >>= 1, base *= base) if ((exp & 1ul) != 0ul) acc *= base;
    return acc;
}

kernel void typed_int_unary_kernel(
    device const uchar *a [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant TypedIntParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.spec.count) return;
    if (p.flags != 0u) {
        ulong x = load_scalar_as_u64(a, p.a_dtype, i);
        ulong y = x;
        if (p.spec.op == OP_NEG) y = ulong(-long(x));
        else if (p.spec.op == OP_SQUARE) y = x * x;
        else if (p.spec.op == OP_SIGN || p.spec.op == OP_POSITIVE) y = x > 0ul ? 1ul : 0ul;
        store_i64_as_scalar(out, p.out_dtype, i, long(y));
    } else {
        long x = load_scalar_as_i64(a, p.a_dtype, i);
        long y = x;
        if (p.spec.op == OP_NEG) y = -x;
        else if (p.spec.op == OP_ABS) y = x < 0l ? -x : x;
        else if (p.spec.op == OP_RELU) y = x > 0l ? x : 0l;
        else if (p.spec.op == OP_POSITIVE) y = x > 0l ? 1l : 0l;
        else if (p.spec.op == OP_SQUARE) y = x * x;
        else if (p.spec.op == OP_SIGN) y = (x > 0l) ? 1l : ((x < 0l) ? -1l : 0l);
        store_i64_as_scalar(out, p.out_dtype, i, y);
    }
}

kernel void typed_int_binary_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant TypedIntParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.spec.count) return;
    ulong ia = 0ul, ib = 0ul;
    strided_offsets(p.spec, i, ia, ib);
    if (p.flags != 0u) {
        ulong va = load_scalar_as_u64(a, p.a_dtype, ia);
        ulong vb = load_scalar_as_u64(b, p.b_dtype, ib);
        ulong y = 0ul;
        switch (p.spec.op) {
            case OP_ADD: y = va + vb; break;
            case OP_SUB: y = va - vb; break;
            case OP_MUL: y = va * vb; break;
            case OP_DIV: y = vb != 0ul ? (va / vb) : 0ul; break;
            case OP_POW: y = int_pow(va, vb); break;
            case OP_MAX: y = va > vb ? va : vb; break;
            case OP_MIN: y = va < vb ? va : vb; break;
            case OP_EQ:  y = va == vb ? 1ul : 0ul; break;
            case OP_NE:  y = va != vb ? 1ul : 0ul; break;
            case OP_LT:  y = va < vb ? 1ul : 0ul; break;
            case OP_LE:  y = va <= vb ? 1ul : 0ul; break;
            case OP_GT:  y = va > vb ? 1ul : 0ul; break;
            case OP_GE:  y = va >= vb ? 1ul : 0ul; break;
            default: break;
        }
        store_i64_as_scalar(out, p.out_dtype, i, long(y));
    } else {
        long va = load_scalar_as_i64(a, p.a_dtype, ia);
        long vb = load_scalar_as_i64(b, p.b_dtype, ib);
        long y = 0l;
        switch (p.spec.op) {
            case OP_ADD: y = va + vb; break;
            case OP_SUB: y = va - vb; break;
            case OP_MUL: y = va * vb; break;
            case OP_DIV: y = vb != 0l ? (va / vb) : 0l; break;
            case OP_POW: y = vb < 0l ? 0l : long(int_pow(ulong(va), ulong(vb))); break;
            case OP_MAX: y = va > vb ? va : vb; break;
            case OP_MIN: y = va < vb ? va : vb; break;
            case OP_EQ:  y = va == vb ? 1l : 0l; break;
            case OP_NE:  y = va != vb ? 1l : 0l; break;
            case OP_LT:  y = va < vb ? 1l : 0l; break;
            case OP_LE:  y = va <= vb ? 1l : 0l; break;
            case OP_GT:  y = va > vb ? 1l : 0l; break;
            case OP_GE:  y = va >= vb ? 1l : 0l; break;
            default: break;
        }
        store_i64_as_scalar(out, p.out_dtype, i, y);
    }
}

inline bool int_better(constant TypedIntParams &p, ulong v, ulong best) {
    ulong sign = p.flags != 0u ? 0ul : 1ul << 63; // flipping the sign bit orders signed values as unsigned ones
    bool is_max = p.spec.op == OP_REDUCE_MAX || p.spec.op == OP_ARGMAX;
    return is_max ? (v ^ sign) > (best ^ sign) : (v ^ sign) < (best ^ sign);
}

// Reduces the columns first, first + step, ... of the row at `start`; `pos` is the first column with the best value.
inline void int_reduce(device const uchar *a, constant TypedIntParams &p, ulong start, ulong first, ulong step,
                       thread ulong &acc, thread ulong &pos) {
    ulong cols = p.spec.cols, inner = p.spec.inner;
    acc = load_scalar_as_u64(a, p.a_dtype, start + first * inner);
    pos = first;
    if (p.spec.op == OP_SUM || p.spec.op == OP_MEAN) {
        for (ulong j = first + step; j < cols; j += step) acc += load_scalar_as_u64(a, p.a_dtype, start + j * inner);
    } else if (p.spec.op == OP_REDUCE_PROD) {
        for (ulong j = first + step; j < cols; j += step) acc *= load_scalar_as_u64(a, p.a_dtype, start + j * inner);
    } else {
        for (ulong j = first + step; j < cols; j += step) {
            ulong v = load_scalar_as_u64(a, p.a_dtype, start + j * inner);
            if (int_better(p, v, acc)) { acc = v; pos = j; }
        }
    }
}

// Not inlined: the compiler would do this slow 64-bit division ahead of the test for MEAN, so for every op.
__attribute__((noinline)) ulong int_mean(ulong sum, ulong cols, bool is_unsigned) {
    bool negative = !is_unsigned && long(sum) < 0l;
    ulong mean = (negative ? 0ul - sum : sum) / cols;
    return negative ? 0ul - mean : mean;
}

inline void store_int_reduce(device uchar *out, constant TypedIntParams &p, ulong row, ulong acc, ulong pos) {
    if (p.spec.op == OP_MEAN) acc = int_mean(acc, p.spec.cols, p.flags != 0u);
    if (p.spec.op == OP_ARGMAX || p.spec.op == OP_ARGMIN) acc = pos;
    store_i64_as_scalar(out, p.out_dtype, row, long(acc));
}

kernel void typed_int_reduce_kernel(
    device const uchar *a [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant TypedIntParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong row = ulong(gid);
    if (row >= p.spec.count) return;
    ulong acc, pos;
    int_reduce(a, p, row_start(row, p.spec.cols, p.spec.inner), 0ul, 1ul, acc, pos);
    store_int_reduce(out, p, row, acc, pos);
}

// The same with one threadgroup per row, for a few rows of at least TG_SIZE columns.
kernel void typed_int_reduce_long_kernel(
    device const uchar *a [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant TypedIntParams &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup ulong part_acc[TG_SIZE];
    threadgroup ulong part_pos[TG_SIZE];
    ulong row = ulong(tgid);
    if (row >= p.spec.count) return;
    ulong acc, pos;
    int_reduce(a, p, row_start(row, p.spec.cols, p.spec.inner), ulong(tid), ulong(TG_SIZE), acc, pos);
    part_acc[tid] = acc;
    part_pos[tid] = pos;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    for (uint w = 1u; w < TG_SIZE; ++w) {
        ulong v = part_acc[w], i = part_pos[w];
        if (p.spec.op == OP_SUM || p.spec.op == OP_MEAN) acc += v;
        else if (p.spec.op == OP_REDUCE_PROD) acc *= v;
        else if (int_better(p, v, acc) || (v == acc && i < pos)) { acc = v; pos = i; }
    }
    store_int_reduce(out, p, row, acc, pos);
}

// Every op that only moves values. The backend passes a float dtype as the unsigned integer of the same size, which
// keeps all bits, and the value for elements without a source in `spec.flags`.
kernel void typed_move_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device const uchar *c [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant TypedIntParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    constant MetalSpec &s = p.spec;
    if (ulong(gid) >= s.count) return;
    device const uchar *src = a;
    uint dtype = p.a_dtype;
    ulong pos = ulong(gid);
    bool found = true;
    if (s.op == OP_GATHER) {
        pos = strided_offset(s, pos, s.left);
    } else if (s.op == OP_SELECT) {
        bool cond = is_int_dtype_m(p.a_dtype) ? load_scalar_as_u64(a, p.a_dtype, pos) != 0ul
                                              : (load_scalar_as_f64_bits(a, p.a_dtype, pos) << 1) != 0ul;
        src = cond ? b : c;
        dtype = cond ? p.b_dtype : p.c_dtype;
    } else {
        // Row `o`, position `j` on the axis, position `k` inside it; `src_axis` is the length of the source's axis.
        uint inner = uint(s.inner);
        uint axis = uint(s.op == OP_PAD ? s.cols + s.left[0] + s.left[1] : s.cols);
        uint t = gid / inner;
        ulong k = ulong(gid - t * inner);
        ulong o = ulong(t / axis);
        ulong j = ulong(t % axis);
        ulong src_axis = s.left[0];
        if (s.op == OP_SLICE) {
            j = s.left[1] + j * s.left[2];
        } else if (s.op == OP_CONCAT) {
            if (j >= src_axis) {
                j -= src_axis;
                src_axis = s.left[1];
                src = b;
                dtype = p.b_dtype;
            }
        } else if (s.op == OP_PAD) {
            ulong before = s.left[0];
            src_axis = s.cols;
            if (j >= before && j < before + src_axis) j -= before;
            else if (s.left[2] == PAD_CONSTANT) found = false;
            else if (s.left[2] == PAD_REFLECT) j = j < before ? before - j : src_axis - 2ul - (j - before - src_axis);
            else j = j < before ? 0ul : src_axis - 1ul;
        } else {
            found = load_index(b, p.b_dtype, s.op == OP_GATHER_AXIS ? pos : j, src_axis, j);
        }
        pos = (o * src_axis + j) * ulong(inner) + k;
    }
    store_i64_as_scalar(out, p.out_dtype, gid, long(found ? load_scalar_as_u64(src, dtype, pos) : s.flags));
}

// SCATTER_ADD and INDEX_ADD into a 32-bit or 64-bit integer buffer, or into F32.
kernel void typed_add_kernel(
    device const uchar *index [[buffer(0)]],
    device const uchar *src [[buffer(1)]],
    device atomic_uint *out [[buffer(2)]],
    constant TypedIntParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    constant MetalSpec &s = p.spec;
    ulong i = ulong(gid);
    if (i >= s.rows * s.cols * s.inner) return;
    uint inner = uint(s.inner);
    uint axis = uint(s.cols);
    uint t = gid / inner;
    ulong idx = 0ul;
    if (!load_index(index, p.b_dtype, s.op == OP_SCATTER_ADD ? i : ulong(t % axis), s.left[0], idx)) return;
    ulong pos = (ulong(t / axis) * s.left[0] + idx) * s.inner + ulong(gid - t * inner);
    if (p.out_dtype == DTYPE_F32) {
        atomic_add_f32(&out[pos], load_scalar_as_f32(src, p.c_dtype, i));
        return;
    }
    uint2 v = as_type<uint2>(load_scalar_as_u64(src, p.c_dtype, i));
    if (p.out_dtype == DTYPE_I32 || p.out_dtype == DTYPE_U32) {
        atomic_fetch_add_explicit(&out[pos], v.x, memory_order_relaxed);
        return;
    }
    // No 64-bit atomics: add the low half, then the high half plus the carry. The order does not matter.
    uint low = atomic_fetch_add_explicit(&out[2ul * pos], v.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&out[2ul * pos + 1ul], v.y + (low + v.x < low ? 1u : 0u), memory_order_relaxed);
}

// Last step of a SCATTER_ADD or INDEX_ADD that adds in F32: an element the sum did not change keeps its exact value.
kernel void merge_f32_sum_kernel(
    device const uchar *a [[buffer(0)]],
    device const float *sum [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant CastParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    bool changed = as_type<uint>(sum[i]) != as_type<uint>(load_scalar_as_f32(a, p.src_dtype, i));
    store_f64_bits_as_scalar(out, p.dst_dtype, i,
                             changed ? f32_to_f64_bits(sum[i]) : load_scalar_as_f64_bits(a, p.src_dtype, i));
}

kernel void typed_int_matmul_kernel(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant TypedIntParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.spec.count) return;
    ulong M = p.spec.rows, N = p.spec.cols, K = p.spec.inner;
    ulong dst_elems = M * N;
    ulong batch = i / dst_elems;
    ulong rem = i % dst_elems;
    ulong r = rem / N, c = rem % N;
    ulong ab = 0ul, bb = 0ul;
    strided_offsets(p.spec, batch, ab, bb);
    ulong a_base = ab * M * K;
    ulong b_base = bb * K * N;
    bool trans_a = (p.flags & 1u) != 0u;
    bool trans_b = (p.flags & 2u) != 0u;
    if (is_unsigned_dtype_m(p.a_dtype) && is_unsigned_dtype_m(p.b_dtype)) {
        ulong acc = 0ul;
        for (ulong k = 0ul; k < K; ++k) {
            ulong ai = trans_a ? (a_base + k * M + r) : (a_base + r * K + k);
            ulong bi = trans_b ? (b_base + c * K + k) : (b_base + k * N + c);
            acc += load_scalar_as_u64(a, p.a_dtype, ai) * load_scalar_as_u64(b, p.b_dtype, bi);
        }
        store_i64_as_scalar(out, p.out_dtype, i, long(acc));
    } else {
        long acc = 0l;
        for (ulong k = 0ul; k < K; ++k) {
            ulong ai = trans_a ? (a_base + k * M + r) : (a_base + r * K + k);
            ulong bi = trans_b ? (b_base + c * K + k) : (b_base + k * N + c);
            acc += load_scalar_as_i64(a, p.a_dtype, ai) * load_scalar_as_i64(b, p.b_dtype, bi);
        }
        store_i64_as_scalar(out, p.out_dtype, i, acc);
    }
}
