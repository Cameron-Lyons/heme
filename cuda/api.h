// Versioned C ABI boundary between `cuda/bridge.c` and the native backend library.
#ifndef HEME_API_H
#define HEME_API_H

#include <stddef.h>
#include <stdint.h>

// Versioned boundary between Blood's small C loader and the native runtime.
// Dimensions, strides and counts are in elements, never bytes.
enum {
    HEME_ABI = 3,
    HEME_RANK = 16,
    HEME_DEVICE_NAME_LEN = 128
};

enum HemeStatus {
    HE_OK = 0,
    HE_LOAD = -1,
    HE_ABI = -2,
    HE_DEVICE = -3,
    HE_ALLOC = -4,
    HE_INVALID = -5,
    HE_NONFINITE = -6,
    HE_BLAS = -7,
    HE_UNSUPPORTED = -8
};

enum HemeMathMode {
    HE_MATH_PEDANTIC_F32 = 0,
    HE_MATH_TF32 = 1,
    HE_MATH_FP16 = 2,
    HE_MATH_BF16 = 3
};

enum HemeDeviceKind {
    HE_KIND_CUDA = 1,
    HE_KIND_ROCM = 2,
    HE_KIND_METAL = 3,
    HE_KIND_VULKAN = 4,
    HE_KIND_REFERENCE = 5
};

enum HemePadMode {
    HE_PAD_CONSTANT = 0,
    HE_PAD_REFLECT = 1,
    HE_PAD_REPLICATE = 2
};

enum HemeOp {
    // Structural, spatial and control operations
    HE_LEAF = 0,
    HE_COPY = 1,
    HE_GATHER = 2,
    HE_UNFOLD = 3,
    HE_FOLD = 4,
    HE_SLICE = 5,
    HE_CONCAT = 6,
    HE_PAD = 7,
    HE_SELECT = 8,
    HE_RAND_UNIFORM = 9,

    // Unary elementwise operations
    HE_NEG = 10,
    HE_SQUARE = 11,
    HE_SQRT = 12,
    HE_EXP = 13,
    HE_LOG = 14,
    HE_TANH = 15,
    HE_SIGMOID = 16,
    HE_SOFTPLUS = 17,
    HE_RELU = 18,
    HE_POSITIVE = 19,

    // Binary elementwise operations
    HE_ADD = 20,
    HE_SUB = 21,
    HE_MUL = 22,
    HE_DIV = 23,

    // Reductions, normalization and matrix products
    HE_SUM = 30,
    HE_MEAN = 31,
    HE_LOG_SOFTMAX = 32,
    HE_MATMUL = 33,

    // Extended unary elementwise operations
    HE_ABS = 40,
    HE_SIGN = 41,
    HE_SIN = 42,
    HE_COS = 43,
    HE_ERF = 44,
    HE_RSQRT = 45,
    HE_FLOOR = 46,
    HE_CEIL = 47,
    HE_ROUND = 48,
    HE_SILU = 49,
    HE_GELU = 50,

    // Extended binary elementwise operations
    HE_POW = 60,
    HE_MIN = 61,
    HE_MAX = 62,
    HE_EQ = 63,
    HE_NE = 64,
    HE_LT = 65,
    HE_LE = 66,
    HE_GT = 67,
    HE_GE = 68,

    // Extended reductions
    HE_REDUCE_MAX = 70,
    HE_REDUCE_MIN = 71,
    HE_REDUCE_PROD = 72,
    HE_ARGMAX = 73,
    HE_ARGMIN = 74,

    // Indexing and selection operations
    HE_GATHER_AXIS = 80,
    HE_SCATTER_ADD = 81,
    HE_INDEX_SELECT = 82,
    HE_INDEX_ADD = 83,
    HE_TOPK_INDICES = 84
};

typedef struct {
    uint64_t op;
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint64_t count;
    uint64_t rows;
    uint64_t cols;
    uint64_t inner;
    uint64_t rank;
    uint64_t flags;
    uint64_t dims[HEME_RANK];
    uint64_t left[HEME_RANK];
    uint64_t right[HEME_RANK];
} HemeSpec;

typedef struct {
    uint32_t math_mode;
    uint32_t enable_buffer_pool;
} HemeSessionOptions;

typedef struct {
    int32_t ordinal;
    uint32_t kind;
    uint64_t memory_bytes;
    uint32_t compute_major;
    uint32_t compute_minor;
    char name[HEME_DEVICE_NAME_LEN];
} HemeDeviceInfo;

typedef struct {
    uint64_t total_slots;
    uint64_t dedicated_bytes;
    uint64_t pooled_arena_bytes;
    uint64_t peak_bytes;
    uint64_t saved_bytes;
} HemeMemoryStats;

typedef struct {
    uint32_t abi;
    uint32_t spec_size;
    int (*open)(int32_t device, size_t capacity, void **out);
    void (*close)(void *context);
    int (*append)(void *context, const HemeSpec *spec, const float *data, size_t size);
    int (*update)(void *context, uint64_t target, uint64_t source);
    int (*forward)(void *context, uint64_t count);
    int (*train)(void *context, uint64_t objective, float *loss);
    int (*write)(void *context, uint64_t slot, const float *data, size_t size);
    int (*read)(void *context, uint64_t slot, float *data, size_t size);
    int (*set_options)(void *context, const HemeSessionOptions *options);
    int (*device_count)(int32_t *out);
    int (*device_info)(int32_t device, HemeDeviceInfo *out);
    int (*memory_stats)(void *context, HemeMemoryStats *out);
    int (*profile)(void *context, uint64_t count, uint64_t *step_ns, uint64_t *total_ns);
    int (*train_subset)(void *context, uint64_t objective,
                        const uint64_t *targets, const uint64_t *sources, size_t count,
                        float *loss);
    int (*allreduce_mean)(void *const *contexts, size_t world_size, uint64_t slot);
} HemeApi;

typedef const HemeApi *(*HemeEntry)(void);

#endif
