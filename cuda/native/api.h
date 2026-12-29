// Versioned C ABI boundary between `cuda/bridge.c` and the native backend library.
#ifndef HEME_API_H
#define HEME_API_H

#include <stddef.h>
#include <stdint.h>

// Versioned boundary between Blood's small C loader and the CUDA runtime.
// Dimensions, strides and counts are in elements, never bytes.
enum {
    HEME_ABI = 1,
    HEME_RANK = 16
};

enum HemeStatus {
    HE_OK = 0,
    HE_LOAD = -1,
    HE_ABI = -2,
    HE_DEVICE = -3,
    HE_ALLOC = -4,
    HE_INVALID = -5,
    HE_NONFINITE = -6,
    HE_BLAS = -7
};

enum HemeOp {
    // Structural and spatial operations
    HE_LEAF = 0,
    HE_COPY = 1,
    HE_GATHER = 2,
    HE_UNFOLD = 3,
    HE_FOLD = 4,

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
    HE_MATMUL = 33
};

typedef struct {
    uint64_t op;
    uint64_t a;
    uint64_t b;
    uint64_t count;
    uint64_t rows;
    uint64_t cols;
    uint64_t inner;
    uint64_t rank;
    uint64_t dims[HEME_RANK];
    uint64_t left[HEME_RANK];
    uint64_t right[HEME_RANK];
} HemeSpec;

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
} HemeApi;

typedef const HemeApi *(*HemeEntry)(void);

#endif
