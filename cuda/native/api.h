#ifndef HEME_API_H
#define HEME_API_H

#include <stddef.h>
#include <stdint.h>

// Versioned boundary between Blood's small C loader and the CUDA runtime.
// Dimensions, strides and counts are in elements, never bytes.
enum { HEME_ABI = 1, HEME_RANK = 16 };
enum HemeStatus {
    HE_OK = 0, HE_LOAD = -1, HE_ABI = -2, HE_DEVICE = -3, HE_ALLOC = -4,
    HE_INVALID = -5, HE_NONFINITE = -6, HE_BLAS = -7
};
enum HemeOp {
    HE_LEAF = 0, HE_COPY, HE_GATHER, HE_UNFOLD, HE_FOLD,
    HE_NEG = 10, HE_SQUARE, HE_SQRT, HE_EXP, HE_LOG, HE_TANH, HE_SIGMOID,
    HE_SOFTPLUS, HE_RELU, HE_POSITIVE,
    HE_ADD = 20, HE_SUB, HE_MUL, HE_DIV,
    HE_SUM = 30, HE_MEAN, HE_LOG_SOFTMAX, HE_MATMUL
};

typedef struct {
    uint64_t op, a, b, count;
    uint64_t rows, cols, inner, rank;
    uint64_t dims[HEME_RANK], left[HEME_RANK], right[HEME_RANK];
} HemeSpec;

typedef struct {
    uint32_t abi;
    uint32_t spec_size;
    int (*open)(int32_t device, size_t capacity, void **out);
    void (*close)(void *context);
    int (*append)(void *, const HemeSpec *, const float *, size_t);
    int (*update)(void *, uint64_t target, uint64_t source);
    int (*forward)(void *, uint64_t count);
    int (*train)(void *, uint64_t objective, float *loss);
    int (*write)(void *, uint64_t slot, const float *, size_t);
    int (*read)(void *, uint64_t slot, float *, size_t);
} HemeApi;

typedef const HemeApi *(*HemeEntry)(void);
#endif
