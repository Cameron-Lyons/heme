// Versioned C ABI v4 boundary between `cuda/bridge.c` and the native backend library.
#ifndef HEME_API_H
#define HEME_API_H

#include <stddef.h>
#include <stdint.h>

// Shared-library symbol export annotation for `heme_backend_v1` and plugin entrypoints.
#ifndef HEME_API_EXPORT
#ifdef _WIN32
#define HEME_API_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define HEME_API_EXPORT __attribute__((visibility("default")))
#else
#define HEME_API_EXPORT
#endif
#endif

// Versioned boundary between Blood's small C loader and the native runtime.
// Dimensions, strides and counts are in elements, never bytes (except explicit `*_bytes` / `*_typed` APIs).
enum {
    HEME_ABI = 4,
    HEME_RANK = 16,
    HEME_DEVICE_NAME_LEN = 128,
    HEME_COMM_ID_MAX = 128,
    HEME_IPC_HANDLE_SIZE = 64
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

enum HemeDType {
    HE_DTYPE_F32 = 0,
    HE_DTYPE_F16 = 1,
    HE_DTYPE_BF16 = 2,
    HE_DTYPE_F8_E4M3 = 3,
    HE_DTYPE_F8_E5M2 = 4,
    HE_DTYPE_I32 = 5,
    HE_DTYPE_I64 = 6,
    HE_DTYPE_I8 = 7,
    HE_DTYPE_U8 = 8,
    HE_DTYPE_BOOL = 9,
    // Block-quantized formats (32 elements per block):
    // - Q4_NF4: 18 bytes/block = f16 absmax scale (2B LE) + 16 packed bytes (lo=2*j, hi=2*j+1 -> NF4 LUT).
    // - Q4_0:   18 bytes/block = f16 scale (2B LE) + 16 packed bytes (GGML split-half: lo=j, hi=j+16, bias +8).
    // - Q8_0:   34 bytes/block = f16 scale (2B LE) + 32 int8 weights.
    HE_DTYPE_Q4_NF4 = 10,
    HE_DTYPE_Q4_0 = 11,
    HE_DTYPE_Q8_0 = 12,
    // Extended scalar numeric dtypes (ABI v4 trailing additions):
    HE_DTYPE_F64 = 13,
    HE_DTYPE_I16 = 14,
    HE_DTYPE_U16 = 15,
    HE_DTYPE_U32 = 16,
    HE_DTYPE_U64 = 17
};

enum HemeMathMode {
    HE_MATH_PEDANTIC_F32 = 0,
    HE_MATH_TF32 = 1,
    HE_MATH_FP16 = 2,
    HE_MATH_BF16 = 3,
    HE_MATH_FP8_E4M3 = 4,
    HE_MATH_FP8_E5M2 = 5
};

enum HemeDeviceKind {
    HE_KIND_CUDA = 1,
    HE_KIND_ROCM = 2,
    HE_KIND_METAL = 3,
    HE_KIND_VULKAN = 4,
    HE_KIND_REFERENCE = 5,
    HE_KIND_WEBGPU = 6,
    HE_KIND_OPENCL = 7,
    HE_KIND_CPU = 8
};

enum HemePadMode {
    HE_PAD_CONSTANT = 0,
    HE_PAD_REFLECT = 1,
    HE_PAD_REPLICATE = 2
};

enum HemeReduceOp {
    HE_REDUCE_OP_SUM = 0,
    HE_REDUCE_OP_MEAN = 1,
    HE_REDUCE_OP_MAX = 2,
    HE_REDUCE_OP_MIN = 3
};

enum HemeQuantKind {
    HE_QUANT_W4A16_INT4 = 0,
    HE_QUANT_W4A16_NF4 = 1,
    HE_QUANT_W8A8 = 2,
    HE_QUANT_Q4_0 = 3,
    HE_QUANT_Q8_0 = 4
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
    HE_TOPK_INDICES = 84,

    // ABI v4: Native dtype casts, quantized/3D/MoE/PagedAttn/VarlenAttn compute, and custom kernels
    HE_CAST = 90,
    HE_QMATMUL = 91,
    HE_CONV3D = 92,
    HE_GROUPED_GEMM = 93,
    HE_PAGED_ATTN = 94,
    HE_CUSTOM = 95,
    HE_OP_FLASH_ATTN_VARLEN = 96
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
    uint64_t dtype;
} HemeSpec;

typedef struct {
    uint32_t math_mode;
    uint32_t enable_buffer_pool;
    uint32_t storage_dtype;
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
    const HemeSpec *spec;
    const void *a;
    const void *b;
    const void *c;
    void *out;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t c_dtype;
    uint32_t out_dtype;
    uint64_t a_count;
    uint64_t b_count;
    uint64_t c_count;
    void *stream;
    int32_t device;
} HemeCustomOpArgs;

typedef int (*HemeCustomOpFn)(const HemeCustomOpArgs *args, void *user_data);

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
    // --- ABI v4 additions ---
    int (*append_typed)(void *context, const HemeSpec *spec, const uint8_t *data, size_t byte_len);
    int (*write_bytes)(void *context, uint64_t slot, const uint8_t *data, size_t byte_len);
    int (*read_bytes)(void *context, uint64_t slot, uint8_t *data, size_t byte_len);
    int (*register_custom_op)(void *context, const char *name, HemeCustomOpFn fn,
                              void *user_data, uint64_t *op_id_out);
    int (*comm_unique_id)(uint8_t *id_out, size_t *len_inout);
    int (*comm_init_rank)(void *context, int32_t world_size, int32_t rank,
                          const uint8_t *unique_id, size_t id_len, void **comm_out);
    int (*comm_destroy)(void *comm);
    int (*collective_allreduce)(void *comm, void *const *contexts, size_t world_size,
                                const uint64_t *slots, size_t slot_count, uint32_t reduce_op);
    int (*collective_broadcast)(void *comm, void *const *contexts, size_t world_size,
                                uint64_t slot, int32_t root);
    int (*collective_allgather)(void *comm, void *const *contexts, size_t world_size,
                                uint64_t send_slot, uint64_t recv_slot);
    int (*collective_reduce_scatter)(void *comm, void *const *contexts, size_t world_size,
                                     uint64_t send_slot, uint64_t recv_slot, uint32_t reduce_op);
    int (*collective_alltoall)(void *comm, void *const *contexts, size_t world_size,
                               uint64_t send_slot, uint64_t recv_slot);
    int (*collective_p2p_send)(void *comm, void *context, uint64_t slot, int32_t peer_rank);
    int (*collective_p2p_recv)(void *comm, void *context, uint64_t slot, int32_t peer_rank);
    // --- ABI v4 optional trailing extensions (NULL => bridge returns HE_UNSUPPORTED) ---
    // Async execution, streams, events, and non-blocking collective synchronization
    int (*stream_create)(void *context, void **stream_out);
    int (*stream_destroy)(void *context, void *stream);
    int (*stream_sync)(void *context, void *stream);
    int (*event_create)(void *context, void **event_out);
    int (*event_destroy)(void *context, void *event);
    int (*event_record)(void *context, void *event, void *stream);
    int (*event_wait)(void *context, void *stream, void *event);
    int (*forward_async)(void *context, uint64_t count, void *stream);
    int (*train_async)(void *context, uint64_t objective, void *stream, float *loss_out);
    int (*write_async)(void *context, uint64_t slot, const uint8_t *data, size_t byte_len,
                       void *stream);
    int (*read_async)(void *context, uint64_t slot, uint8_t *data, size_t byte_len,
                      void *stream);
    int (*collective_wait)(void *comm, void *context, void *stream);
    int (*collective_poll)(void *comm, void *context, int32_t *done_out);
    // Persistent device buffers & single-op eager dispatch (device-resident GpuTensor/GpuTape)
    int (*buf_alloc)(int32_t device, uint64_t count, uint32_t dtype, void **buf_out);
    void (*buf_free)(void *buf);
    int (*buf_write)(void *buf, const uint8_t *data, size_t byte_len);
    int (*buf_read)(void *buf, uint8_t *data, size_t byte_len);
    int (*buf_copy_d2d)(void *dst_buf, uint64_t dst_byte_off,
                        void *src_buf, uint64_t src_byte_off, size_t byte_len);
    int (*exec_eager_op)(int32_t device, const HemeSpec *spec,
                         void *const *in_bufs, size_t in_count,
                         void *out_buf, uint32_t math_mode);
    // Zero-host-copy device-to-device slot transfers & shared-buffer aliasing
    int (*slot_copy_d2d)(void *dst_ctx, uint64_t dst_slot, void *src_ctx, uint64_t src_slot);
    int (*slot_alias_buf)(void *context, uint64_t slot, void *buf);
    // Pinned host memory, DLPack v1.0 interop, and IPC memory handles
    int (*host_alloc_pinned)(int32_t device, size_t byte_len, void **ptr_out);
    int (*host_free_pinned)(void *ptr);
    int (*dlpack_export)(void *buf, const int64_t *shape, int32_t ndim, void **dl_managed_out);
    int (*dlpack_import)(int32_t device, void *dl_managed, void **buf_out,
                         uint64_t *count_out, uint32_t *dtype_out);
    // Metal moves a buffer into shared memory on its first export. That export returns
    // HE_UNSUPPORTED if a session ever aliased the buffer, or while a DLPack capsule of it is alive.
    int (*ipc_export_handle)(void *buf, uint8_t *handle_out, size_t *len_inout);
    int (*ipc_import_handle)(int32_t device, const uint8_t *handle, size_t len,
                             uint64_t count, uint32_t dtype, void **buf_out);
} HemeApi;

typedef const HemeApi *(*HemeEntry)(void);

#endif
