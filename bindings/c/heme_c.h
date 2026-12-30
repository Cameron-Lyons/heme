/*
 * Embeddable C11 client API for Heme ABI v4.1 native HAL backends.
 *
 * Wraps `cuda/api.h` and DLPack v1.0 (`backends/common/dlpack.h`) so C, C++,
 * Rust, Go, and Python callers can dynamically load any Heme HAL library
 * (CUDA, ROCm, Metal, Vulkan, OpenCL, WebGPU, CPU, or Reference), manage
 * sessions, persistent device buffers, async streams/events, eager ops,
 * collectives, IPC handles, and zero-copy DLPack tensors.
 */
#ifndef HEME_C_H
#define HEME_C_H

#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#if __has_include("../../cuda/api.h")
#include "../../cuda/api.h"
#elif __has_include("cuda/api.h")
#include "cuda/api.h"
#else
#include "api.h"
#endif
#if __has_include("../../backends/common/dlpack.h")
#include "../../backends/common/dlpack.h"
#elif __has_include("backends/common/dlpack.h")
#include "backends/common/dlpack.h"
#else
#include "dlpack.h"
#endif
#else
#include "../../cuda/api.h"
#include "../../backends/common/dlpack.h"
#endif

#ifndef HEME_C_API
#if defined(_WIN32) && !defined(HEME_C_STATIC)
#if defined(HEME_C_BUILD_DLL)
#define HEME_C_API __declspec(dllexport)
#else
#define HEME_C_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define HEME_C_API __attribute__((visibility("default")))
#else
#define HEME_C_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HemeBackend HemeBackend;
typedef struct HemeSession HemeSession;
typedef struct HemeBuffer HemeBuffer;
typedef struct HemeStream HemeStream;
typedef struct HemeEvent HemeEvent;
typedef struct HemeComm HemeComm;

/* --- Version, diagnostics, and dtype metadata --- */

HEME_C_API uint32_t heme_c_abi_version(void);
HEME_C_API const char *heme_c_status_string(int status);
HEME_C_API size_t heme_c_dtype_size(uint32_t dtype);
HEME_C_API int heme_c_dtype_is_block(uint32_t dtype);
HEME_C_API int heme_c_byte_size_for(uint32_t dtype, uint64_t count, size_t *out_bytes);

/* --- Backend library lifecycle & device discovery --- */

HEME_C_API int heme_c_backend_load(const char *library_path, HemeBackend **out_backend);
HEME_C_API void heme_c_backend_unload(HemeBackend *backend);
HEME_C_API int heme_c_device_count(const HemeBackend *backend, int32_t *out_count);
HEME_C_API int heme_c_device_info(const HemeBackend *backend, int32_t device, HemeDeviceInfo *out_info);

/* --- Compiled graph sessions --- */

HEME_C_API int heme_c_session_open(
    HemeBackend *backend,
    int32_t device,
    size_t capacity,
    const HemeSessionOptions *options,
    HemeSession **out_session);
HEME_C_API void heme_c_session_close(HemeSession *session);
HEME_C_API int heme_c_session_set_options(HemeSession *session, const HemeSessionOptions *options);
HEME_C_API int heme_c_session_append(
    HemeSession *session,
    const HemeSpec *spec,
    const float *data,
    size_t size);
HEME_C_API int heme_c_session_append_typed(
    HemeSession *session,
    const HemeSpec *spec,
    const uint8_t *data,
    size_t byte_len);
HEME_C_API int heme_c_session_update(HemeSession *session, uint64_t target, uint64_t source);
HEME_C_API int heme_c_session_forward(HemeSession *session, uint64_t count);
HEME_C_API int heme_c_session_train(HemeSession *session, uint64_t objective, float *out_loss);
HEME_C_API int heme_c_session_train_subset(
    HemeSession *session,
    uint64_t objective,
    const uint64_t *targets,
    const uint64_t *sources,
    size_t count,
    float *out_loss);
HEME_C_API int heme_c_session_write(HemeSession *session, uint64_t slot, const float *data, size_t size);
HEME_C_API int heme_c_session_read(HemeSession *session, uint64_t slot, float *data, size_t size);
HEME_C_API int heme_c_session_write_bytes(
    HemeSession *session,
    uint64_t slot,
    const uint8_t *data,
    size_t byte_len);
HEME_C_API int heme_c_session_read_bytes(
    HemeSession *session,
    uint64_t slot,
    uint8_t *data,
    size_t byte_len);
HEME_C_API int heme_c_session_memory_stats(HemeSession *session, HemeMemoryStats *out_stats);
HEME_C_API int heme_c_session_profile(
    HemeSession *session,
    uint64_t count,
    uint64_t *out_step_ns,
    uint64_t *out_total_ns);
HEME_C_API int heme_c_session_register_custom_op(
    HemeSession *session,
    const char *name,
    HemeCustomOpFn fn,
    void *user_data,
    uint64_t *out_op_id);
HEME_C_API int heme_c_session_slot_copy_d2d(
    HemeSession *dst_session,
    uint64_t dst_slot,
    HemeSession *src_session,
    uint64_t src_slot);
HEME_C_API int heme_c_session_slot_alias_buf(
    HemeSession *session,
    uint64_t slot,
    HemeBuffer *buffer);

/* --- Async streams and events --- */

HEME_C_API int heme_c_stream_create(HemeSession *session, HemeStream **out_stream);
HEME_C_API void heme_c_stream_destroy(HemeStream *stream);
HEME_C_API int heme_c_stream_sync(HemeStream *stream);
HEME_C_API int heme_c_event_create(HemeSession *session, HemeEvent **out_event);
HEME_C_API void heme_c_event_destroy(HemeEvent *event);
HEME_C_API int heme_c_event_record(HemeEvent *event, HemeStream *stream);
HEME_C_API int heme_c_event_wait(HemeStream *stream, HemeEvent *event);
HEME_C_API int heme_c_session_forward_async(
    HemeSession *session,
    uint64_t count,
    HemeStream *stream);
HEME_C_API int heme_c_session_write_async(
    HemeSession *session,
    uint64_t slot,
    const uint8_t *data,
    size_t byte_len,
    HemeStream *stream);
HEME_C_API int heme_c_session_read_async(
    HemeSession *session,
    uint64_t slot,
    uint8_t *data,
    size_t byte_len,
    HemeStream *stream);

/* --- Persistent device buffers & single-op eager execution --- */

HEME_C_API int heme_c_buffer_alloc(
    HemeBackend *backend,
    int32_t device,
    uint64_t count,
    uint32_t dtype,
    HemeBuffer **out_buffer);
HEME_C_API void heme_c_buffer_free(HemeBuffer *buffer);
HEME_C_API int heme_c_buffer_info(
    const HemeBuffer *buffer,
    int32_t *out_device,
    uint64_t *out_count,
    uint32_t *out_dtype);
HEME_C_API int heme_c_buffer_write(HemeBuffer *buffer, const uint8_t *data, size_t byte_len);
HEME_C_API int heme_c_buffer_read(const HemeBuffer *buffer, uint8_t *data, size_t byte_len);
HEME_C_API int heme_c_buffer_copy_d2d(
    HemeBuffer *dst_buffer,
    uint64_t dst_byte_offset,
    const HemeBuffer *src_buffer,
    uint64_t src_byte_offset,
    size_t byte_len);
HEME_C_API int heme_c_exec_eager_op(
    HemeBackend *backend,
    int32_t device,
    const HemeSpec *spec,
    HemeBuffer *const *in_buffers,
    size_t in_count,
    HemeBuffer *out_buffer,
    uint32_t math_mode);

/* --- Pinned host memory, DLPack v1.0 interop, and IPC handles --- */

HEME_C_API int heme_c_host_alloc_pinned(
    HemeBackend *backend,
    int32_t device,
    size_t byte_len,
    void **out_ptr);
HEME_C_API int heme_c_host_free_pinned(HemeBackend *backend, void *ptr);
HEME_C_API int heme_c_buffer_to_dlpack(
    HemeBuffer *buffer,
    const int64_t *shape,
    int32_t ndim,
    DLManagedTensor **out_dlpack);
/*
 * Imports a DLManagedTensor into a HemeBuffer. Following the DLPack protocol,
 * on HE_OK ownership of `dlpack` is transferred to the backend (its deleter is
 * invoked by the backend); callers must NOT call `heme_c_dlpack_delete(dlpack)`
 * after a successful import.
 */
HEME_C_API int heme_c_buffer_from_dlpack(
    HemeBackend *backend,
    int32_t device,
    DLManagedTensor *dlpack,
    HemeBuffer **out_buffer,
    uint64_t *out_count,
    uint32_t *out_dtype);
HEME_C_API void heme_c_dlpack_delete(DLManagedTensor *dlpack);
HEME_C_API int heme_c_ipc_export(HemeBuffer *buffer, uint8_t *handle_out, size_t *len_inout);
HEME_C_API int heme_c_ipc_import(
    HemeBackend *backend,
    int32_t device,
    const uint8_t *handle,
    size_t len,
    uint64_t count,
    uint32_t dtype,
    HemeBuffer **out_buffer);

/* --- Collectives --- */

HEME_C_API int heme_c_comm_unique_id(HemeBackend *backend, uint8_t *id_out, size_t *len_inout);
HEME_C_API int heme_c_comm_init_rank(
    HemeSession *session,
    int32_t world_size,
    int32_t rank,
    const uint8_t *unique_id,
    size_t id_len,
    HemeComm **out_comm);
HEME_C_API void heme_c_comm_destroy(HemeComm *comm);
HEME_C_API int heme_c_collective_allreduce(
    HemeComm *comm,
    HemeSession *const *sessions,
    size_t world_size,
    const uint64_t *slots,
    size_t slot_count,
    uint32_t reduce_op);
HEME_C_API int heme_c_collective_broadcast(
    HemeComm *comm,
    HemeSession *const *sessions,
    size_t world_size,
    uint64_t slot,
    int32_t root);

#ifdef __cplusplus
}
#endif

#endif /* HEME_C_H */
