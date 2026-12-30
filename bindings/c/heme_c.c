/*
 * Embeddable C11 client library implementation wrapping Heme ABI v4.1 HAL backends.
 */
#ifndef HEME_C_BUILD_DLL
#define HEME_C_BUILD_DLL
#endif
#include "heme_c.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef HMODULE HemeLibHandle;
typedef FARPROC HemeSymbol;

static HemeLibHandle heme_lib_open(const char *path) { return LoadLibraryA(path); }
static HemeSymbol heme_lib_sym(HemeLibHandle lib, const char *sym) { return GetProcAddress(lib, sym); }
static void heme_lib_close(HemeLibHandle lib) {
    if (lib) (void)FreeLibrary(lib);
}
#else
#include <dlfcn.h>

typedef void *HemeLibHandle;
typedef void *HemeSymbol;

static HemeLibHandle heme_lib_open(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static HemeSymbol heme_lib_sym(HemeLibHandle lib, const char *sym) { return dlsym(lib, sym); }
static void heme_lib_close(HemeLibHandle lib) {
    if (lib) (void)dlclose(lib);
}
#endif

struct HemeBackend {
    HemeLibHandle library;
    const HemeApi *api;
    size_t refcount;
};

struct HemeSession {
    HemeBackend *backend;
    void *context;
    int32_t device;
};

struct HemeBuffer {
    HemeBackend *backend;
    void *buf;
    int32_t device;
    uint64_t count;
    uint32_t dtype;
};

struct HemeStream {
    HemeSession *session;
    void *stream;
};

struct HemeEvent {
    HemeSession *session;
    void *event;
};

struct HemeComm {
    HemeBackend *backend;
    void *comm;
};

static void backend_retain(HemeBackend *b) {
    if (b) ++b->refcount;
}

static void backend_release(HemeBackend *b) {
    if (!b) return;
    if (b->refcount > 1) {
        --b->refcount;
        return;
    }
    if (b->library) heme_lib_close(b->library);
    free(b);
}

uint32_t heme_c_abi_version(void) { return HEME_ABI; }

const char *heme_c_status_string(int status) {
    switch (status) {
        case HE_OK: return "ok";
        case HE_LOAD: return "failed to load native HAL backend library";
        case HE_ABI: return "incompatible backend ABI version or HemeSpec layout";
        case HE_DEVICE: return "requested device unavailable";
        case HE_ALLOC: return "host or device allocation failed";
        case HE_INVALID: return "invalid argument or schedule specification";
        case HE_NONFINITE: return "non-finite (NaN or Inf) value encountered";
        case HE_BLAS: return "BLAS initialization or GEMM dispatch failed";
        case HE_UNSUPPORTED: return "unsupported operation or ABI v4 extension";
        default: return "unknown Heme status code";
    }
}

size_t heme_c_dtype_size(uint32_t dtype) {
    switch (dtype) {
        case HE_DTYPE_F32:
        case HE_DTYPE_I32:
        case HE_DTYPE_U32:
            return 4;
        case HE_DTYPE_F16:
        case HE_DTYPE_BF16:
        case HE_DTYPE_I16:
        case HE_DTYPE_U16:
            return 2;
        case HE_DTYPE_F8_E4M3:
        case HE_DTYPE_F8_E5M2:
        case HE_DTYPE_I8:
        case HE_DTYPE_U8:
        case HE_DTYPE_BOOL:
            return 1;
        case HE_DTYPE_I64:
        case HE_DTYPE_U64:
        case HE_DTYPE_F64:
            return 8;
        default:
            return 0;
    }
}

int heme_c_dtype_is_block(uint32_t dtype) {
    return (dtype == HE_DTYPE_Q4_NF4 || dtype == HE_DTYPE_Q4_0 || dtype == HE_DTYPE_Q8_0) ? 1 : 0;
}

int heme_c_byte_size_for(uint32_t dtype, uint64_t count, size_t *out_bytes) {
    if (!out_bytes) return HE_INVALID;
    if (dtype == HE_DTYPE_Q4_NF4 || dtype == HE_DTYPE_Q4_0) {
        if ((count % 32ULL) != 0ULL) return HE_INVALID;
        uint64_t blocks = count / 32ULL;
        if (blocks > SIZE_MAX / 18ULL) return HE_INVALID;
        *out_bytes = (size_t)(blocks * 18ULL);
        return HE_OK;
    }
    if (dtype == HE_DTYPE_Q8_0) {
        if ((count % 32ULL) != 0ULL) return HE_INVALID;
        uint64_t blocks = count / 32ULL;
        if (blocks > SIZE_MAX / 34ULL) return HE_INVALID;
        *out_bytes = (size_t)(blocks * 34ULL);
        return HE_OK;
    }
    size_t elem = heme_c_dtype_size(dtype);
    if (elem == 0) return HE_INVALID;
    if (count > (uint64_t)(SIZE_MAX / elem)) return HE_INVALID;
    *out_bytes = (size_t)(count * (uint64_t)elem);
    return HE_OK;
}

int heme_c_backend_load(const char *library_path, HemeBackend **out_backend) {
    if (!library_path || !library_path[0] || !out_backend) return HE_INVALID;
    *out_backend = NULL;

    HemeLibHandle lib = heme_lib_open(library_path);
    if (!lib) return HE_LOAD;

    HemeSymbol sym = heme_lib_sym(lib, "heme_backend_v1");
    HemeEntry entry = NULL;
    if (sym) memcpy(&entry, &sym, sizeof(entry));
    const HemeApi *api = entry ? entry() : NULL;
    if (!api || api->abi != HEME_ABI || api->spec_size != sizeof(HemeSpec) ||
        !api->open || !api->close || !api->append || !api->update ||
        !api->forward || !api->train || !api->write || !api->read ||
        !api->set_options || !api->device_count || !api->device_info ||
        !api->memory_stats || !api->profile || !api->train_subset ||
        !api->allreduce_mean || !api->append_typed || !api->write_bytes ||
        !api->read_bytes || !api->register_custom_op) {
        heme_lib_close(lib);
        return HE_ABI;
    }

    HemeBackend *b = (HemeBackend *)calloc(1, sizeof(*b));
    if (!b) {
        heme_lib_close(lib);
        return HE_ALLOC;
    }
    b->library = lib;
    b->api = api;
    b->refcount = 1;
    *out_backend = b;
    return HE_OK;
}

void heme_c_backend_unload(HemeBackend *backend) {
    backend_release(backend);
}

int heme_c_device_count(const HemeBackend *backend, int32_t *out_count) {
    if (!backend || !backend->api || !out_count) return HE_INVALID;
    return backend->api->device_count(out_count);
}

int heme_c_device_info(const HemeBackend *backend, int32_t device, HemeDeviceInfo *out_info) {
    if (!backend || !backend->api || !out_info) return HE_INVALID;
    return backend->api->device_info(device, out_info);
}

int heme_c_session_open(
    HemeBackend *backend,
    int32_t device,
    size_t capacity,
    const HemeSessionOptions *options,
    HemeSession **out_session) {
    if (!backend || !backend->api || !out_session) return HE_INVALID;
    *out_session = NULL;

    void *context = NULL;
    int rc = backend->api->open(device, capacity, &context);
    if (rc != HE_OK) return rc;

    if (options) {
        rc = backend->api->set_options(context, options);
        if (rc != HE_OK) {
            backend->api->close(context);
            return rc;
        }
    }

    HemeSession *sess = (HemeSession *)calloc(1, sizeof(*sess));
    if (!sess) {
        backend->api->close(context);
        return HE_ALLOC;
    }
    backend_retain(backend);
    sess->backend = backend;
    sess->context = context;
    sess->device = device;
    *out_session = sess;
    return HE_OK;
}

void heme_c_session_close(HemeSession *session) {
    if (!session) return;
    if (session->backend && session->backend->api && session->context) {
        session->backend->api->close(session->context);
    }
    backend_release(session->backend);
    free(session);
}

int heme_c_session_set_options(HemeSession *session, const HemeSessionOptions *options) {
    if (!session || !session->backend || !options) return HE_INVALID;
    return session->backend->api->set_options(session->context, options);
}

int heme_c_session_append(
    HemeSession *session,
    const HemeSpec *spec,
    const float *data,
    size_t size) {
    if (!session || !session->backend || !spec) return HE_INVALID;
    return session->backend->api->append(session->context, spec, data, size);
}

int heme_c_session_append_typed(
    HemeSession *session,
    const HemeSpec *spec,
    const uint8_t *data,
    size_t byte_len) {
    if (!session || !session->backend || !spec) return HE_INVALID;
    return session->backend->api->append_typed(session->context, spec, data, byte_len);
}

int heme_c_session_update(HemeSession *session, uint64_t target, uint64_t source) {
    if (!session || !session->backend) return HE_INVALID;
    return session->backend->api->update(session->context, target, source);
}

int heme_c_session_forward(HemeSession *session, uint64_t count) {
    if (!session || !session->backend) return HE_INVALID;
    return session->backend->api->forward(session->context, count);
}

int heme_c_session_train(HemeSession *session, uint64_t objective, float *out_loss) {
    if (!session || !session->backend || !out_loss) return HE_INVALID;
    return session->backend->api->train(session->context, objective, out_loss);
}

int heme_c_session_train_subset(
    HemeSession *session,
    uint64_t objective,
    const uint64_t *targets,
    const uint64_t *sources,
    size_t count,
    float *out_loss) {
    if (!session || !session->backend || !out_loss) return HE_INVALID;
    return session->backend->api->train_subset(
        session->context, objective, targets, sources, count, out_loss);
}

int heme_c_session_write(HemeSession *session, uint64_t slot, const float *data, size_t size) {
    if (!session || !session->backend) return HE_INVALID;
    return session->backend->api->write(session->context, slot, data, size);
}

int heme_c_session_read(HemeSession *session, uint64_t slot, float *data, size_t size) {
    if (!session || !session->backend) return HE_INVALID;
    return session->backend->api->read(session->context, slot, data, size);
}

int heme_c_session_write_bytes(
    HemeSession *session,
    uint64_t slot,
    const uint8_t *data,
    size_t byte_len) {
    if (!session || !session->backend) return HE_INVALID;
    return session->backend->api->write_bytes(session->context, slot, data, byte_len);
}

int heme_c_session_read_bytes(
    HemeSession *session,
    uint64_t slot,
    uint8_t *data,
    size_t byte_len) {
    if (!session || !session->backend) return HE_INVALID;
    return session->backend->api->read_bytes(session->context, slot, data, byte_len);
}

int heme_c_session_memory_stats(HemeSession *session, HemeMemoryStats *out_stats) {
    if (!session || !session->backend || !out_stats) return HE_INVALID;
    return session->backend->api->memory_stats(session->context, out_stats);
}

int heme_c_session_profile(
    HemeSession *session,
    uint64_t count,
    uint64_t *out_step_ns,
    uint64_t *out_total_ns) {
    if (!session || !session->backend || !out_step_ns || !out_total_ns) return HE_INVALID;
    return session->backend->api->profile(session->context, count, out_step_ns, out_total_ns);
}

int heme_c_session_register_custom_op(
    HemeSession *session,
    const char *name,
    HemeCustomOpFn fn,
    void *user_data,
    uint64_t *out_op_id) {
    if (!session || !session->backend || !name || !fn || !out_op_id) return HE_INVALID;
    return session->backend->api->register_custom_op(session->context, name, fn, user_data, out_op_id);
}

int heme_c_session_slot_copy_d2d(
    HemeSession *dst_session,
    uint64_t dst_slot,
    HemeSession *src_session,
    uint64_t src_slot) {
    if (!dst_session || !src_session || !dst_session->backend) return HE_INVALID;
    if (dst_session->backend->api != src_session->backend->api) return HE_INVALID;
    if (!dst_session->backend->api->slot_copy_d2d) return HE_UNSUPPORTED;
    return dst_session->backend->api->slot_copy_d2d(
        dst_session->context, dst_slot, src_session->context, src_slot);
}

int heme_c_session_slot_alias_buf(
    HemeSession *session,
    uint64_t slot,
    HemeBuffer *buffer) {
    if (!session || !buffer || !session->backend) return HE_INVALID;
    if (session->backend->api != buffer->backend->api) return HE_INVALID;
    if (!session->backend->api->slot_alias_buf) return HE_UNSUPPORTED;
    return session->backend->api->slot_alias_buf(session->context, slot, buffer->buf);
}

int heme_c_stream_create(HemeSession *session, HemeStream **out_stream) {
    if (!session || !session->backend || !out_stream) return HE_INVALID;
    *out_stream = NULL;
    if (!session->backend->api->stream_create) return HE_UNSUPPORTED;
    void *st = NULL;
    int rc = session->backend->api->stream_create(session->context, &st);
    if (rc != HE_OK) return rc;
    HemeStream *hs = (HemeStream *)calloc(1, sizeof(*hs));
    if (!hs) {
        if (session->backend->api->stream_destroy) {
            (void)session->backend->api->stream_destroy(session->context, st);
        }
        return HE_ALLOC;
    }
    hs->session = session;
    hs->stream = st;
    *out_stream = hs;
    return HE_OK;
}

void heme_c_stream_destroy(HemeStream *stream) {
    if (!stream) return;
    if (stream->session && stream->session->backend &&
        stream->session->backend->api->stream_destroy && stream->stream) {
        (void)stream->session->backend->api->stream_destroy(stream->session->context, stream->stream);
    }
    free(stream);
}

int heme_c_stream_sync(HemeStream *stream) {
    if (!stream || !stream->session || !stream->session->backend) return HE_INVALID;
    if (!stream->session->backend->api->stream_sync) return HE_UNSUPPORTED;
    return stream->session->backend->api->stream_sync(stream->session->context, stream->stream);
}

int heme_c_event_create(HemeSession *session, HemeEvent **out_event) {
    if (!session || !session->backend || !out_event) return HE_INVALID;
    *out_event = NULL;
    if (!session->backend->api->event_create) return HE_UNSUPPORTED;
    void *ev = NULL;
    int rc = session->backend->api->event_create(session->context, &ev);
    if (rc != HE_OK) return rc;
    HemeEvent *he = (HemeEvent *)calloc(1, sizeof(*he));
    if (!he) {
        if (session->backend->api->event_destroy) {
            (void)session->backend->api->event_destroy(session->context, ev);
        }
        return HE_ALLOC;
    }
    he->session = session;
    he->event = ev;
    *out_event = he;
    return HE_OK;
}

void heme_c_event_destroy(HemeEvent *event) {
    if (!event) return;
    if (event->session && event->session->backend &&
        event->session->backend->api->event_destroy && event->event) {
        (void)event->session->backend->api->event_destroy(event->session->context, event->event);
    }
    free(event);
}

int heme_c_event_record(HemeEvent *event, HemeStream *stream) {
    if (!event || !stream || !event->session || !event->session->backend) return HE_INVALID;
    if (!event->session->backend->api->event_record) return HE_UNSUPPORTED;
    return event->session->backend->api->event_record(
        event->session->context, event->event, stream->stream);
}

int heme_c_event_wait(HemeStream *stream, HemeEvent *event) {
    if (!stream || !event || !stream->session || !stream->session->backend) return HE_INVALID;
    if (!stream->session->backend->api->event_wait) return HE_UNSUPPORTED;
    return stream->session->backend->api->event_wait(
        stream->session->context, stream->stream, event->event);
}

int heme_c_session_forward_async(HemeSession *session, uint64_t count, HemeStream *stream) {
    if (!session || !stream || !session->backend) return HE_INVALID;
    if (!session->backend->api->forward_async) return HE_UNSUPPORTED;
    return session->backend->api->forward_async(session->context, count, stream->stream);
}

int heme_c_session_write_async(
    HemeSession *session,
    uint64_t slot,
    const uint8_t *data,
    size_t byte_len,
    HemeStream *stream) {
    if (!session || !stream || !session->backend) return HE_INVALID;
    if (!session->backend->api->write_async) return HE_UNSUPPORTED;
    return session->backend->api->write_async(session->context, slot, data, byte_len, stream->stream);
}

int heme_c_session_read_async(
    HemeSession *session,
    uint64_t slot,
    uint8_t *data,
    size_t byte_len,
    HemeStream *stream) {
    if (!session || !stream || !session->backend) return HE_INVALID;
    if (!session->backend->api->read_async) return HE_UNSUPPORTED;
    return session->backend->api->read_async(session->context, slot, data, byte_len, stream->stream);
}

int heme_c_buffer_alloc(
    HemeBackend *backend,
    int32_t device,
    uint64_t count,
    uint32_t dtype,
    HemeBuffer **out_buffer) {
    if (!backend || !backend->api || !out_buffer) return HE_INVALID;
    *out_buffer = NULL;
    if (!backend->api->buf_alloc || !backend->api->buf_free) return HE_UNSUPPORTED;

    void *raw = NULL;
    int rc = backend->api->buf_alloc(device, count, dtype, &raw);
    if (rc != HE_OK) return rc;

    HemeBuffer *hb = (HemeBuffer *)calloc(1, sizeof(*hb));
    if (!hb) {
        backend->api->buf_free(raw);
        return HE_ALLOC;
    }
    backend_retain(backend);
    hb->backend = backend;
    hb->buf = raw;
    hb->device = device;
    hb->count = count;
    hb->dtype = dtype;
    *out_buffer = hb;
    return HE_OK;
}

void heme_c_buffer_free(HemeBuffer *buffer) {
    if (!buffer) return;
    if (buffer->backend && buffer->backend->api && buffer->backend->api->buf_free && buffer->buf) {
        buffer->backend->api->buf_free(buffer->buf);
    }
    backend_release(buffer->backend);
    free(buffer);
}

int heme_c_buffer_info(
    const HemeBuffer *buffer,
    int32_t *out_device,
    uint64_t *out_count,
    uint32_t *out_dtype) {
    if (!buffer) return HE_INVALID;
    if (out_device) *out_device = buffer->device;
    if (out_count) *out_count = buffer->count;
    if (out_dtype) *out_dtype = buffer->dtype;
    return HE_OK;
}

int heme_c_buffer_write(HemeBuffer *buffer, const uint8_t *data, size_t byte_len) {
    if (!buffer || !buffer->backend) return HE_INVALID;
    if (!buffer->backend->api->buf_write) return HE_UNSUPPORTED;
    return buffer->backend->api->buf_write(buffer->buf, data, byte_len);
}

int heme_c_buffer_read(const HemeBuffer *buffer, uint8_t *data, size_t byte_len) {
    if (!buffer || !buffer->backend) return HE_INVALID;
    if (!buffer->backend->api->buf_read) return HE_UNSUPPORTED;
    return buffer->backend->api->buf_read(buffer->buf, data, byte_len);
}

int heme_c_buffer_copy_d2d(
    HemeBuffer *dst_buffer,
    uint64_t dst_byte_offset,
    const HemeBuffer *src_buffer,
    uint64_t src_byte_offset,
    size_t byte_len) {
    if (!dst_buffer || !src_buffer || !dst_buffer->backend) return HE_INVALID;
    if (dst_buffer->backend->api != src_buffer->backend->api) return HE_INVALID;
    if (!dst_buffer->backend->api->buf_copy_d2d) return HE_UNSUPPORTED;
    return dst_buffer->backend->api->buf_copy_d2d(
        dst_buffer->buf, dst_byte_offset, src_buffer->buf, src_byte_offset, byte_len);
}

int heme_c_exec_eager_op(
    HemeBackend *backend,
    int32_t device,
    const HemeSpec *spec,
    HemeBuffer *const *in_buffers,
    size_t in_count,
    HemeBuffer *out_buffer,
    uint32_t math_mode) {
    if (!backend || !backend->api || !spec || !out_buffer) return HE_INVALID;
    if (in_count > 0 && !in_buffers) return HE_INVALID;
    if (!backend->api->exec_eager_op) return HE_UNSUPPORTED;

    void *stack_in[8] = {0};
    void **raw_in = stack_in;
    if (in_count > 8) {
        raw_in = (void **)malloc(in_count * sizeof(void *));
        if (!raw_in) return HE_ALLOC;
    }
    for (size_t i = 0; i < in_count; ++i) {
        if (!in_buffers[i] || in_buffers[i]->backend->api != backend->api) {
            if (raw_in != stack_in) free(raw_in);
            return HE_INVALID;
        }
        raw_in[i] = in_buffers[i]->buf;
    }
    int rc = backend->api->exec_eager_op(
        device, spec, raw_in, in_count, out_buffer->buf, math_mode);
    if (raw_in != stack_in) free(raw_in);
    return rc;
}

int heme_c_host_alloc_pinned(
    HemeBackend *backend,
    int32_t device,
    size_t byte_len,
    void **out_ptr) {
    if (!backend || !backend->api || !out_ptr) return HE_INVALID;
    if (!backend->api->host_alloc_pinned) return HE_UNSUPPORTED;
    return backend->api->host_alloc_pinned(device, byte_len, out_ptr);
}

int heme_c_host_free_pinned(HemeBackend *backend, void *ptr) {
    if (!backend || !backend->api) return HE_INVALID;
    if (!backend->api->host_free_pinned) return HE_UNSUPPORTED;
    return backend->api->host_free_pinned(ptr);
}

int heme_c_buffer_to_dlpack(
    HemeBuffer *buffer,
    const int64_t *shape,
    int32_t ndim,
    DLManagedTensor **out_dlpack) {
    if (!buffer || !buffer->backend || !out_dlpack || ndim < 0) return HE_INVALID;
    if (ndim > 0 && !shape) return HE_INVALID;
    *out_dlpack = NULL;
    if (!buffer->backend->api->dlpack_export) return HE_UNSUPPORTED;
    void *managed = NULL;
    int rc = buffer->backend->api->dlpack_export(buffer->buf, shape, ndim, &managed);
    if (rc != HE_OK) return rc;
    *out_dlpack = (DLManagedTensor *)managed;
    return HE_OK;
}

int heme_c_buffer_from_dlpack(
    HemeBackend *backend,
    int32_t device,
    DLManagedTensor *dlpack,
    HemeBuffer **out_buffer,
    uint64_t *out_count,
    uint32_t *out_dtype) {
    if (!backend || !backend->api || !dlpack || !out_buffer) return HE_INVALID;
    *out_buffer = NULL;
    if (!backend->api->dlpack_import || !backend->api->buf_free) return HE_UNSUPPORTED;

    void *raw = NULL;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    int rc = backend->api->dlpack_import(device, (void *)dlpack, &raw, &count, &dtype);
    if (rc != HE_OK) return rc;

    HemeBuffer *hb = (HemeBuffer *)calloc(1, sizeof(*hb));
    if (!hb) {
        backend->api->buf_free(raw);
        return HE_ALLOC;
    }
    backend_retain(backend);
    hb->backend = backend;
    hb->buf = raw;
    hb->device = device;
    hb->count = count;
    hb->dtype = dtype;
    *out_buffer = hb;
    if (out_count) *out_count = count;
    if (out_dtype) *out_dtype = dtype;
    return HE_OK;
}

void heme_c_dlpack_delete(DLManagedTensor *dlpack) {
    if (dlpack && dlpack->deleter) {
        dlpack->deleter(dlpack);
    }
}

int heme_c_ipc_export(HemeBuffer *buffer, uint8_t *handle_out, size_t *len_inout) {
    if (!buffer || !buffer->backend || !handle_out || !len_inout) return HE_INVALID;
    if (!buffer->backend->api->ipc_export_handle) return HE_UNSUPPORTED;
    return buffer->backend->api->ipc_export_handle(buffer->buf, handle_out, len_inout);
}

int heme_c_ipc_import(
    HemeBackend *backend,
    int32_t device,
    const uint8_t *handle,
    size_t len,
    uint64_t count,
    uint32_t dtype,
    HemeBuffer **out_buffer) {
    if (!backend || !backend->api || !handle || !out_buffer) return HE_INVALID;
    *out_buffer = NULL;
    if (!backend->api->ipc_import_handle || !backend->api->buf_free) return HE_UNSUPPORTED;
    void *raw = NULL;
    int rc = backend->api->ipc_import_handle(device, handle, len, count, dtype, &raw);
    if (rc != HE_OK) return rc;
    HemeBuffer *hb = (HemeBuffer *)calloc(1, sizeof(*hb));
    if (!hb) {
        backend->api->buf_free(raw);
        return HE_ALLOC;
    }
    backend_retain(backend);
    hb->backend = backend;
    hb->buf = raw;
    hb->device = device;
    hb->count = count;
    hb->dtype = dtype;
    *out_buffer = hb;
    return HE_OK;
}

int heme_c_comm_unique_id(HemeBackend *backend, uint8_t *id_out, size_t *len_inout) {
    if (!backend || !backend->api || !id_out || !len_inout) return HE_INVALID;
    if (!backend->api->comm_unique_id) return HE_UNSUPPORTED;
    return backend->api->comm_unique_id(id_out, len_inout);
}

int heme_c_comm_init_rank(
    HemeSession *session,
    int32_t world_size,
    int32_t rank,
    const uint8_t *unique_id,
    size_t id_len,
    HemeComm **out_comm) {
    if (!session || !session->backend || !unique_id || !out_comm) return HE_INVALID;
    *out_comm = NULL;
    if (!session->backend->api->comm_init_rank) return HE_UNSUPPORTED;
    void *raw = NULL;
    int rc = session->backend->api->comm_init_rank(
        session->context, world_size, rank, unique_id, id_len, &raw);
    if (rc != HE_OK) return rc;
    HemeComm *hc = (HemeComm *)calloc(1, sizeof(*hc));
    if (!hc) {
        if (session->backend->api->comm_destroy) {
            (void)session->backend->api->comm_destroy(raw);
        }
        return HE_ALLOC;
    }
    backend_retain(session->backend);
    hc->backend = session->backend;
    hc->comm = raw;
    *out_comm = hc;
    return HE_OK;
}

void heme_c_comm_destroy(HemeComm *comm) {
    if (!comm) return;
    if (comm->backend && comm->backend->api && comm->backend->api->comm_destroy && comm->comm) {
        (void)comm->backend->api->comm_destroy(comm->comm);
    }
    backend_release(comm->backend);
    free(comm);
}

int heme_c_collective_allreduce(
    HemeComm *comm,
    HemeSession *const *sessions,
    size_t world_size,
    const uint64_t *slots,
    size_t slot_count,
    uint32_t reduce_op) {
    if (!comm || !comm->backend || !sessions || world_size == 0 || !slots) return HE_INVALID;
    if (!comm->backend->api->collective_allreduce) return HE_UNSUPPORTED;
    void *stack_ctxs[16] = {0};
    void **ctxs = stack_ctxs;
    if (world_size > 16) {
        ctxs = (void **)malloc(world_size * sizeof(void *));
        if (!ctxs) return HE_ALLOC;
    }
    for (size_t i = 0; i < world_size; ++i) {
        if (!sessions[i]) {
            if (ctxs != stack_ctxs) free(ctxs);
            return HE_INVALID;
        }
        ctxs[i] = sessions[i]->context;
    }
    int rc = comm->backend->api->collective_allreduce(
        comm->comm, ctxs, world_size, slots, slot_count, reduce_op);
    if (ctxs != stack_ctxs) free(ctxs);
    return rc;
}

int heme_c_collective_broadcast(
    HemeComm *comm,
    HemeSession *const *sessions,
    size_t world_size,
    uint64_t slot,
    int32_t root) {
    if (!comm || !comm->backend || !sessions || world_size == 0) return HE_INVALID;
    if (!comm->backend->api->collective_broadcast) return HE_UNSUPPORTED;
    void *stack_ctxs[16] = {0};
    void **ctxs = stack_ctxs;
    if (world_size > 16) {
        ctxs = (void **)malloc(world_size * sizeof(void *));
        if (!ctxs) return HE_ALLOC;
    }
    for (size_t i = 0; i < world_size; ++i) {
        if (!sessions[i]) {
            if (ctxs != stack_ctxs) free(ctxs);
            return HE_INVALID;
        }
        ctxs[i] = sessions[i]->context;
    }
    int rc = comm->backend->api->collective_broadcast(comm->comm, ctxs, world_size, slot, root);
    if (ctxs != stack_ctxs) free(ctxs);
    return rc;
}
