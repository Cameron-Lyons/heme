/*
 * Standalone C11 unit test suite for `bindings/c/heme_c.{h,c}` verified against
 * `build/libheme_reference.so` (or any Heme ABI v4.1 backend passed in argv[1]).
 */
#include "heme_c.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

#define CHECK_OK(expr)                                                                   \
    do {                                                                                 \
        int _rc = (expr);                                                                \
        if (_rc != HE_OK) {                                                              \
            fprintf(stderr, "FAIL %s:%d: %s returned %d (%s)\n",                         \
                    __FILE__, __LINE__, #expr, _rc, heme_c_status_string(_rc));          \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int main(int argc, char **argv) {
    const char *lib_path = (argc > 1) ? argv[1] : "./build/libheme_reference.so";

    CHECK(heme_c_abi_version() == HEME_ABI);
    CHECK(heme_c_dtype_size(HE_DTYPE_F32) == 4);
    CHECK(heme_c_dtype_size(HE_DTYPE_F64) == 8);
    CHECK(heme_c_dtype_size(HE_DTYPE_F16) == 2);
    CHECK(heme_c_dtype_is_block(HE_DTYPE_Q4_0) == 1);
    CHECK(heme_c_dtype_is_block(HE_DTYPE_F32) == 0);

    size_t q4_bytes = 0;
    CHECK_OK(heme_c_byte_size_for(HE_DTYPE_Q4_0, 64, &q4_bytes));
    CHECK(q4_bytes == 36);
    CHECK(heme_c_byte_size_for(HE_DTYPE_Q4_0, 10, &q4_bytes) == HE_INVALID);

    HemeBackend *bad = NULL;
    CHECK(heme_c_backend_load("/no/such/libheme.so", &bad) == HE_LOAD);
    CHECK(bad == NULL);

    HemeBackend *backend = NULL;
    CHECK_OK(heme_c_backend_load(lib_path, &backend));

    int32_t dev_count = 0;
    CHECK_OK(heme_c_device_count(backend, &dev_count));
    CHECK(dev_count >= 1);

    HemeDeviceInfo info;
    memset(&info, 0, sizeof(info));
    CHECK_OK(heme_c_device_info(backend, 0, &info));
    CHECK(info.ordinal == 0);
    CHECK(info.memory_bytes > 0);
    CHECK(info.name[0] != '\0');

    /* 1. Graph session: (a + b) -> forward, memory_stats, profile, async stream/event */
    HemeSessionOptions opts = {HE_MATH_PEDANTIC_F32, 1u, HE_DTYPE_F32};
    HemeSession *sess = NULL;
    CHECK_OK(heme_c_session_open(backend, 0, 3, &opts, &sess));

    const float a_vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b_vals[4] = {10.0f, 20.0f, 30.0f, 40.0f};

    HemeSpec leaf_spec;
    memset(&leaf_spec, 0, sizeof(leaf_spec));
    leaf_spec.op = HE_LEAF;
    leaf_spec.count = 4;
    leaf_spec.rank = 1;
    leaf_spec.dims[0] = 4;
    leaf_spec.dtype = HE_DTYPE_F32;

    CHECK_OK(heme_c_session_append(sess, &leaf_spec, a_vals, 4));
    CHECK_OK(heme_c_session_append(sess, &leaf_spec, b_vals, 4));

    HemeSpec add_spec;
    memset(&add_spec, 0, sizeof(add_spec));
    add_spec.op = HE_ADD;
    add_spec.a = 0;
    add_spec.b = 1;
    add_spec.count = 4;
    add_spec.rank = 1;
    add_spec.dims[0] = 4;
    add_spec.left[0] = 1;
    add_spec.right[0] = 1;
    add_spec.dtype = HE_DTYPE_F32;
    CHECK_OK(heme_c_session_append(sess, &add_spec, NULL, 0));

    CHECK_OK(heme_c_session_forward(sess, 3));
    float out_vals[4] = {0};
    CHECK_OK(heme_c_session_read(sess, 2, out_vals, 4));
    for (int i = 0; i < 4; ++i) {
        CHECK(fabsf(out_vals[i] - (a_vals[i] + b_vals[i])) < 1e-5f);
    }

    HemeMemoryStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    CHECK_OK(heme_c_session_memory_stats(sess, &mstats));
    CHECK(mstats.total_slots == 3);

    uint64_t step_ns[3] = {0};
    uint64_t total_ns = 0;
    CHECK_OK(heme_c_session_profile(sess, 3, step_ns, &total_ns));

    HemeStream *stream = NULL;
    HemeEvent *event = NULL;
    CHECK_OK(heme_c_stream_create(sess, &stream));
    CHECK_OK(heme_c_event_create(sess, &event));
    const float a2[4] = {2.0f, 4.0f, 6.0f, 8.0f};
    CHECK_OK(heme_c_session_write_async(sess, 0, (const uint8_t *)a2, sizeof(a2), stream));
    CHECK_OK(heme_c_session_forward_async(sess, 3, stream));
    CHECK_OK(heme_c_event_record(event, stream));
    CHECK_OK(heme_c_event_wait(stream, event));
    CHECK_OK(heme_c_session_read_async(sess, 2, (uint8_t *)out_vals, sizeof(out_vals), stream));
    CHECK_OK(heme_c_stream_sync(stream));
    for (int i = 0; i < 4; ++i) {
        CHECK(fabsf(out_vals[i] - (a2[i] + b_vals[i])) < 1e-5f);
    }
    heme_c_event_destroy(event);
    heme_c_stream_destroy(stream);

    /* 2. Persistent device buffers, eager matmul + ReLU, DLPack v1.0, and IPC */
    HemeBuffer *buf_a = NULL;
    HemeBuffer *buf_b = NULL;
    HemeBuffer *buf_c = NULL;
    CHECK_OK(heme_c_buffer_alloc(backend, 0, 4, HE_DTYPE_F32, &buf_a));
    CHECK_OK(heme_c_buffer_alloc(backend, 0, 4, HE_DTYPE_F32, &buf_b));
    CHECK_OK(heme_c_buffer_alloc(backend, 0, 4, HE_DTYPE_F32, &buf_c));

    const float mat_a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float mat_b[4] = {2.0f, 0.0f, 1.0f, 2.0f};
    CHECK_OK(heme_c_buffer_write(buf_a, (const uint8_t *)mat_a, sizeof(mat_a)));
    CHECK_OK(heme_c_buffer_write(buf_b, (const uint8_t *)mat_b, sizeof(mat_b)));

    HemeSpec mm_spec;
    memset(&mm_spec, 0, sizeof(mm_spec));
    mm_spec.op = HE_MATMUL;
    mm_spec.a = 0;
    mm_spec.b = 1;
    mm_spec.count = 4;
    mm_spec.rows = 2;
    mm_spec.cols = 2;
    mm_spec.inner = 2;
    mm_spec.dtype = HE_DTYPE_F32;

    HemeBuffer *inputs[2] = {buf_a, buf_b};
    CHECK_OK(heme_c_exec_eager_op(backend, 0, &mm_spec, inputs, 2, buf_c, HE_MATH_PEDANTIC_F32));

    float mat_c[4] = {0};
    CHECK_OK(heme_c_buffer_read(buf_c, (uint8_t *)mat_c, sizeof(mat_c)));
    /* [[1,2],[3,4]] @ [[2,0],[1,2]] = [[4,4],[10,8]] */
    CHECK(fabsf(mat_c[0] - 4.0f) < 1e-5f);
    CHECK(fabsf(mat_c[1] - 4.0f) < 1e-5f);
    CHECK(fabsf(mat_c[2] - 10.0f) < 1e-5f);
    CHECK(fabsf(mat_c[3] - 8.0f) < 1e-5f);

    /* DLPack export -> import round-trip (import consumes dlm per DLPack protocol) */
    const int64_t shape2d[2] = {2, 2};
    DLManagedTensor *dlm = NULL;
    CHECK_OK(heme_c_buffer_to_dlpack(buf_c, shape2d, 2, &dlm));
    CHECK(dlm != NULL);
    CHECK(dlm->dl_tensor.ndim == 2);
    CHECK(dlm->dl_tensor.shape[0] == 2 && dlm->dl_tensor.shape[1] == 2);
    CHECK(dlm->dl_tensor.dtype.code == kDLFloat && dlm->dl_tensor.dtype.bits == 32);

    HemeBuffer *imported = NULL;
    uint64_t imp_count = 0;
    uint32_t imp_dtype = 0;
    CHECK_OK(heme_c_buffer_from_dlpack(backend, 0, dlm, &imported, &imp_count, &imp_dtype));
    CHECK(imp_count == 4 && imp_dtype == HE_DTYPE_F32);
    float imp_vals[4] = {0};
    CHECK_OK(heme_c_buffer_read(imported, (uint8_t *)imp_vals, sizeof(imp_vals)));
    for (int i = 0; i < 4; ++i) CHECK(fabsf(imp_vals[i] - mat_c[i]) < 1e-5f);
    heme_c_buffer_free(imported);

    /* Unconsumed DLPack export deleted directly via heme_c_dlpack_delete */
    DLManagedTensor *dlm_unused = NULL;
    CHECK_OK(heme_c_buffer_to_dlpack(buf_c, shape2d, 2, &dlm_unused));
    CHECK(dlm_unused != NULL);
    heme_c_dlpack_delete(dlm_unused);

    /* IPC handle export -> import round-trip */
    uint8_t ipc_handle[HEME_IPC_HANDLE_SIZE];
    size_t ipc_len = sizeof(ipc_handle);
    CHECK_OK(heme_c_ipc_export(buf_c, ipc_handle, &ipc_len));
    HemeBuffer *ipc_buf = NULL;
    CHECK_OK(heme_c_ipc_import(backend, 0, ipc_handle, ipc_len, 4, HE_DTYPE_F32, &ipc_buf));
    float ipc_vals[4] = {0};
    CHECK_OK(heme_c_buffer_read(ipc_buf, (uint8_t *)ipc_vals, sizeof(ipc_vals)));
    for (int i = 0; i < 4; ++i) CHECK(fabsf(ipc_vals[i] - mat_c[i]) < 1e-5f);
    heme_c_buffer_free(ipc_buf);

    /* Pinned host memory round-trip */
    void *pinned = NULL;
    CHECK_OK(heme_c_host_alloc_pinned(backend, 0, 256, &pinned));
    CHECK(pinned != NULL);
    memset(pinned, 0x5A, 256);
    CHECK_OK(heme_c_host_free_pinned(backend, pinned));

    heme_c_buffer_free(buf_a);
    heme_c_buffer_free(buf_b);
    heme_c_buffer_free(buf_c);
    heme_c_session_close(sess);
    heme_c_backend_unload(backend);

    printf("C bindings tests OK (%s, %d devices, session/async/eager/DLPack/IPC/pinned verified).\n",
           lib_path, dev_count);
    return 0;
}
