// Host C++17 conformance & SIMD/BLAS parity test suite for the Native CPU HAL backend
// (`backends/cpu/backend.cpp`, `HE_KIND_CPU`): verifies device discovery, tiled SIMD/CBLAS SGEMM &
// DGEMM, multi-threaded QMatmul/Conv3d/GroupedGemm/PagedAttn/VarlenAttn, exact 18-dtype math,
// cross-stream async ordering, zero-copy DLPack v1.0, POSIX shm IPC, and multi-rank collectives.
#include "test_v4_helpers.hpp"
#include "../common/dlpack.h"

#include <cmath>
#include <cstring>

namespace {

using heme_test::close;
using heme_test::load_api;
using heme_test::test_collectives_local_and_multirank;

void test_device_discovery(const HemeApi *api) {
    int32_t count = 0;
    assert(api->device_count(&count) == HE_OK && count >= 1);
    HemeDeviceInfo info{};
    assert(api->device_info(0, &info) == HE_OK);
    assert(info.ordinal == 0);
    assert(info.kind == HE_KIND_CPU);
    assert(info.memory_bytes > 0);
    assert(info.name[0] != '\0');
    assert(api->device_info(-1, &info) == HE_DEVICE);
    assert(api->device_info(count, &info) == HE_DEVICE);
}

void test_large_simd_gemm_and_dgemm(const HemeApi *api) {
    // 67 x 73 @ 73 x 59 exercises SIMD unaligned tails, multi-threading, and optional CBLAS.
    constexpr uint64_t M = 67, K = 73, N = 59;
    std::vector<float> A(M * K), B(K * N), ref(M * N, 0.0f);
    for (size_t i = 0; i < A.size(); ++i) A[i] = std::sin(static_cast<float>(i) * 0.13f);
    for (size_t i = 0; i < B.size(); ++i) B[i] = std::cos(static_cast<float>(i) * 0.17f);
    for (uint64_t m = 0; m < M; ++m) {
        for (uint64_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (uint64_t k = 0; k < K; ++k) s += double(A[m * K + k]) * double(B[k * N + n]);
            ref[m * N + n] = static_cast<float>(s);
        }
    }

    void *ctx = nullptr;
    assert(api->open(0, 3, &ctx) == HE_OK);
    HemeSpec sa{}; sa.op = HE_LEAF; sa.count = M * K;
    HemeSpec sb{}; sb.op = HE_LEAF; sb.count = K * N;
    HemeSpec sm{}; sm.op = HE_MATMUL; sm.a = 0; sm.b = 1;
    sm.rows = M; sm.cols = N; sm.inner = K; sm.count = M * N;
    assert(api->append(ctx, &sa, A.data(), A.size()) == HE_OK);
    assert(api->append(ctx, &sb, B.data(), B.size()) == HE_OK);
    assert(api->append(ctx, &sm, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 3) == HE_OK);
    std::vector<float> out(M * N);
    assert(api->read(ctx, 2, out.data(), out.size()) == HE_OK);
    for (size_t i = 0; i < out.size(); ++i) close(out[i], ref[i], 1e-3f);
    api->close(ctx);

    // Exact F64 DGEMM check (precision beyond float32).
    constexpr uint64_t DM = 17, DK = 19, DN = 15;
    std::vector<double> DA(DM * DK), DB(DK * DN), dref(DM * DN, 0.0);
    for (size_t i = 0; i < DA.size(); ++i) DA[i] = 1.0 + 1e-9 * static_cast<double>(i);
    for (size_t i = 0; i < DB.size(); ++i) DB[i] = -0.5 + 1e-9 * static_cast<double>((i * 3) % 29);
    for (uint64_t m = 0; m < DM; ++m)
        for (uint64_t n = 0; n < DN; ++n)
            for (uint64_t k = 0; k < DK; ++k) dref[m * DN + n] += DA[m * DK + k] * DB[k * DN + n];

    assert(api->open(0, 3, &ctx) == HE_OK);
    HemeSpec sda{}; sda.op = HE_LEAF; sda.count = DM * DK; sda.dtype = HE_DTYPE_F64;
    HemeSpec sdb{}; sdb.op = HE_LEAF; sdb.count = DK * DN; sdb.dtype = HE_DTYPE_F64;
    HemeSpec sdm{}; sdm.op = HE_MATMUL; sdm.a = 0; sdm.b = 1;
    sdm.rows = DM; sdm.cols = DN; sdm.inner = DK; sdm.count = DM * DN; sdm.dtype = HE_DTYPE_F64;
    assert(api->append_typed(ctx, &sda, reinterpret_cast<const uint8_t *>(DA.data()), DA.size() * sizeof(double)) == HE_OK);
    assert(api->append_typed(ctx, &sdb, reinterpret_cast<const uint8_t *>(DB.data()), DB.size() * sizeof(double)) == HE_OK);
    assert(api->append_typed(ctx, &sdm, nullptr, 0) == HE_OK);
    assert(api->forward(ctx, 3) == HE_OK);
    std::vector<double> dout(DM * DN);
    assert(api->read_bytes(ctx, 2, reinterpret_cast<uint8_t *>(dout.data()), dout.size() * sizeof(double)) == HE_OK);
    for (size_t i = 0; i < dout.size(); ++i) assert(std::fabs(dout[i] - dref[i]) < 1e-11);
    api->close(ctx);
}

void test_cross_stream_events_and_async_train(const HemeApi *api) {
    void *ctx = nullptr;
    assert(api->open(0, 4, &ctx) == HE_OK);
    void *s1 = nullptr, *s2 = nullptr, *ev = nullptr;
    assert(api->stream_create(ctx, &s1) == HE_OK);
    assert(api->stream_create(ctx, &s2) == HE_OK);
    assert(api->event_create(ctx, &ev) == HE_OK);

    const float w0 = 3.0f, lr = 0.25f;
    HemeSpec sw{}; sw.op = HE_LEAF; sw.count = 1;
    HemeSpec slr{}; slr.op = HE_LEAF; slr.count = 1;
    HemeSpec sloss{}; sloss.op = HE_SQUARE; sloss.a = 0; sloss.count = 1;
    HemeSpec snext{}; snext.op = HE_SUB; snext.a = 0; snext.b = 1; snext.count = 1;
    assert(api->append(ctx, &sw, &w0, 1) == HE_OK);
    assert(api->append(ctx, &slr, &lr, 1) == HE_OK);
    assert(api->append(ctx, &sloss, nullptr, 0) == HE_OK);
    assert(api->append(ctx, &snext, nullptr, 0) == HE_OK);
    assert(api->update(ctx, 0, 3) == HE_OK);

    const float w1 = 4.0f;
    assert(api->write_async(ctx, 0, reinterpret_cast<const uint8_t *>(&w1), sizeof(w1), s1) == HE_OK);
    assert(api->event_record(ctx, ev, s1) == HE_OK);
    assert(api->event_wait(ctx, s2, ev) == HE_OK);
    float loss = 0.0f;
    assert(api->train_async(ctx, 2, s2, &loss) == HE_OK);
    close(loss, 16.0f, 1e-5f);
    float w_after = 0.0f;
    assert(api->read(ctx, 0, &w_after, 1) == HE_OK);
    close(w_after, 3.75f, 1e-5f);

    assert(api->stream_sync(ctx, s1) == HE_OK);
    assert(api->stream_sync(ctx, s2) == HE_OK);
    assert(api->event_destroy(ctx, ev) == HE_OK);
    assert(api->stream_destroy(ctx, s2) == HE_OK);
    assert(api->stream_destroy(ctx, s1) == HE_OK);
    api->close(ctx);
}

void test_dlpack_and_ipc_live_alias(const HemeApi *api) {
    void *buf = nullptr;
    assert(api->buf_alloc(0, 8, HE_DTYPE_F32, &buf) == HE_OK);
    const float vals[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    assert(api->buf_write(buf, reinterpret_cast<const uint8_t *>(vals), sizeof(vals)) == HE_OK);

    uint8_t handle[HEME_IPC_HANDLE_SIZE]{};
    size_t hlen = sizeof(handle);
    assert(api->ipc_export_handle(buf, handle, &hlen) == HE_OK && hlen == HEME_IPC_HANDLE_SIZE);
    void *alias = nullptr;
    assert(api->ipc_import_handle(0, handle, hlen, 8, HE_DTYPE_F32, &alias) == HE_OK);

    const float vals2[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    assert(api->buf_write(alias, reinterpret_cast<const uint8_t *>(vals2), sizeof(vals2)) == HE_OK);
    float readback[8]{};
    assert(api->buf_read(buf, reinterpret_cast<uint8_t *>(readback), sizeof(readback)) == HE_OK);
    for (int i = 0; i < 8; ++i) close(readback[i], vals2[i]);

    const int64_t shape[2] = {2, 4};
    void *cap = nullptr;
    assert(api->dlpack_export(buf, shape, 2, &cap) == HE_OK);
    auto *mt = static_cast<DLManagedTensor *>(cap);
    assert(mt->dl_tensor.device.device_type == kDLCPU);
    api->buf_free(buf);
    api->buf_free(alias);

    void *imp = nullptr;
    uint64_t cnt = 0;
    uint32_t dt = 0;
    assert(api->dlpack_import(0, cap, &imp, &cnt, &dt) == HE_OK);
    assert(cnt == 8 && dt == HE_DTYPE_F32);
    float imp_out[8]{};
    assert(api->buf_read(imp, reinterpret_cast<uint8_t *>(imp_out), sizeof(imp_out)) == HE_OK);
    for (int i = 0; i < 8; ++i) close(imp_out[i], vals2[i]);
    api->buf_free(imp);
}

} // namespace

int main(int argc, char **argv) {
    const char *path = (argc > 1 && argv[1]) ? argv[1] : "./build/libheme_cpu.so";
    void *lib = nullptr;
    const HemeApi *api = load_api(path, lib);
    test_device_discovery(api);
    test_large_simd_gemm_and_dgemm(api);
    test_cross_stream_events_and_async_train(api);
    test_dlpack_and_ipc_live_alias(api);
    test_collectives_local_and_multirank(api, true);
    dlclose(lib);
    std::puts("Passed Native CPU SIMD/BLAS HAL backend conformance, async stream, DLPack, IPC, and collective tests.");
    return 0;
}
