/*
 * C++17 libFuzzer + standalone deterministic fuzz harness exercising Heme ABI v4.1
 * native backend robustness (`reference.cpp` or any dynamically loaded HAL library).
 *
 * Build with libFuzzer + ASan/UBSan:
 *   clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror \
 *     -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer \
 *     fuzz/fuzz_abi_v4.cpp -ldl -o build/fuzz-abi-v4-libfuzzer
 *   HEME_FUZZ_BACKEND=./build/libheme_reference.so ./build/fuzz-abi-v4-libfuzzer -runs=10000
 *
 * Build standalone deterministic runner (`make test-fuzz`):
 *   c++ -std=c++17 -O2 -Wall -Wextra -Werror -DHEME_FUZZ_STANDALONE \
 *     fuzz/fuzz_abi_v4.cpp -ldl -o build/fuzz-abi-v4
 *   ./build/fuzz-abi-v4 ./build/libheme_reference.so
 */
#include "../cuda/api.h"
#include "../backends/common/dlpack.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

const HemeApi *g_api = nullptr;

const HemeApi *load_fuzz_backend(const char *path) {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA(path);
    if (!lib) return nullptr;
    FARPROC sym = GetProcAddress(lib, "heme_backend_v1");
    if (!sym) return nullptr;
    HemeEntry entry = nullptr;
    std::memcpy(&entry, &sym, sizeof(entry));
    return entry ? entry() : nullptr;
#else
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return nullptr;
    void *sym = dlsym(lib, "heme_backend_v1");
    if (!sym) return nullptr;
    HemeEntry entry = nullptr;
    std::memcpy(&entry, &sym, sizeof(entry));
    return entry ? entry() : nullptr;
#endif
}

struct ByteReader {
    const uint8_t *data;
    size_t size;
    size_t pos;

    uint8_t u8() {
        if (pos >= size) return 0;
        return data[pos++];
    }

    uint32_t u32() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<uint32_t>(u8()) << (i * 8);
        }
        return v;
    }

    uint64_t u64() {
        uint64_t lo = u32();
        uint64_t hi = u32();
        return lo | (hi << 32);
    }
};

void fuzz_session_api(const HemeApi *api, ByteReader &r) {
    const int32_t device = static_cast<int32_t>(r.u8() % 8) - 2; // includes invalid negatives & OOB
    const size_t cap = static_cast<size_t>(r.u8() % 8);
    void *ctx = nullptr;
    if (api->open(device, cap, &ctx) != HE_OK || !ctx) {
        return;
    }

    HemeSessionOptions opts{};
    opts.math_mode = r.u8() % 8;
    opts.enable_buffer_pool = r.u8() & 1u;
    opts.storage_dtype = r.u8() % 20;
    (void)api->set_options(ctx, &opts);

    const size_t n_ops = static_cast<size_t>(r.u8() % 8);
    std::vector<float> fbuf;
    std::vector<uint8_t> bbuf;
    for (size_t i = 0; i < n_ops; ++i) {
        HemeSpec sp{};
        sp.op = r.u8() % 110;
        sp.a = r.u8() % 10;
        sp.b = r.u8() % 10;
        sp.c = r.u8() % 10;
        sp.count = r.u8() % 33;
        sp.rows = r.u8() % 9;
        sp.cols = r.u8() % 9;
        sp.inner = r.u8() % 9;
        sp.rank = r.u8() % 20; // intentionally exceeds HEME_RANK (16) sometimes
        sp.flags = r.u8();
        sp.dtype = r.u8() % 22;
        for (int d = 0; d < 4; ++d) {
            sp.dims[d] = r.u8() % 9;
            sp.left[d] = r.u8() % 9;
            sp.right[d] = r.u8() % 9;
        }
        if ((r.u8() & 1u) == 0) {
            const size_t init_n = (sp.op == HE_LEAF) ? static_cast<size_t>(sp.count) : static_cast<size_t>(r.u8() % 5);
            fbuf.assign(init_n, 0.25f);
            (void)api->append(ctx, &sp, init_n ? fbuf.data() : nullptr, init_n);
        } else {
            const size_t byte_n = static_cast<size_t>(r.u8() % 129);
            bbuf.assign(byte_n, static_cast<uint8_t>(r.u8()));
            (void)api->append_typed(ctx, &sp, byte_n ? bbuf.data() : nullptr, byte_n);
        }
    }

    (void)api->update(ctx, r.u8() % 8, r.u8() % 8);
    (void)api->forward(ctx, r.u8() % 10);

    float loss = 0.0f;
    (void)api->train(ctx, r.u8() % 8, &loss);

    HemeMemoryStats st{};
    (void)api->memory_stats(ctx, &st);

    uint64_t step_ns[10] = {0};
    uint64_t total_ns = 0;
    (void)api->profile(ctx, r.u8() % 10, step_ns, &total_ns);

    float rd[16] = {0};
    (void)api->read(ctx, r.u8() % 8, rd, r.u8() % 16);
    (void)api->write(ctx, r.u8() % 8, rd, r.u8() % 16);

    api->close(ctx);
}

void fuzz_buffers_eager_dlpack_ipc(const HemeApi *api, ByteReader &r) {
    if (!api->buf_alloc || !api->buf_free) return;
    const int32_t dev = static_cast<int32_t>(r.u8() % 5) - 1;
    const uint64_t count = static_cast<uint64_t>(r.u8() % 65);
    const uint32_t dtype = static_cast<uint32_t>(r.u8() % 22);

    void *b0 = nullptr;
    void *b1 = nullptr;
    void *bout = nullptr;
    if (api->buf_alloc(dev, count, dtype, &b0) == HE_OK && b0) {
        std::vector<uint8_t> tmp(static_cast<size_t>(r.u8() % 129), r.u8());
        (void)api->buf_write(b0, tmp.empty() ? nullptr : tmp.data(), tmp.size());
        (void)api->buf_read(b0, tmp.empty() ? nullptr : tmp.data(), tmp.size());

        if (api->buf_alloc(dev, count, dtype, &b1) == HE_OK && b1 &&
            api->buf_alloc(dev, count, dtype, &bout) == HE_OK && bout &&
            api->exec_eager_op) {
            HemeSpec sp{};
            sp.op = r.u8() % 105;
            sp.a = r.u8() % 3;
            sp.b = r.u8() % 3;
            sp.c = r.u8() % 3;
            sp.count = count;
            sp.rows = r.u8() % 9;
            sp.cols = r.u8() % 9;
            sp.inner = r.u8() % 9;
            sp.rank = r.u8() % 18;
            sp.flags = r.u8();
            sp.dtype = dtype;
            void *ins[3] = {b0, b1, b0};
            (void)api->exec_eager_op(dev, &sp, ins, r.u8() % 4, bout, r.u8() % 8);
        }

        // Fuzz DLPack export/import with arbitrary shapes and malformed descriptors.
        if (api->dlpack_export && api->dlpack_import) {
            int64_t shape[3] = {
                static_cast<int64_t>(r.u8() % 17) - 2,
                static_cast<int64_t>(r.u8() % 17) - 2,
                static_cast<int64_t>(r.u8() % 17) - 2,
            };
            int32_t ndim = static_cast<int32_t>(r.u8() % 5) - 1;
            void *dlm = nullptr;
            if (api->dlpack_export(b0, shape, ndim, &dlm) == HE_OK && dlm) {
                void *imp = nullptr;
                uint64_t ic = 0;
                uint32_t idt = 0;
                if (api->dlpack_import(dev, dlm, &imp, &ic, &idt) == HE_OK) {
                    if (imp) api->buf_free(imp);
                } else {
                    auto *mt = static_cast<DLManagedTensor *>(dlm);
                    if (mt->deleter) mt->deleter(mt);
                }
            }

            // Adversarial malformed DLManagedTensor probe (backing buffer sized for max valid shape+offset).
            DLManagedTensor bad{};
            uint8_t dummy[1024] = {0};
            int64_t bad_shape[2] = {static_cast<int64_t>(r.u8() % 8) - 2, static_cast<int64_t>(r.u8() % 8) - 2};
            int64_t bad_strides[2] = {static_cast<int64_t>(r.u8() % 9), static_cast<int64_t>(r.u8() % 9)};
            bad.dl_tensor.data = (r.u8() & 1u) ? static_cast<void *>(dummy) : nullptr;
            bad.dl_tensor.device.device_type = static_cast<DLDeviceType>(r.u8() % 16);
            bad.dl_tensor.device.device_id = static_cast<int32_t>(r.u8() % 4) - 1;
            bad.dl_tensor.ndim = static_cast<int32_t>(r.u8() % 4) - 1;
            bad.dl_tensor.dtype.code = r.u8() % 20;
            bad.dl_tensor.dtype.bits = r.u8();
            bad.dl_tensor.dtype.lanes = static_cast<uint16_t>(r.u8() % 4);
            bad.dl_tensor.shape = bad_shape;
            bad.dl_tensor.strides = (r.u8() & 1u) ? bad_strides : nullptr;
            bad.dl_tensor.byte_offset = r.u8() % 128;
            bad.deleter = nullptr;
            void *imp_bad = nullptr;
            uint64_t ic_bad = 0;
            uint32_t idt_bad = 0;
            if (api->dlpack_import(0, &bad, &imp_bad, &ic_bad, &idt_bad) == HE_OK && imp_bad) {
                api->buf_free(imp_bad);
            }
        }

        // Fuzz IPC export & malformed import handles.
        if (api->ipc_export_handle && api->ipc_import_handle) {
            uint8_t handle[HEME_IPC_HANDLE_SIZE] = {0};
            size_t hlen = sizeof(handle);
            if (api->ipc_export_handle(b0, handle, &hlen) == HE_OK) {
                if ((r.u8() & 1u) && hlen > 0) {
                    handle[r.u8() % hlen] ^= 0xFFu;
                }
                void *ib = nullptr;
                if (api->ipc_import_handle(dev, handle, hlen, count, dtype, &ib) == HE_OK && ib) {
                    api->buf_free(ib);
                }
            }
        }
    }
    if (bout) api->buf_free(bout);
    if (b1) api->buf_free(b1);
    if (b0) api->buf_free(b0);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!g_api) {
        const char *env = std::getenv("HEME_FUZZ_BACKEND");
        const char *path = (env && env[0]) ? env : "./build/libheme_reference.so";
        g_api = load_fuzz_backend(path);
        if (!g_api || g_api->abi != HEME_ABI) return 0;
    }
    ByteReader r{data, size, 0};
    const uint8_t mode = r.u8() % 3;
    if (mode == 0) {
        fuzz_session_api(g_api, r);
    } else if (mode == 1) {
        fuzz_buffers_eager_dlpack_ipc(g_api, r);
    } else {
        fuzz_session_api(g_api, r);
        fuzz_buffers_eager_dlpack_ipc(g_api, r);
    }
    return 0;
}

#ifdef HEME_FUZZ_STANDALONE
int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "./build/libheme_reference.so";
    g_api = load_fuzz_backend(path);
    if (!g_api || g_api->abi != HEME_ABI) {
        std::fprintf(stderr, "FAIL: could not load ABI v%d backend from %s\n", HEME_ABI, path);
        return 1;
    }

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    // Structured boundary cases + 2,500 deterministic PRNG-mutated ABI v4 fuzz inputs.
    const uint8_t empty[1] = {0};
    (void)LLVMFuzzerTestOneInput(empty, 0);
    (void)LLVMFuzzerTestOneInput(empty, 1);

    std::vector<uint8_t> buf;
    for (int iter = 0; iter < 2500; ++iter) {
        const size_t len = static_cast<size_t>(next_u64() % 256) + 1;
        buf.resize(len);
        for (size_t i = 0; i < len; ++i) {
            buf[i] = static_cast<uint8_t>(next_u64() & 0xFFu);
        }
        (void)LLVMFuzzerTestOneInput(buf.data(), buf.size());
    }

    std::printf("ABI v4 fuzz harness OK (%s, 2502 adversarial inputs, 0 crashes).\n", path);
    return 0;
}
#endif
