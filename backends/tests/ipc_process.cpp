// Cross-process tests for shared device buffers (`ipc_export_handle` / `ipc_import_handle`)
// and the POSIX shared-memory region behind them (`backends/common/shm_region.hpp`).
//
//   ipc-process-test                    checks ShmRegion only
//   ipc-process-test <backend library>  also shares buffers of that backend with a second process
//
// The second process is this program started again rather than forked, because GPU
// frameworks do not support use after fork.
#include "../common/shm_region.hpp"
#include "test_v4_helpers.hpp"

#include <spawn.h>
#include <string>
#include <sys/wait.h>

extern char **environ;

namespace {

using heme::ShmRegion;
using heme_test::close_lib;
using heme_test::load_api;

const char *self_path = nullptr;

int run_child(std::vector<std::string> args) {
    args.insert(args.begin(), self_path);
    std::vector<char *> argv;
    for (auto &a : args) argv.push_back(&a[0]);
    argv.push_back(nullptr);
    pid_t pid = 0;
    assert(posix_spawn(&pid, self_path, nullptr, nullptr, argv.data(), environ) == 0);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

bool shm_exists(const std::string &name) {
    const int fd = shm_open(name.c_str(), O_RDWR, 0);
    if (fd >= 0) close(fd);
    return fd >= 0;
}

float pattern(size_t i, float base) { return base + static_cast<float>(i % 4099u); }

// --- ShmRegion ---

void test_region() {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    assert(ShmRegion::create(0) == nullptr);
    assert(ShmRegion::create(SIZE_MAX) == nullptr);

    auto region = ShmRegion::create(page + 1);
    assert(region && region->size() == 2 * page);
    assert(reinterpret_cast<uintptr_t>(region->data()) % page == 0);
    const std::string name = region->name();
    assert(name.size() < ShmRegion::kNameBytes);
    assert(ShmRegion::create(1)->name() != name);

    // Only the owner may open it.
    const int fd = shm_open(name.c_str(), O_RDWR, 0);
    struct stat st {};
    assert(fd >= 0 && fstat(fd, &st) == 0);
    close(fd);
    assert((st.st_mode & 0777) == 0600 && st.st_uid == geteuid());

    // Untrusted names and sizes.
    assert(ShmRegion::open(name.c_str(), 2 * page) != nullptr);
    assert(ShmRegion::open(name.c_str(), 2 * page + 1) == nullptr);
    assert(ShmRegion::open(name.c_str(), 0) == nullptr);
    assert(ShmRegion::open(nullptr, 1) == nullptr);
    assert(ShmRegion::open("", 1) == nullptr);
    assert(ShmRegion::open("/other", 1) == nullptr);
    assert(ShmRegion::open((name + "0").c_str(), 1) == nullptr);
    const std::string unterminated(ShmRegion::kNameBytes, 'a');
    assert(ShmRegion::open(unterminated.c_str(), 1) == nullptr);
    std::string wrong = name;
    wrong.back() = wrong.back() == '0' ? '1' : '0';
    assert(ShmRegion::open(wrong.c_str(), 1) == nullptr);

    // Another process sees our writes, and we see its writes.
    auto *bytes = static_cast<uint8_t *>(region->data());
    bytes[0] = 7;
    bytes[2 * page - 1] = 9;
    assert(run_child({"--child-region", name, std::to_string(2 * page)}) == 0);
    assert(bytes[0] == 70 && bytes[2 * page - 1] == 90);
    assert(shm_exists(name)); // an importer must not remove the owner's name

    // Existing mappings outlive the owner, but the name does not.
    auto other = ShmRegion::open(name.c_str(), 2 * page);
    region.reset();
    assert(!shm_exists(name));
    assert(static_cast<uint8_t *>(other->data())[0] == 70);

    // Revoking removes the name at once and leaves the mapping usable.
    auto revoked = ShmRegion::create(1);
    auto importer = ShmRegion::open(revoked->name().c_str(), 1);
    importer->revoke();
    assert(importer->reachable()); // only the creator can revoke
    revoked->revoke();
    assert(!importer->reachable() && !shm_exists(revoked->name()));
    static_cast<uint8_t *>(revoked->data())[0] = 5;
    assert(static_cast<uint8_t *>(importer->data())[0] == 5);

    // A process that exits without freeing its region still removes the name.
    char path[] = "/tmp/heme_ipc_name_XXXXXX";
    const int out = mkstemp(path);
    assert(out >= 0);
    assert(run_child({"--child-leak", path}) == 0);
    char leaked[ShmRegion::kNameBytes]{};
    assert(read(out, leaked, sizeof(leaked) - 1) > 0);
    close(out);
    unlink(path);
    assert(leaked[0] == '/' && !shm_exists(leaked));

    // A forked child that exits must leave its parent's name in place.
    auto kept = ShmRegion::create(1);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) std::exit(0);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(shm_exists(kept->name()));
}

int child_region(const char *name, size_t bytes) {
    auto region = ShmRegion::open(name, bytes);
    if (!region) return 2;
    auto *p = static_cast<uint8_t *>(region->data());
    if (p[0] != 7 || p[bytes - 1] != 9) return 3;
    p[0] = 70;
    p[bytes - 1] = 90;
    return 0;
}

int child_leak(const char *path) {
    static std::shared_ptr<ShmRegion> *leaked = new std::shared_ptr<ShmRegion>(ShmRegion::create(1));
    const int fd = ::open(path, O_WRONLY);
    const std::string &name = (*leaked)->name();
    return write(fd, name.data(), name.size()) == static_cast<ssize_t>(name.size()) ? 0 : 2;
}

// --- Backend buffers ---

std::string to_hex(const uint8_t *data, size_t len) {
    std::string out;
    for (size_t i = 0; i < len; ++i) {
        char text[3];
        std::snprintf(text, sizeof(text), "%02x", data[i]);
        out += text;
    }
    return out;
}

std::vector<uint8_t> from_hex(const std::string &hex) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

void *alloc_f32(const HemeApi *api, size_t count) {
    void *buf = nullptr;
    assert(api->buf_alloc(0, count, HE_DTYPE_F32, &buf) == HE_OK && buf != nullptr);
    return buf;
}

void write_pattern(const HemeApi *api, void *buf, size_t count, float base) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) v[i] = pattern(i, base);
    assert(api->buf_write(buf, reinterpret_cast<const uint8_t *>(v.data()), count * sizeof(float)) == HE_OK);
}

bool has_pattern(const HemeApi *api, void *buf, size_t count, float base, float sign) {
    std::vector<float> v(count);
    assert(api->buf_read(buf, reinterpret_cast<uint8_t *>(v.data()), count * sizeof(float)) == HE_OK);
    for (size_t i = 0; i < count; ++i) {
        if (v[i] != sign * pattern(i, base)) {
            std::fprintf(stderr, "element %zu of %zu: got %g, expected %g\n", i, count,
                         static_cast<double>(v[i]), static_cast<double>(sign * pattern(i, base)));
            return false;
        }
    }
    return true;
}

// Runs `out = -in` on the device, so the device itself touches the shared memory.
bool negate(const HemeApi *api, void *in, void *out, size_t count) {
    HemeSpec spec{};
    spec.op = HE_NEG;
    spec.count = count;
    void *inputs[1] = {in};
    return api->exec_eager_op(0, &spec, inputs, 1, out, HE_MATH_PEDANTIC_F32) == HE_OK;
}

// What the second process can check:
//   copy    the CPU backend gives other processes a copy taken at the first export
//   host    memory is shared live, but the device cannot run work on this machine
//   device  memory is shared live, and the device reads and writes it too
enum class Sharing { copy, host, device };

const char *const kSharingNames[] = {"copy", "host", "device"};

// Virtual machines can expose a GPU that cannot run commands. Try one on ordinary buffers first.
bool device_runs_work(const HemeApi *api) {
    void *in = alloc_f32(api, 64), *out = alloc_f32(api, 64);
    write_pattern(api, in, 64, 1.0f);
    const bool ok = negate(api, in, out, 64) && has_pattern(api, out, 64, 1.0f, -1.0f);
    api->buf_free(in);
    api->buf_free(out);
    return ok;
}

void test_backend(const HemeApi *api, const char *lib, Sharing sharing) {
    const bool live = sharing != Sharing::copy;
    for (const size_t count : {size_t{1}, size_t{5}, size_t{4096}, size_t{4097}, size_t{1048579}}) {
        void *buf = alloc_f32(api, count);
        write_pattern(api, buf, count, 1.0f);
        uint8_t handle[HEME_IPC_HANDLE_SIZE]{};
        size_t len = sizeof(handle);
        assert(api->ipc_export_handle(buf, handle, &len) == HE_OK && len == HEME_IPC_HANDLE_SIZE);
        assert(has_pattern(api, buf, count, 1.0f, 1.0f)); // exporting keeps the contents

        uint8_t again[HEME_IPC_HANDLE_SIZE]{};
        size_t again_len = sizeof(again);
        assert(api->ipc_export_handle(buf, again, &again_len) == HE_OK);
        assert(std::memcmp(handle, again, sizeof(handle)) == 0);

        const std::string hex = to_hex(handle, len), n = std::to_string(count);
        assert(run_child({"--child-backend", lib, hex, n, kSharingNames[static_cast<int>(sharing)]}) == 0);
        if (live) {
            assert(has_pattern(api, buf, count, 100.0f, -1.0f)); // written by the second process
            if (sharing == Sharing::device) {
                void *out = alloc_f32(api, count);
                assert(negate(api, buf, out, count));
                assert(has_pattern(api, out, count, 100.0f, 1.0f)); // read by our device
                api->buf_free(out);
            }

            void *too_big = nullptr;
            assert(api->ipc_import_handle(0, handle, len, count + 1, HE_DTYPE_F32, &too_big) == HE_INVALID);
        }
        void *bad = nullptr;
        uint8_t forged[HEME_IPC_HANDLE_SIZE];
        std::memcpy(forged, handle, sizeof(forged));
        forged[0] ^= 1u;
        assert(api->ipc_import_handle(0, forged, len, count, HE_DTYPE_F32, &bad) == HE_INVALID);
        assert(api->ipc_import_handle(0, handle, len - 1, count, HE_DTYPE_F32, &bad) == HE_INVALID);

        api->buf_free(buf);
        assert(run_child({"--child-gone", lib, hex, n}) == 0);
    }
}

// A session or DLPack capsule that uses a buffer must still share its memory after an export.
// A backend that would have to move the buffer may refuse instead.
void test_export_in_use(const HemeApi *api) {
    const auto exported = [&](void *buf) {
        uint8_t handle[HEME_IPC_HANDLE_SIZE]{};
        size_t len = sizeof(handle);
        const int rc = api->ipc_export_handle(buf, handle, &len);
        assert(rc == HE_OK || rc == HE_UNSUPPORTED);
        return rc == HE_OK;
    };
    void *early = alloc_f32(api, 4), *late = alloc_f32(api, 4), *capsule = nullptr, *imported = nullptr;
    const int64_t shape[1] = {4};
    uint64_t count = 0;
    uint32_t dtype = 0;
    assert(api->dlpack_export(early, shape, 1, &capsule) == HE_OK);
    (void)exported(early);
    write_pattern(api, early, 4, 10.0f);
    assert(api->dlpack_import(0, capsule, &imported, &count, &dtype) == HE_OK);
    assert(has_pattern(api, imported, 4, 10.0f, 1.0f));
    api->buf_free(imported);
    assert(exported(early)); // the capsule is gone

    for (void *buf : {early, late}) {
        HemeSpec leaf{};
        leaf.op = HE_LEAF;
        leaf.count = 4;
        float v[4]{};
        void *session = nullptr;
        assert(api->open(0, 1, &session) == HE_OK && api->append(session, &leaf, v, 4) == HE_OK);
        assert(api->slot_alias_buf(session, 0, buf) == HE_OK);
        assert(exported(buf) || buf == late); // `early` has already moved
        write_pattern(api, buf, 4, 20.0f);
        assert(api->read(session, 0, v, 4) == HE_OK && v[0] == 20.0f && v[3] == 23.0f);
        api->close(session);
        api->buf_free(buf);
    }
}

// Another import of the same memory may have another address. An eager operation must still see that it writes to its input.
bool transposes_into_second_import(const HemeApi *api, const std::vector<uint8_t> &handle, void *buf) {
    constexpr size_t N = 64, NN = N * N;
    HemeSpec spec{};
    spec.op = HE_GATHER;
    spec.count = NN;
    spec.rank = 2;
    spec.dims[0] = spec.dims[1] = spec.left[1] = N;
    spec.left[0] = 1;
    void *second = nullptr, *out = alloc_f32(api, NN);
    assert(api->ipc_import_handle(0, handle.data(), handle.size(), NN, HE_DTYPE_F32, &second) == HE_OK);
    std::vector<float> want(NN), got(NN);
    assert(api->exec_eager_op(0, &spec, &buf, 1, out, 0) == HE_OK);
    assert(api->exec_eager_op(0, &spec, &buf, 1, second, 0) == HE_OK);
    assert(api->buf_read(out, reinterpret_cast<uint8_t *>(want.data()), NN * sizeof(float)) == HE_OK);
    assert(api->buf_read(second, reinterpret_cast<uint8_t *>(got.data()), NN * sizeof(float)) == HE_OK);
    api->buf_free(second);
    api->buf_free(out);
    write_pattern(api, buf, NN, 1.0f);
    return got == want;
}

int child_backend(const char *lib, const std::string &hex, size_t count, const std::string &sharing) {
    void *handle_lib = nullptr;
    const HemeApi *api = load_api(lib, handle_lib);
    const std::vector<uint8_t> handle = from_hex(hex);
    // An export of our own must not be taken for the parent's.
    void *buf = nullptr, *own = alloc_f32(api, count);
    uint8_t own_handle[HEME_IPC_HANDLE_SIZE]{};
    size_t own_len = sizeof(own_handle);
    if (api->ipc_export_handle(own, own_handle, &own_len) != HE_OK) return 9;
    if (api->ipc_import_handle(0, handle.data(), handle.size(), count, HE_DTYPE_F32, &buf) != HE_OK) return 2;
    if (!has_pattern(api, buf, count, 1.0f, 1.0f)) return 3;
    if (sharing != "host" && count == 4096 && !transposes_into_second_import(api, handle, buf)) return 8;
    if (sharing == "host") {
        std::vector<float> v(count);
        for (size_t i = 0; i < count; ++i) v[i] = -pattern(i, 100.0f);
        if (api->buf_write(buf, reinterpret_cast<const uint8_t *>(v.data()), count * sizeof(float)) != HE_OK) return 5;
    }
    if (sharing == "device") {
        void *in = alloc_f32(api, count);
        if (!negate(api, buf, in, count)) return 6;
        if (!has_pattern(api, in, count, 1.0f, -1.0f)) return 4; // our device read the parent's data
        write_pattern(api, in, count, 100.0f);
        if (!negate(api, in, buf, count)) return 7; // our device writes into the parent's buffer
        api->buf_free(in);
    }
    api->buf_free(own);
    api->buf_free(buf);
    return 0;
}

int child_gone(const char *lib, const std::string &hex, size_t count) {
    void *handle_lib = nullptr;
    const HemeApi *api = load_api(lib, handle_lib);
    const std::vector<uint8_t> handle = from_hex(hex);
    void *buf = nullptr;
    return api->ipc_import_handle(0, handle.data(), handle.size(), count, HE_DTYPE_F32, &buf) == HE_INVALID ? 0 : 2;
}

} // namespace

int main(int argc, char **argv) {
    self_path = argv[0];
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--child-region") return child_region(argv[2], std::stoul(argv[3]));
    if (mode == "--child-leak") return child_leak(argv[2]);
    if (mode == "--child-backend") {
        return child_backend(argv[2], argv[3], std::stoul(argv[4]), argv[5]);
    }
    if (mode == "--child-gone") return child_gone(argv[2], argv[3], std::stoul(argv[4]));

    test_region();
    std::puts("OK: shared-memory region (size, permissions, untrusted names, two processes, cleanup)");
    if (argc < 2) return 0;

    void *lib = nullptr;
    const HemeApi *api = load_api(argv[1], lib);
    int32_t devices = 0;
    if (api->device_count(&devices) != HE_OK || devices < 1) {
        std::printf("SKIP: %s has no device on this machine\n", argv[1]);
        return 0;
    }
    HemeDeviceInfo info{};
    assert(api->device_info(0, &info) == HE_OK);
    Sharing sharing = Sharing::copy;
    if (info.kind == HE_KIND_METAL) sharing = device_runs_work(api) ? Sharing::device : Sharing::host;
    if (sharing == Sharing::host) std::printf("SKIP: %s cannot run work here; testing memory only\n", info.name);
    test_backend(api, argv[1], sharing);
    test_export_in_use(api);
    std::printf("OK: buffers shared between two processes on %s (%s)\n", info.name,
                kSharingNames[static_cast<int>(sharing)]);
    close_lib(lib);
    return 0;
}
