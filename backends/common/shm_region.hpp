// Page-aligned POSIX shared memory for cross-process buffer handles.
#ifndef HEME_SHM_REGION_HPP
#define HEME_SHM_REGION_HPP

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace heme {

// A shared mapping that is unmapped on destruction. The process that created
// the object also removes its name, so later opens fail while existing
// mappings stay valid. Names still in use at a normal exit are removed then; a
// process that is killed leaves its objects behind until the next reboot. The name is random and the object is readable and
// writable only by the creating user, so the name acts as the capability to
// open it and should be passed only to processes meant to share the memory.
class ShmRegion {
public:
    // macOS limits names to 31 characters (PSHMNAMLEN); 32 bytes hold one with its NUL.
    static constexpr size_t kNameBytes = 32;

    static std::shared_ptr<ShmRegion> create(size_t bytes) {
        const size_t len = page_round(bytes);
        if (len == 0) return nullptr;
        uint8_t random[12];
        if (getentropy(random, sizeof(random)) != 0) return nullptr;
        std::string name = kPrefix;
        for (const uint8_t byte : random) {
            name += "0123456789abcdef"[byte >> 4];
            name += "0123456789abcdef"[byte & 15u];
        }
        const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) return nullptr;
        void *ptr = MAP_FAILED;
        if (ftruncate(fd, static_cast<off_t>(len)) == 0) {
            ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        }
        close(fd);
        if (ptr == MAP_FAILED) {
            shm_unlink(name.c_str());
            return nullptr;
        }
        OwnedNames::instance().add(name);
        return std::shared_ptr<ShmRegion>(new ShmRegion(ptr, len, std::move(name), true));
    }

    // Opens a region made by `create` that holds at least `bytes` bytes. `name`
    // is untrusted: it must be NUL-terminated within kNameBytes and match the
    // format `create` produces.
    static std::shared_ptr<ShmRegion> open(const char *name, size_t bytes) {
        const size_t len = page_round(bytes);
        if (len == 0 || !valid_name(name)) return nullptr;
        const int fd = shm_open(name, O_RDWR, 0);
        if (fd < 0) return nullptr;
        struct stat st {};
        void *ptr = MAP_FAILED;
        // Touching pages past the end of the object would raise SIGBUS.
        if (fstat(fd, &st) == 0 && st.st_size >= 0 && static_cast<uint64_t>(st.st_size) >= len) {
            ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        }
        close(fd);
        if (ptr == MAP_FAILED) return nullptr;
        return std::shared_ptr<ShmRegion>(new ShmRegion(ptr, len, name, false));
    }

    ~ShmRegion() {
        revoke();
        munmap(ptr_, len_);
    }

    ShmRegion(const ShmRegion &) = delete;
    ShmRegion &operator=(const ShmRegion &) = delete;

    // Removes the name if this process created it. Existing mappings stay valid.
    void revoke() {
        if (owner_) OwnedNames::instance().remove(name_);
    }

    // Whether another process could still open the region by name.
    bool reachable() const {
        const int fd = shm_open(name_.c_str(), O_RDWR, 0);
        if (fd >= 0) close(fd);
        return fd >= 0;
    }

    void *data() const { return ptr_; }
    size_t size() const { return len_; }
    const std::string &name() const { return name_; }

private:
    static constexpr const char *kPrefix = "/heme_";
    static constexpr size_t kNameLen = 6 + 24;
    static_assert(kNameLen < kNameBytes, "shared-memory names must fit macOS's 31-character limit");

    // Names this process created and has not removed yet. Each process gets its
    // own object: a forked child must not remove its parent's names, and may have
    // inherited the parent's mutex while another thread held it. Never destroyed,
    // because buffers may be freed after static destructors run.
    struct OwnedNames {
        std::mutex mu;
        std::set<std::string> names;
        const pid_t pid = getpid();

        static OwnedNames &instance() {
            static std::atomic<OwnedNames *> current{nullptr};
            static const int registered = std::atexit([] { instance().remove_all(); });
            (void)registered;
            OwnedNames *owned = current.load();
            while (!owned || owned->pid != getpid()) {
                auto *fresh = new OwnedNames;
                if (current.compare_exchange_strong(owned, fresh)) return *fresh;
                delete fresh;
            }
            return *owned;
        }

        void add(const std::string &name) {
            std::lock_guard<std::mutex> lk(mu);
            names.insert(name);
        }

        void remove(const std::string &name) {
            std::lock_guard<std::mutex> lk(mu);
            if (names.erase(name) != 0) shm_unlink(name.c_str());
        }

        void remove_all() {
            std::lock_guard<std::mutex> lk(mu);
            for (const std::string &name : names) shm_unlink(name.c_str());
            names.clear();
        }
    };

    ShmRegion(void *ptr, size_t len, std::string name, bool owner)
        : ptr_(ptr), len_(len), name_(std::move(name)), owner_(owner) {}

    // Rounds up to whole pages; returns 0 for an empty or unrepresentable size.
    static size_t page_round(size_t bytes) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || bytes == 0) return 0;
        const size_t mask = static_cast<size_t>(page) - 1u;
        if (bytes > static_cast<size_t>(PTRDIFF_MAX) - mask) return 0;
        return (bytes + mask) & ~mask;
    }

    static bool valid_name(const char *name) {
        if (!name || strnlen(name, kNameBytes) != kNameLen) return false;
        if (std::strncmp(name, kPrefix, 6) != 0) return false;
        return std::strspn(name + 6, "0123456789abcdef") == kNameLen - 6;
    }

    void *ptr_;
    size_t len_;
    std::string name_;
    bool owner_;
};

} // namespace heme

#endif
