// Cross-platform C11 dynamic-library FFI bridge between Blood (`cuda/abi.blood`)
// and native HAL libraries (ABI v4), using POSIX `dlopen`/`dlsym`/`dlclose`
// and Windows `LoadLibraryA`/`GetProcAddress`/`FreeLibrary`.
#include "api.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef HMODULE BridgeLibHandle;
typedef FARPROC BridgeSymbol;

static BridgeLibHandle bridge_lib_open(const char *path) {
    return LoadLibraryA(path);
}

static BridgeSymbol bridge_lib_sym(BridgeLibHandle lib, const char *symbol) {
    return GetProcAddress(lib, symbol);
}

static void bridge_lib_close(BridgeLibHandle lib) {
    if (lib) (void)FreeLibrary(lib);
}
#else
#include <dlfcn.h>
#include <stdatomic.h>

typedef void *BridgeLibHandle;
typedef void *BridgeSymbol;

static BridgeLibHandle bridge_lib_open(const char *path) {
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}

static BridgeSymbol bridge_lib_sym(BridgeLibHandle lib, const char *symbol) {
    return dlsym(lib, symbol);
}

static void bridge_lib_close(BridgeLibHandle lib) {
    if (lib) (void)dlclose(lib);
}
#endif

enum {
    HEME_LIB_CACHE_MAX = 32,
    HEME_STACK_CTXS = 32
};

typedef struct PluginLib {
    BridgeLibHandle library;
    struct PluginLib *next;
} PluginLib;

typedef struct BufHandle {
    BridgeLibHandle library;
    bool owned_library;
    const HemeApi *api;
    void *buf;
    int32_t device;
    uint64_t refcount;
    struct BufHandle *prev;
    struct BufHandle *next;
} BufHandle;

typedef struct AliasedBufNode {
    uint64_t slot;
    BufHandle *buf;
    struct AliasedBufNode *next;
} AliasedBufNode;

typedef struct PinnedHandle {
    BridgeLibHandle library;
    bool owned_library;
    const HemeApi *api;
    void *ptr;
    size_t byte_len;
    struct PinnedHandle *prev;
    struct PinnedHandle *next;
} PinnedHandle;

typedef struct BridgeDlManagedTensor {
    void *data;
    int32_t device_type;
    int32_t device_id;
    int32_t ndim;
    uint8_t dt_code;
    uint8_t dt_bits;
    uint16_t dt_lanes;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
    void *manager_ctx;
    void (*deleter)(struct BridgeDlManagedTensor *self);
} BridgeDlManagedTensor;

typedef struct Session {
    BridgeLibHandle library;
    bool owned_library;
    const HemeApi *api;
    void *context;
    PluginLib *plugins;
    AliasedBufNode *aliased_bufs;
    struct Session *prev;
    struct Session *next;
    char path[];
} Session;

typedef struct {
    BridgeLibHandle library;
    bool owned_library;
    const HemeApi *api;
    void *comm;
} CommHandle;

typedef struct {
    char *path;
    BridgeLibHandle library;
    const HemeApi *api;
} CachedLib;

static CachedLib g_lib_cache[HEME_LIB_CACHE_MAX];
static size_t g_lib_cache_count = 0;
static Session *g_live_sessions = NULL;
static BufHandle *g_live_bufs = NULL;
static PinnedHandle *g_live_pinned = NULL;

#ifdef _WIN32
static volatile LONG g_lib_cache_lock = 0;

static void lib_cache_lock(void) {
    while (InterlockedExchange(&g_lib_cache_lock, 1) != 0) {
        YieldProcessor();
    }
}

static void lib_cache_unlock(void) {
    InterlockedExchange(&g_lib_cache_lock, 0);
}
#else
static atomic_flag g_lib_cache_lock = ATOMIC_FLAG_INIT;

static void lib_cache_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_lib_cache_lock, memory_order_acquire)) {
    }
}

static void lib_cache_unlock(void) {
    atomic_flag_clear_explicit(&g_lib_cache_lock, memory_order_release);
}
#endif

static void buf_handle_release(BufHandle *bh) {
    if (!bh) return;
    bool should_free = false;
    lib_cache_lock();
    if (bh->refcount > 0) {
        --bh->refcount;
        if (bh->refcount == 0) {
            if (bh->prev) bh->prev->next = bh->next;
            else g_live_bufs = bh->next;
            if (bh->next) bh->next->prev = bh->prev;
            bh->prev = NULL;
            bh->next = NULL;
            should_free = true;
        }
    }
    lib_cache_unlock();
    if (should_free) {
        if (bh->api && bh->api->buf_free && bh->buf) bh->api->buf_free(bh->buf);
        if (bh->owned_library && bh->library) bridge_lib_close(bh->library);
        free(bh);
    }
}

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
__attribute__((destructor))
static void bridge_lib_cache_cleanup(void) {
    lib_cache_lock();
    Session *sess = g_live_sessions;
    g_live_sessions = NULL;
    while (sess) {
        Session *next = sess->next;
        if (sess->api && sess->api->close && sess->context) sess->api->close(sess->context);
        AliasedBufNode *ab = sess->aliased_bufs;
        while (ab) {
            AliasedBufNode *ab_next = ab->next;
            free(ab);
            ab = ab_next;
        }
        PluginLib *pl = sess->plugins;
        while (pl) {
            PluginLib *pl_next = pl->next;
            if (pl->library) bridge_lib_close(pl->library);
            free(pl);
            pl = pl_next;
        }
        if (sess->owned_library && sess->library) bridge_lib_close(sess->library);
        free(sess);
        sess = next;
    }
    BufHandle *bh = g_live_bufs;
    g_live_bufs = NULL;
    while (bh) {
        BufHandle *next = bh->next;
        if (bh->api && bh->api->buf_free && bh->buf) bh->api->buf_free(bh->buf);
        if (bh->owned_library && bh->library) bridge_lib_close(bh->library);
        free(bh);
        bh = next;
    }
    PinnedHandle *ph = g_live_pinned;
    g_live_pinned = NULL;
    while (ph) {
        PinnedHandle *next = ph->next;
        if (ph->api && ph->api->host_free_pinned && ph->ptr) ph->api->host_free_pinned(ph->ptr);
        if (ph->owned_library && ph->library) bridge_lib_close(ph->library);
        free(ph);
        ph = next;
    }
    for (size_t i = 0; i < g_lib_cache_count; ++i) {
        if (g_lib_cache[i].library) bridge_lib_close(g_lib_cache[i].library);
        free(g_lib_cache[i].path);
        g_lib_cache[i].library = NULL;
        g_lib_cache[i].path = NULL;
        g_lib_cache[i].api = NULL;
    }
    g_lib_cache_count = 0;
    lib_cache_unlock();
}
#endif

static int load_api_uncached(const char *path, BridgeLibHandle *out_lib, const HemeApi **out_api) {
    BridgeLibHandle lib = bridge_lib_open(path);
    if (!lib) return HE_LOAD;
    BridgeSymbol sym = bridge_lib_sym(lib, "heme_backend_v1");
    HemeEntry entry = NULL;
    if (sym) memcpy(&entry, &sym, sizeof(entry));
    const HemeApi *api = entry ? entry() : NULL;
    if (!api || api->abi != HEME_ABI || api->spec_size != sizeof(HemeSpec) ||
        !api->open || !api->close || !api->append || !api->update ||
        !api->forward || !api->train || !api->write || !api->read ||
        !api->set_options || !api->device_count || !api->device_info ||
        !api->memory_stats || !api->profile || !api->train_subset ||
        !api->allreduce_mean || !api->append_typed || !api->write_bytes ||
        !api->read_bytes || !api->register_custom_op || !api->comm_unique_id ||
        !api->comm_init_rank || !api->comm_destroy || !api->collective_allreduce ||
        !api->collective_broadcast || !api->collective_allgather ||
        !api->collective_reduce_scatter || !api->collective_alltoall ||
        !api->collective_p2p_send || !api->collective_p2p_recv) {
        bridge_lib_close(lib);
        return HE_ABI;
    }
    *out_lib = lib;
    *out_api = api;
    return HE_OK;
}

static int load_api(const char *path, BridgeLibHandle *out_lib, const HemeApi **out_api, bool *owned_out) {
    lib_cache_lock();
    for (size_t i = 0; i < g_lib_cache_count; ++i) {
        if (strcmp(g_lib_cache[i].path, path) == 0) {
            *out_lib = g_lib_cache[i].library;
            *out_api = g_lib_cache[i].api;
            *owned_out = false;
            lib_cache_unlock();
            return HE_OK;
        }
    }
    lib_cache_unlock();

    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    int status = load_api_uncached(path, &lib, &api);
    if (status != HE_OK) return status;

    const size_t path_len = strlen(path) + 1;
    char *copy = (char *)malloc(path_len);
    bool cached = false;
    if (copy) {
        memcpy(copy, path, path_len);
        lib_cache_lock();
        for (size_t i = 0; i < g_lib_cache_count; ++i) {
            if (strcmp(g_lib_cache[i].path, path) == 0) {
                /* Another thread raced and inserted first; reuse its cached handle. */
                *out_lib = g_lib_cache[i].library;
                *out_api = g_lib_cache[i].api;
                *owned_out = false;
                lib_cache_unlock();
                free(copy);
                bridge_lib_close(lib);
                return HE_OK;
            }
        }
        if (g_lib_cache_count < HEME_LIB_CACHE_MAX) {
            g_lib_cache[g_lib_cache_count].path = copy;
            g_lib_cache[g_lib_cache_count].library = lib;
            g_lib_cache[g_lib_cache_count].api = api;
            ++g_lib_cache_count;
            cached = true;
        }
        lib_cache_unlock();
        if (!cached) free(copy);
    }
    *out_lib = lib;
    *out_api = api;
    *owned_out = !cached;
    return HE_OK;
}

static int gather_contexts(const uint64_t *handles, size_t count,
                           void **stack_buf,
                           const HemeApi **api_out, void ***ctxs_out) {
    if (!handles || count == 0) return HE_INVALID;
    Session *first = (Session *)(uintptr_t)handles[0];
    if (!first || !first->api) return HE_INVALID;
    void **ctxs = (count <= HEME_STACK_CTXS) ? stack_buf : (void **)malloc(count * sizeof(void *));
    if (!ctxs) return HE_ALLOC;
    for (size_t i = 0; i < count; ++i) {
        Session *cur = (Session *)(uintptr_t)handles[i];
        if (!cur || cur->api != first->api) {
            if (ctxs != stack_buf) free(ctxs);
            return HE_INVALID;
        }
        ctxs[i] = cur->context;
    }
    *api_out = first->api;
    *ctxs_out = ctxs;
    return HE_OK;
}

static int resolve_comm_arg(uint64_t comm_handle, const HemeApi *expected_api, void **comm_out) {
    if (comm_handle == 0) {
        *comm_out = NULL;
        return HE_OK;
    }
    CommHandle *ch = (CommHandle *)(uintptr_t)comm_handle;
    if (!ch || !ch->comm || (expected_api && ch->api != expected_api)) return HE_INVALID;
    *comm_out = ch->comm;
    return HE_OK;
}

int heme_open(const char *path, int32_t device, uint64_t count, uint64_t *handle) {
    if (!path || !handle) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    const size_t path_len = strlen(path) + 1;
    Session *s = (Session *)malloc(sizeof(*s) + path_len);
    if (!s) {
        if (owned_lib) bridge_lib_close(lib);
        return HE_ALLOC;
    }
    s->library = lib;
    s->owned_library = owned_lib;
    s->api = api;
    s->context = NULL;
    s->plugins = NULL;
    s->aliased_bufs = NULL;
    s->prev = NULL;
    s->next = NULL;
    memcpy(s->path, path, path_len);
    status = api->open(device, count, &s->context);
    if (status != HE_OK) {
        free(s);
        if (owned_lib) bridge_lib_close(lib);
        return status;
    }
    lib_cache_lock();
    s->next = g_live_sessions;
    if (g_live_sessions) g_live_sessions->prev = s;
    g_live_sessions = s;
    lib_cache_unlock();
    *handle = (uintptr_t)s;
    return HE_OK;
}

void heme_close(uint64_t handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s) return;
    lib_cache_lock();
    if (s->prev) s->prev->next = s->next;
    else if (g_live_sessions == s) g_live_sessions = s->next;
    if (s->next) s->next->prev = s->prev;
    s->prev = NULL;
    s->next = NULL;
    lib_cache_unlock();
    s->api->close(s->context);
    AliasedBufNode *ab = s->aliased_bufs;
    while (ab) {
        AliasedBufNode *next = ab->next;
        buf_handle_release(ab->buf);
        free(ab);
        ab = next;
    }
    PluginLib *pl = s->plugins;
    while (pl) {
        PluginLib *next = pl->next;
        if (pl->library) bridge_lib_close(pl->library);
        free(pl);
        pl = next;
    }
    if (s->owned_library && s->library) bridge_lib_close(s->library);
    free(s);
}

int heme_set_options(uint64_t handle, uint32_t math_mode, uint32_t enable_buffer_pool,
                     uint32_t storage_dtype) {
    Session *s = (Session *)(uintptr_t)handle;
    HemeSessionOptions opts;
    opts.math_mode = math_mode;
    opts.enable_buffer_pool = enable_buffer_pool;
    opts.storage_dtype = storage_dtype;
    return s->api->set_options(s->context, &opts);
}

int heme_append(uint64_t handle, const HemeSpec *op, const float *data, size_t size) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->append(s->context, op, data, size);
}

int heme_append_typed(uint64_t handle, const HemeSpec *op, const uint8_t *data, size_t byte_len) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->append_typed(s->context, op, data, byte_len);
}

int heme_update(uint64_t handle, uint64_t dst, uint64_t src) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->update(s->context, dst, src);
}

int heme_forward(uint64_t handle, uint64_t count) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->forward(s->context, count);
}

int heme_train(uint64_t handle, uint64_t objective, float *loss) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->train(s->context, objective, loss);
}

int heme_write(uint64_t handle, uint64_t slot, const float *data, size_t size) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->write(s->context, slot, data, size);
}

int heme_read(uint64_t handle, uint64_t slot, float *data, size_t size) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->read(s->context, slot, data, size);
}

int heme_write_bytes(uint64_t handle, uint64_t slot, const uint8_t *data, size_t byte_len) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->write_bytes(s->context, slot, data, byte_len);
}

int heme_read_bytes(uint64_t handle, uint64_t slot, uint8_t *data, size_t byte_len) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->read_bytes(s->context, slot, data, byte_len);
}

int heme_register_custom_op_lib(
    uint64_t handle,
    const char *name,
    const char *lib_path,
    const char *symbol,
    uint64_t *op_id_out
) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !name || !lib_path || !symbol || !op_id_out) return HE_INVALID;
    BridgeLibHandle plib = bridge_lib_open(lib_path);
    if (!plib) return HE_LOAD;
    BridgeSymbol sym = bridge_lib_sym(plib, symbol);
    if (!sym) {
        bridge_lib_close(plib);
        return HE_LOAD;
    }
    HemeCustomOpFn fn = NULL;
    memcpy(&fn, &sym, sizeof(fn));
    PluginLib *node = (PluginLib *)malloc(sizeof(*node));
    if (!node) {
        bridge_lib_close(plib);
        return HE_ALLOC;
    }
    uint64_t op_id = 0;
    int status = s->api->register_custom_op(s->context, name, fn, NULL, &op_id);
    if (status != HE_OK) {
        free(node);
        bridge_lib_close(plib);
        return status;
    }
    node->library = plib;
    node->next = s->plugins;
    s->plugins = node;
    *op_id_out = op_id;
    return HE_OK;
}

int heme_device_count(const char *path, int32_t *out) {
    if (!path || !out) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    status = api->device_count(out);
    if (owned_lib) bridge_lib_close(lib);
    return status;
}

int heme_device_info(
    const char *path,
    int32_t device,
    uint32_t *kind,
    uint64_t *memory_bytes,
    uint32_t *compute_major,
    uint32_t *compute_minor,
    uint8_t *name,
    size_t name_cap,
    uint64_t *name_len
) {
    if (!path) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    HemeDeviceInfo info;
    memset(&info, 0, sizeof(info));
    status = api->device_info(device, &info);
    if (owned_lib) bridge_lib_close(lib);
    if (status != HE_OK) return status;
    *kind = info.kind;
    *memory_bytes = info.memory_bytes;
    *compute_major = info.compute_major;
    *compute_minor = info.compute_minor;
    size_t len = 0;
    while (len < HEME_DEVICE_NAME_LEN && info.name[len] != '\0') ++len;
    if (len > name_cap) len = name_cap;
    if (len > 0 && name != NULL) memcpy(name, info.name, len);
    *name_len = (uint64_t)len;
    return HE_OK;
}

int heme_memory_stats(
    uint64_t handle,
    uint64_t *total_slots,
    uint64_t *dedicated_bytes,
    uint64_t *pooled_arena_bytes,
    uint64_t *peak_bytes,
    uint64_t *saved_bytes
) {
    Session *s = (Session *)(uintptr_t)handle;
    HemeMemoryStats st;
    memset(&st, 0, sizeof(st));
    int status = s->api->memory_stats(s->context, &st);
    if (status != HE_OK) return status;
    *total_slots = st.total_slots;
    *dedicated_bytes = st.dedicated_bytes;
    *pooled_arena_bytes = st.pooled_arena_bytes;
    *peak_bytes = st.peak_bytes;
    *saved_bytes = st.saved_bytes;
    return HE_OK;
}

int heme_profile(
    uint64_t handle,
    uint64_t count,
    uint64_t *step_ns,
    size_t step_ns_len,
    uint64_t *total_ns
) {
    Session *s = (Session *)(uintptr_t)handle;
    if (count > step_ns_len) return HE_INVALID;
    return s->api->profile(s->context, count, step_ns, total_ns);
}

int heme_train_subset(
    uint64_t handle,
    uint64_t objective,
    const uint64_t *targets,
    size_t targets_len,
    const uint64_t *sources,
    size_t sources_len,
    float *loss
) {
    Session *s = (Session *)(uintptr_t)handle;
    if (targets_len != sources_len) return HE_INVALID;
    return s->api->train_subset(s->context, objective, targets, sources, targets_len, loss);
}

int heme_allreduce_mean(const uint64_t *handles, size_t count, uint64_t slot) {
    void *stack_ctxs[HEME_STACK_CTXS];
    const HemeApi *api = NULL;
    void **ctxs = NULL;
    int status = gather_contexts(handles, count, stack_ctxs, &api, &ctxs);
    if (status != HE_OK) return status;
    status = api->allreduce_mean(ctxs, count, slot);
    if (ctxs != stack_ctxs) free(ctxs);
    return status;
}

// --- ABI v4 Communicator & Collective FFI wrappers ---

int heme_comm_unique_id(const char *path, uint8_t *id_out, size_t id_cap, uint64_t *len_out) {
    if (!path || !id_out || !len_out || id_cap == 0) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    size_t len = id_cap;
    status = api->comm_unique_id(id_out, &len);
    if (owned_lib) bridge_lib_close(lib);
    if (status != HE_OK) return status;
    *len_out = (uint64_t)len;
    return HE_OK;
}

int heme_comm_init_rank(
    uint64_t handle,
    int32_t world_size,
    int32_t rank,
    const uint8_t *unique_id,
    size_t id_len,
    uint64_t *comm_handle_out
) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !unique_id || id_len == 0 || !comm_handle_out) return HE_INVALID;
    CommHandle *ch = (CommHandle *)calloc(1, sizeof(*ch));
    if (!ch) return HE_ALLOC;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(s->path, &lib, &api, &owned_lib);
    if (status != HE_OK) {
        free(ch);
        return status;
    }
    status = s->api->comm_init_rank(s->context, world_size, rank, unique_id, id_len, &ch->comm);
    if (status != HE_OK) {
        if (owned_lib) bridge_lib_close(lib);
        free(ch);
        return status;
    }
    ch->library = lib;
    ch->owned_library = owned_lib;
    ch->api = api;
    *comm_handle_out = (uintptr_t)ch;
    return HE_OK;
}

int heme_comm_destroy(uint64_t comm_handle) {
    if (comm_handle == 0) return HE_OK;
    CommHandle *ch = (CommHandle *)(uintptr_t)comm_handle;
    int status = ch->api->comm_destroy(ch->comm);
    if (ch->owned_library && ch->library) bridge_lib_close(ch->library);
    free(ch);
    return status;
}

static int prepare_collective(
    uint64_t comm_handle,
    const uint64_t *handles,
    size_t count,
    void **stack_buf,
    const HemeApi **api_out,
    void ***ctxs_out,
    void **comm_out
) {
    int status = gather_contexts(handles, count, stack_buf, api_out, ctxs_out);
    if (status != HE_OK) return status;
    status = resolve_comm_arg(comm_handle, *api_out, comm_out);
    if (status != HE_OK) {
        if (*ctxs_out != stack_buf) free(*ctxs_out);
        *ctxs_out = NULL;
    }
    return status;
}

int heme_collective_allreduce(
    uint64_t comm_handle,
    const uint64_t *handles,
    size_t count,
    const uint64_t *slots,
    size_t slot_count,
    uint32_t reduce_op
) {
    void *stack_ctxs[HEME_STACK_CTXS];
    const HemeApi *api = NULL;
    void **ctxs = NULL;
    void *comm = NULL;
    int status = prepare_collective(comm_handle, handles, count, stack_ctxs, &api, &ctxs, &comm);
    if (status != HE_OK) return status;
    status = api->collective_allreduce(comm, ctxs, count, slots, slot_count, reduce_op);
    if (ctxs != stack_ctxs) free(ctxs);
    return status;
}

int heme_collective_broadcast(
    uint64_t comm_handle,
    const uint64_t *handles,
    size_t count,
    uint64_t slot,
    int32_t root
) {
    void *stack_ctxs[HEME_STACK_CTXS];
    const HemeApi *api = NULL;
    void **ctxs = NULL;
    void *comm = NULL;
    int status = prepare_collective(comm_handle, handles, count, stack_ctxs, &api, &ctxs, &comm);
    if (status != HE_OK) return status;
    status = api->collective_broadcast(comm, ctxs, count, slot, root);
    if (ctxs != stack_ctxs) free(ctxs);
    return status;
}

int heme_collective_allgather(
    uint64_t comm_handle,
    const uint64_t *handles,
    size_t count,
    uint64_t send_slot,
    uint64_t recv_slot
) {
    void *stack_ctxs[HEME_STACK_CTXS];
    const HemeApi *api = NULL;
    void **ctxs = NULL;
    void *comm = NULL;
    int status = prepare_collective(comm_handle, handles, count, stack_ctxs, &api, &ctxs, &comm);
    if (status != HE_OK) return status;
    status = api->collective_allgather(comm, ctxs, count, send_slot, recv_slot);
    if (ctxs != stack_ctxs) free(ctxs);
    return status;
}

int heme_collective_reduce_scatter(
    uint64_t comm_handle,
    const uint64_t *handles,
    size_t count,
    uint64_t send_slot,
    uint64_t recv_slot,
    uint32_t reduce_op
) {
    void *stack_ctxs[HEME_STACK_CTXS];
    const HemeApi *api = NULL;
    void **ctxs = NULL;
    void *comm = NULL;
    int status = prepare_collective(comm_handle, handles, count, stack_ctxs, &api, &ctxs, &comm);
    if (status != HE_OK) return status;
    status = api->collective_reduce_scatter(comm, ctxs, count, send_slot, recv_slot, reduce_op);
    if (ctxs != stack_ctxs) free(ctxs);
    return status;
}

int heme_collective_alltoall(
    uint64_t comm_handle,
    const uint64_t *handles,
    size_t count,
    uint64_t send_slot,
    uint64_t recv_slot
) {
    void *stack_ctxs[HEME_STACK_CTXS];
    const HemeApi *api = NULL;
    void **ctxs = NULL;
    void *comm = NULL;
    int status = prepare_collective(comm_handle, handles, count, stack_ctxs, &api, &ctxs, &comm);
    if (status != HE_OK) return status;
    status = api->collective_alltoall(comm, ctxs, count, send_slot, recv_slot);
    if (ctxs != stack_ctxs) free(ctxs);
    return status;
}

int heme_collective_p2p_send(uint64_t comm_handle, uint64_t handle, uint64_t slot, int32_t peer_rank) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    void *comm = NULL;
    int status = resolve_comm_arg(comm_handle, s->api, &comm);
    if (status != HE_OK) return status;
    return s->api->collective_p2p_send(comm, s->context, slot, peer_rank);
}

int heme_collective_p2p_recv(uint64_t comm_handle, uint64_t handle, uint64_t slot, int32_t peer_rank) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    void *comm = NULL;
    int status = resolve_comm_arg(comm_handle, s->api, &comm);
    if (status != HE_OK) return status;
    return s->api->collective_p2p_recv(comm, s->context, slot, peer_rank);
}

// --- ABI v4 Optional Trailing Extensions (Streams, Events, Async, Persistent Buffers, DLPack, IPC) ---

int heme_stream_create(uint64_t handle, uint64_t *stream_out) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api || !stream_out) return HE_INVALID;
    if (!s->api->stream_create) return HE_UNSUPPORTED;
    void *st = NULL;
    int rc = s->api->stream_create(s->context, &st);
    if (rc != HE_OK) return rc;
    *stream_out = (uint64_t)(uintptr_t)st;
    return HE_OK;
}

int heme_stream_destroy(uint64_t handle, uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->stream_destroy) return HE_UNSUPPORTED;
    return s->api->stream_destroy(s->context, (void *)(uintptr_t)stream_handle);
}

int heme_stream_sync(uint64_t handle, uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->stream_sync) return HE_UNSUPPORTED;
    return s->api->stream_sync(s->context, (void *)(uintptr_t)stream_handle);
}

int heme_event_create(uint64_t handle, uint64_t *event_out) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api || !event_out) return HE_INVALID;
    if (!s->api->event_create) return HE_UNSUPPORTED;
    void *ev = NULL;
    int rc = s->api->event_create(s->context, &ev);
    if (rc != HE_OK) return rc;
    *event_out = (uint64_t)(uintptr_t)ev;
    return HE_OK;
}

int heme_event_destroy(uint64_t handle, uint64_t event_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->event_destroy) return HE_UNSUPPORTED;
    return s->api->event_destroy(s->context, (void *)(uintptr_t)event_handle);
}

int heme_event_record(uint64_t handle, uint64_t event_handle, uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->event_record) return HE_UNSUPPORTED;
    return s->api->event_record(s->context, (void *)(uintptr_t)event_handle,
                                (void *)(uintptr_t)stream_handle);
}

int heme_event_wait(uint64_t handle, uint64_t stream_handle, uint64_t event_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->event_wait) return HE_UNSUPPORTED;
    return s->api->event_wait(s->context, (void *)(uintptr_t)stream_handle,
                              (void *)(uintptr_t)event_handle);
}

int heme_forward_async(uint64_t handle, uint64_t count, uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->forward_async) return HE_UNSUPPORTED;
    return s->api->forward_async(s->context, count, (void *)(uintptr_t)stream_handle);
}

int heme_train_async(uint64_t handle, uint64_t objective, uint64_t stream_handle, float *loss_out) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api || !loss_out) return HE_INVALID;
    if (!s->api->train_async) return HE_UNSUPPORTED;
    return s->api->train_async(s->context, objective, (void *)(uintptr_t)stream_handle, loss_out);
}

int heme_write_async(uint64_t handle, uint64_t slot, const uint8_t *data, size_t byte_len,
                     uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->write_async) return HE_UNSUPPORTED;
    return s->api->write_async(s->context, slot, data, byte_len, (void *)(uintptr_t)stream_handle);
}

int heme_read_async(uint64_t handle, uint64_t slot, uint8_t *data, size_t byte_len,
                    uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->read_async) return HE_UNSUPPORTED;
    return s->api->read_async(s->context, slot, data, byte_len, (void *)(uintptr_t)stream_handle);
}

int heme_collective_wait(uint64_t comm_handle, uint64_t handle, uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api) return HE_INVALID;
    if (!s->api->collective_wait) return HE_UNSUPPORTED;
    void *comm = NULL;
    int status = resolve_comm_arg(comm_handle, s->api, &comm);
    if (status != HE_OK) return status;
    return s->api->collective_wait(comm, s->context, (void *)(uintptr_t)stream_handle);
}

int heme_collective_poll(uint64_t comm_handle, uint64_t handle, int32_t *done_out) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s || !s->api || !done_out) return HE_INVALID;
    if (!s->api->collective_poll) return HE_UNSUPPORTED;
    void *comm = NULL;
    int status = resolve_comm_arg(comm_handle, s->api, &comm);
    if (status != HE_OK) return status;
    return s->api->collective_poll(comm, s->context, done_out);
}

static int wrap_native_buf(BridgeLibHandle lib, bool owned_lib, const HemeApi *api,
                           int32_t device, void *native_buf, uint64_t *handle_out) {
    BufHandle *bh = (BufHandle *)calloc(1, sizeof(*bh));
    if (!bh) {
        if (api->buf_free) api->buf_free(native_buf);
        if (owned_lib && lib) bridge_lib_close(lib);
        return HE_ALLOC;
    }
    bh->library = lib;
    bh->owned_library = owned_lib;
    bh->api = api;
    bh->buf = native_buf;
    bh->device = device;
    bh->refcount = 1;
    lib_cache_lock();
    bh->next = g_live_bufs;
    if (g_live_bufs) g_live_bufs->prev = bh;
    g_live_bufs = bh;
    lib_cache_unlock();
    *handle_out = (uint64_t)(uintptr_t)bh;
    return HE_OK;
}

int heme_buf_alloc(const char *path, int32_t device, uint64_t count, uint32_t dtype,
                   uint64_t *handle_out) {
    if (!path || !handle_out) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    if (!api->buf_alloc || !api->buf_free) {
        if (owned_lib) bridge_lib_close(lib);
        return HE_UNSUPPORTED;
    }
    void *native_buf = NULL;
    status = api->buf_alloc(device, count, dtype, &native_buf);
    if (status != HE_OK) {
        if (owned_lib) bridge_lib_close(lib);
        return status;
    }
    return wrap_native_buf(lib, owned_lib, api, device, native_buf, handle_out);
}

int heme_buf_retain(uint64_t handle) {
    BufHandle *bh = (BufHandle *)(uintptr_t)handle;
    if (!bh) return HE_INVALID;
    lib_cache_lock();
    ++bh->refcount;
    lib_cache_unlock();
    return HE_OK;
}

void heme_buf_free(uint64_t handle) {
    BufHandle *bh = (BufHandle *)(uintptr_t)handle;
    buf_handle_release(bh);
}

int heme_buf_write(uint64_t handle, const uint8_t *data, size_t byte_len) {
    BufHandle *bh = (BufHandle *)(uintptr_t)handle;
    if (!bh || !bh->api) return HE_INVALID;
    if (!bh->api->buf_write) return HE_UNSUPPORTED;
    return bh->api->buf_write(bh->buf, data, byte_len);
}

int heme_buf_read(uint64_t handle, uint8_t *data, size_t byte_len) {
    BufHandle *bh = (BufHandle *)(uintptr_t)handle;
    if (!bh || !bh->api) return HE_INVALID;
    if (!bh->api->buf_read) return HE_UNSUPPORTED;
    return bh->api->buf_read(bh->buf, data, byte_len);
}

int heme_buf_copy_d2d(uint64_t dst_handle, uint64_t dst_byte_off,
                      uint64_t src_handle, uint64_t src_byte_off, size_t byte_len) {
    BufHandle *dst = (BufHandle *)(uintptr_t)dst_handle;
    BufHandle *src = (BufHandle *)(uintptr_t)src_handle;
    if (!dst || !src || !dst->api || dst->api != src->api) return HE_INVALID;
    if (!dst->api->buf_copy_d2d) return HE_UNSUPPORTED;
    return dst->api->buf_copy_d2d(dst->buf, dst_byte_off, src->buf, src_byte_off, byte_len);
}

int heme_exec_eager_op(const HemeSpec *spec, const uint64_t *in_handles, size_t in_count,
                       uint64_t out_handle, uint32_t math_mode) {
    BufHandle *out_bh = (BufHandle *)(uintptr_t)out_handle;
    if (!spec || !out_bh || !out_bh->api || in_count > 3) return HE_INVALID;
    if (!out_bh->api->exec_eager_op) return HE_UNSUPPORTED;
    void *in_ptrs[3] = {NULL, NULL, NULL};
    for (size_t i = 0; i < in_count; ++i) {
        BufHandle *ib = (BufHandle *)(uintptr_t)in_handles[i];
        if (!ib || ib->api != out_bh->api || ib->device != out_bh->device) return HE_INVALID;
        in_ptrs[i] = ib->buf;
    }
    return out_bh->api->exec_eager_op(out_bh->device, spec, in_ptrs, in_count, out_bh->buf,
                                      math_mode);
}

int heme_slot_copy_d2d(uint64_t dst_handle, uint64_t dst_slot,
                       uint64_t src_handle, uint64_t src_slot) {
    Session *dst = (Session *)(uintptr_t)dst_handle;
    Session *src = (Session *)(uintptr_t)src_handle;
    if (!dst || !src || !dst->api || dst->api != src->api) return HE_INVALID;
    if (!dst->api->slot_copy_d2d) return HE_UNSUPPORTED;
    return dst->api->slot_copy_d2d(dst->context, dst_slot, src->context, src_slot);
}

int heme_slot_alias_buf(uint64_t session_handle, uint64_t slot, uint64_t buf_handle) {
    Session *s = (Session *)(uintptr_t)session_handle;
    BufHandle *bh = (BufHandle *)(uintptr_t)buf_handle;
    if (!s || !bh || !s->api || s->api != bh->api) return HE_INVALID;
    if (!s->api->slot_alias_buf) return HE_UNSUPPORTED;
    int rc = s->api->slot_alias_buf(s->context, slot, bh->buf);
    if (rc != HE_OK) return rc;
    lib_cache_lock();
    ++bh->refcount;
    lib_cache_unlock();
    AliasedBufNode *cur = s->aliased_bufs;
    while (cur) {
        if (cur->slot == slot) {
            BufHandle *old = cur->buf;
            cur->buf = bh;
            buf_handle_release(old);
            return HE_OK;
        }
        cur = cur->next;
    }
    AliasedBufNode *node = (AliasedBufNode *)malloc(sizeof(*node));
    if (!node) {
        buf_handle_release(bh);
        return HE_ALLOC;
    }
    node->slot = slot;
    node->buf = bh;
    node->next = s->aliased_bufs;
    s->aliased_bufs = node;
    return HE_OK;
}

int heme_host_alloc_pinned(const char *path, int32_t device, size_t byte_len,
                           uint64_t *handle_out) {
    if (!path || !handle_out || byte_len == 0) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    if (!api->host_alloc_pinned || !api->host_free_pinned) {
        if (owned_lib) bridge_lib_close(lib);
        return HE_UNSUPPORTED;
    }
    void *ptr = NULL;
    status = api->host_alloc_pinned(device, byte_len, &ptr);
    if (status != HE_OK) {
        if (owned_lib) bridge_lib_close(lib);
        return status;
    }
    PinnedHandle *ph = (PinnedHandle *)calloc(1, sizeof(*ph));
    if (!ph) {
        api->host_free_pinned(ptr);
        if (owned_lib) bridge_lib_close(lib);
        return HE_ALLOC;
    }
    ph->library = lib;
    ph->owned_library = owned_lib;
    ph->api = api;
    ph->ptr = ptr;
    ph->byte_len = byte_len;
    lib_cache_lock();
    ph->next = g_live_pinned;
    if (g_live_pinned) g_live_pinned->prev = ph;
    g_live_pinned = ph;
    lib_cache_unlock();
    *handle_out = (uint64_t)(uintptr_t)ph;
    return HE_OK;
}

int heme_host_free_pinned(uint64_t handle) {
    PinnedHandle *ph = (PinnedHandle *)(uintptr_t)handle;
    if (!ph) return HE_OK;
    lib_cache_lock();
    if (ph->prev) ph->prev->next = ph->next;
    else g_live_pinned = ph->next;
    if (ph->next) ph->next->prev = ph->prev;
    ph->prev = NULL;
    ph->next = NULL;
    lib_cache_unlock();
    int rc = HE_OK;
    if (ph->api && ph->api->host_free_pinned && ph->ptr) {
        rc = ph->api->host_free_pinned(ph->ptr);
    }
    if (ph->owned_library && ph->library) bridge_lib_close(ph->library);
    free(ph);
    return rc;
}

int heme_host_pinned_write(uint64_t handle, const uint8_t *data, size_t byte_len) {
    PinnedHandle *ph = (PinnedHandle *)(uintptr_t)handle;
    if (!ph || !ph->ptr || byte_len != ph->byte_len || (byte_len > 0 && !data)) return HE_INVALID;
    if (byte_len > 0) memcpy(ph->ptr, data, byte_len);
    return HE_OK;
}

int heme_host_pinned_read(uint64_t handle, uint8_t *data, size_t byte_len) {
    PinnedHandle *ph = (PinnedHandle *)(uintptr_t)handle;
    if (!ph || !ph->ptr || byte_len != ph->byte_len || (byte_len > 0 && !data)) return HE_INVALID;
    if (byte_len > 0) memcpy(data, ph->ptr, byte_len);
    return HE_OK;
}

int heme_write_pinned_async(uint64_t session_handle, uint64_t slot, uint64_t pinned_handle,
                            uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)session_handle;
    PinnedHandle *ph = (PinnedHandle *)(uintptr_t)pinned_handle;
    if (!s || !s->api || !ph || !ph->ptr) return HE_INVALID;
    if (!s->api->write_async) return HE_UNSUPPORTED;
    return s->api->write_async(s->context, slot, (const uint8_t *)ph->ptr, ph->byte_len,
                               (void *)(uintptr_t)stream_handle);
}

int heme_read_pinned_async(uint64_t session_handle, uint64_t slot, uint64_t pinned_handle,
                           uint64_t stream_handle) {
    Session *s = (Session *)(uintptr_t)session_handle;
    PinnedHandle *ph = (PinnedHandle *)(uintptr_t)pinned_handle;
    if (!s || !s->api || !ph || !ph->ptr) return HE_INVALID;
    if (!s->api->read_async) return HE_UNSUPPORTED;
    return s->api->read_async(s->context, slot, (uint8_t *)ph->ptr, ph->byte_len,
                              (void *)(uintptr_t)stream_handle);
}

int heme_dlpack_export(uint64_t buf_handle, const int64_t *shape, size_t ndim,
                       uint64_t *capsule_out) {
    BufHandle *bh = (BufHandle *)(uintptr_t)buf_handle;
    if (!bh || !bh->api || !capsule_out || ndim > HEME_RANK) return HE_INVALID;
    if (!bh->api->dlpack_export) return HE_UNSUPPORTED;
    void *mt = NULL;
    int rc = bh->api->dlpack_export(bh->buf, shape, (int32_t)ndim, &mt);
    if (rc != HE_OK) return rc;
    *capsule_out = (uint64_t)(uintptr_t)mt;
    return HE_OK;
}

int heme_dlpack_import(const char *path, int32_t device, uint64_t capsule,
                       uint64_t *buf_out, uint64_t *count_out, uint32_t *dtype_out) {
    if (!path || !capsule || !buf_out || !count_out || !dtype_out) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    if (!api->dlpack_import || !api->buf_free) {
        if (owned_lib) bridge_lib_close(lib);
        return HE_UNSUPPORTED;
    }
    void *native_buf = NULL;
    status = api->dlpack_import(device, (void *)(uintptr_t)capsule, &native_buf,
                                count_out, dtype_out);
    if (status != HE_OK) {
        if (owned_lib) bridge_lib_close(lib);
        return status;
    }
    return wrap_native_buf(lib, owned_lib, api, device, native_buf, buf_out);
}

int heme_dlpack_release(uint64_t capsule) {
    if (!capsule) return HE_OK;
    BridgeDlManagedTensor *mt = (BridgeDlManagedTensor *)(uintptr_t)capsule;
    if (mt->deleter) mt->deleter(mt);
    return HE_OK;
}

int heme_ipc_export_handle(uint64_t buf_handle, uint8_t *handle_out, size_t handle_cap,
                           uint64_t *len_out) {
    BufHandle *bh = (BufHandle *)(uintptr_t)buf_handle;
    if (!bh || !bh->api || !handle_out || !len_out) return HE_INVALID;
    if (!bh->api->ipc_export_handle) return HE_UNSUPPORTED;
    size_t len = handle_cap;
    int rc = bh->api->ipc_export_handle(bh->buf, handle_out, &len);
    if (rc != HE_OK) return rc;
    *len_out = (uint64_t)len;
    return HE_OK;
}

int heme_ipc_import_handle(const char *path, int32_t device, const uint8_t *handle, size_t len,
                           uint64_t count, uint32_t dtype, uint64_t *buf_out) {
    if (!path || !handle || !buf_out) return HE_INVALID;
    BridgeLibHandle lib = NULL;
    const HemeApi *api = NULL;
    bool owned_lib = false;
    int status = load_api(path, &lib, &api, &owned_lib);
    if (status != HE_OK) return status;
    if (!api->ipc_import_handle || !api->buf_free) {
        if (owned_lib) bridge_lib_close(lib);
        return HE_UNSUPPORTED;
    }
    void *native_buf = NULL;
    status = api->ipc_import_handle(device, handle, len, count, dtype, &native_buf);
    if (status != HE_OK) {
        if (owned_lib) bridge_lib_close(lib);
        return status;
    }
    return wrap_native_buf(lib, owned_lib, api, device, native_buf, buf_out);
}
