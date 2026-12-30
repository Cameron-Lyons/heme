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

typedef struct {
    BridgeLibHandle library;
    bool owned_library;
    const HemeApi *api;
    void *context;
    PluginLib *plugins;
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

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
__attribute__((destructor))
static void bridge_lib_cache_cleanup(void) {
    lib_cache_lock();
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
    memcpy(s->path, path, path_len);
    status = api->open(device, count, &s->context);
    if (status != HE_OK) {
        free(s);
        if (owned_lib) bridge_lib_close(lib);
        return status;
    }
    *handle = (uintptr_t)s;
    return HE_OK;
}

void heme_close(uint64_t handle) {
    Session *s = (Session *)(uintptr_t)handle;
    if (!s) return;
    s->api->close(s->context);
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
