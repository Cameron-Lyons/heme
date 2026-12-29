// C11 dlopen/dlsym FFI bridge between Blood (`cuda/abi.blood`) and native HAL libraries.
#include "native/api.h"

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *library;
    const HemeApi *api;
    void *context;
} Session;

static int load_api(const char *path, void **out_lib, const HemeApi **out_api) {
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return HE_LOAD;
    HemeEntry entry = (HemeEntry)dlsym(lib, "heme_backend_v1");
    const HemeApi *api = entry ? entry() : NULL;
    if (!api || api->abi != HEME_ABI || api->spec_size != sizeof(HemeSpec) ||
        !api->open || !api->close || !api->append || !api->update ||
        !api->forward || !api->train || !api->write || !api->read ||
        !api->set_options || !api->device_count || !api->device_info) {
        dlclose(lib);
        return HE_ABI;
    }
    *out_lib = lib;
    *out_api = api;
    return HE_OK;
}

int heme_open(const char *path, int32_t device, uint64_t count, uint64_t *handle) {
    void *lib = NULL;
    const HemeApi *api = NULL;
    int status = load_api(path, &lib, &api);
    if (status != HE_OK) return status;
    Session *s = calloc(1, sizeof(*s));
    if (!s) {
        dlclose(lib);
        return HE_ALLOC;
    }
    status = api->open(device, count, &s->context);
    if (status != HE_OK) {
        free(s);
        dlclose(lib);
        return status;
    }
    s->library = lib;
    s->api = api;
    *handle = (uintptr_t)s;
    return HE_OK;
}

void heme_close(uint64_t handle) {
    Session *s = (Session *)(uintptr_t)handle;
    s->api->close(s->context);
    dlclose(s->library);
    free(s);
}

int heme_set_options(uint64_t handle, uint32_t math_mode, uint32_t enable_buffer_pool) {
    Session *s = (Session *)(uintptr_t)handle;
    HemeSessionOptions opts;
    opts.math_mode = math_mode;
    opts.enable_buffer_pool = enable_buffer_pool;
    return s->api->set_options(s->context, &opts);
}

int heme_append(uint64_t handle, const HemeSpec *op, const float *data, size_t size) {
    Session *s = (Session *)(uintptr_t)handle;
    return s->api->append(s->context, op, data, size);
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

int heme_device_count(const char *path, int32_t *out) {
    void *lib = NULL;
    const HemeApi *api = NULL;
    int status = load_api(path, &lib, &api);
    if (status != HE_OK) return status;
    status = api->device_count(out);
    dlclose(lib);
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
    void *lib = NULL;
    const HemeApi *api = NULL;
    int status = load_api(path, &lib, &api);
    if (status != HE_OK) return status;
    HemeDeviceInfo info;
    memset(&info, 0, sizeof(info));
    status = api->device_info(device, &info);
    dlclose(lib);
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
