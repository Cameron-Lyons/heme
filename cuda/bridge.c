// C11 dlopen/dlsym FFI bridge between Blood (`cuda/abi.blood`) and `libheme_cuda.so`.
#include "native/api.h"

#include <dlfcn.h>
#include <stdlib.h>

typedef struct {
    void *library;
    const HemeApi *api;
    void *context;
} Session;

int heme_open(const char *path, int32_t device, uint64_t count, uint64_t *handle) {
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return HE_LOAD;
    HemeEntry entry = (HemeEntry)dlsym(lib, "heme_backend_v1");
    const HemeApi *api = entry ? entry() : NULL;
    if (!api || api->abi != HEME_ABI || api->spec_size != sizeof(HemeSpec) ||
        !api->open || !api->close || !api->append || !api->update ||
        !api->forward || !api->train || !api->write || !api->read) {
        dlclose(lib);
        return HE_ABI;
    }
    Session *s = calloc(1, sizeof(*s));
    if (!s) {
        dlclose(lib);
        return HE_ALLOC;
    }
    int status = api->open(device, count, &s->context);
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
