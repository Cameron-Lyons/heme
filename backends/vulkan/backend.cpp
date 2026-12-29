// Vulkan 1.1 compute native ABI v3 backend for Heme.
// Reuses the validated schedule, buffer pool, and `Program<Runtime>` protocol from
// `../common/engine.hpp` and compiles SPIR-V shaders from `backends/vulkan/shaders/*.comp`.
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#else
#include "vk_abi.h"
#endif

#include "../common/engine.hpp"
#include "vulkan_shaders.inc"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define HEME_VK_HAS_MMAP 1
#else
#define HEME_VK_HAS_MMAP 0
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace heme {
namespace {

constexpr uint32_t kVkWgSize = 256u;
constexpr uint32_t kVkDescPoolSets = 2048u;

// Matches VkOpSpec in backends/vulkan/shaders/common.glsl (std430, 240 bytes).
struct VkOpSpec {
    uint32_t op;
    uint32_t count;
    uint32_t rows;
    uint32_t cols;
    uint32_t inner;
    uint32_t rank;
    uint32_t flags;
    uint32_t math_mode;
    uint32_t a_off;
    uint32_t b_off;
    uint32_t c_off;
    uint32_t out_off;
    uint32_t dims[HEME_RANK];
    uint32_t left[HEME_RANK];
    uint32_t right[HEME_RANK];
};

static_assert(sizeof(VkOpSpec) == (12 + 3 * HEME_RANK) * sizeof(uint32_t),
              "VkOpSpec layout must match common.glsl");

struct VkBufferEntry {
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    bool mmap_va = false;
};

inline bool find_compute_queue_family(VkPhysicalDevice pd, uint32_t &out_family,
                                      uint32_t &out_ts_bits) {
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, nullptr);
    if (qcount == 0) return false;
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qprops.data());

    // Prefer dedicated compute queue if present, else any compute-capable queue.
    uint32_t fallback = UINT32_MAX;
    uint32_t fallback_ts = 0;
    for (uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 && qprops[i].queueCount > 0) {
            if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                out_family = i;
                out_ts_bits = qprops[i].timestampValidBits;
                return true;
            }
            if (fallback == UINT32_MAX) {
                fallback = i;
                fallback_ts = qprops[i].timestampValidBits;
            }
        }
    }
    if (fallback != UINT32_MAX) {
        out_family = fallback;
        out_ts_bits = fallback_ts;
        return true;
    }
    return false;
}

inline VkResult create_vk_instance(VkInstance &out_inst) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Heme";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "HemeVulkan";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    return vkCreateInstance(&ci, nullptr, &out_inst);
}

inline bool enumerate_compute_devices(VkInstance inst, std::vector<VkPhysicalDevice> &out) {
    out.clear();
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(inst, &count, nullptr) != VK_SUCCESS || count == 0) {
        return true;
    }
    std::vector<VkPhysicalDevice> all(count);
    VkResult r = vkEnumeratePhysicalDevices(inst, &count, all.data());
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return false;
    all.resize(count);
    for (VkPhysicalDevice pd : all) {
        uint32_t qf = 0, ts = 0;
        if (find_compute_queue_family(pd, qf, ts)) {
            out.push_back(pd);
        }
    }
    return true;
}

inline uint64_t device_local_memory_bytes(const VkPhysicalDeviceMemoryProperties &mp) {
    uint64_t local = 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        total += static_cast<uint64_t>(mp.memoryHeaps[i].size);
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            local += static_cast<uint64_t>(mp.memoryHeaps[i].size);
        }
    }
    return local > 0 ? local : total;
}

struct Vulkan {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    uint32_t timestamp_valid_bits = 0;
    float timestamp_period = 0.0f;
    uint32_t max_wg_x = 65535u;
    uint32_t max_wg_y = 65535u;
    uint32_t max_wg_z = 65535u;
    VkPhysicalDeviceMemoryProperties mem_props{};

    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe_elementwise = VK_NULL_HANDLE;
    VkPipeline pipe_structural = VK_NULL_HANDLE;
    VkPipeline pipe_reduce = VK_NULL_HANDLE;
    VkPipeline pipe_softmax = VK_NULL_HANDLE;
    VkPipeline pipe_indexing = VK_NULL_HANDLE;
    VkPipeline pipe_gemm = VK_NULL_HANDLE;
    VkPipeline pipe_validate = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBuffer xfer_cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool cmd_in_flight = false;

    std::vector<VkDescriptorPool> desc_pools;
    size_t cur_pool_idx = 0;
    uint32_t cur_pool_used = 0;

    // Internal GPU buffers: op-spec array, validation flags/loss, host transfer staging.
    VkBuffer params_buf = VK_NULL_HANDLE;
    VkDeviceMemory params_mem = VK_NULL_HANDLE;
    VkOpSpec *params_mapped = nullptr;
    size_t params_cap = 0;
    uint32_t params_used = 0;

    VkBuffer invalid_buf = VK_NULL_HANDLE;
    VkDeviceMemory invalid_mem = VK_NULL_HANDLE;

    VkBuffer val_buf = VK_NULL_HANDLE;
    VkDeviceMemory val_mem = VK_NULL_HANDLE;
    uint32_t *val_mapped = nullptr;

    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    void *staging_mapped = nullptr;
    size_t staging_bytes = 0;

    std::vector<VkBufferEntry> buffers;
    uintptr_t synthetic_va = 0x100000000ULL;

    uint32_t math_mode = HE_MATH_PEDANTIC_F32;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        VkInstance inst = VK_NULL_HANDLE;
        if (create_vk_instance(inst) != VK_SUCCESS) {
            *out = 0;
            return HE_OK;
        }
        std::vector<VkPhysicalDevice> devs;
        const bool ok = enumerate_compute_devices(inst, devs);
        vkDestroyInstance(inst, nullptr);
        if (!ok) return HE_DEVICE;
        *out = static_cast<int32_t>(devs.size());
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        VkInstance inst = VK_NULL_HANDLE;
        if (create_vk_instance(inst) != VK_SUCCESS) return HE_DEVICE;
        std::vector<VkPhysicalDevice> devs;
        const bool ok = enumerate_compute_devices(inst, devs);
        if (!ok || ordinal < 0 || static_cast<size_t>(ordinal) >= devs.size()) {
            vkDestroyInstance(inst, nullptr);
            return HE_DEVICE;
        }
        VkPhysicalDevice pd = devs[static_cast<size_t>(ordinal)];
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceMemoryProperties mprops{};
        vkGetPhysicalDeviceProperties(pd, &props);
        vkGetPhysicalDeviceMemoryProperties(pd, &mprops);
        vkDestroyInstance(inst, nullptr);

        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_VULKAN;
        out->memory_bytes = device_local_memory_bytes(mprops);
        out->compute_major = VK_VERSION_MAJOR(props.apiVersion);
        out->compute_minor = VK_VERSION_MINOR(props.apiVersion);
        const char *src_name = props.deviceName[0] ? props.deviceName : "Vulkan Compute GPU";
        size_t nlen = 0;
        while (nlen + 1 < HEME_DEVICE_NAME_LEN && src_name[nlen] != '\0') ++nlen;
        std::memcpy(out->name, src_name, nlen);
        out->name[nlen] = '\0';
        return HE_OK;
    }

    // --- Memory helpers ---

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0 &&
                (mem_props.memoryTypes[i].propertyFlags & required) == required) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    int create_raw_buffer(size_t bytes, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags fallback,
                          VkBuffer &out_buf, VkDeviceMemory &out_mem,
                          VkMemoryPropertyFlags &out_actual_flags) const {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(bytes < 16 ? 16 : bytes);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &out_buf) != VK_SUCCESS) return HE_ALLOC;

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out_buf, &req);

        uint32_t mtype = find_memory_type(req.memoryTypeBits, preferred);
        if (mtype == UINT32_MAX && fallback != 0) {
            mtype = find_memory_type(req.memoryTypeBits, fallback);
        }
        if (mtype == UINT32_MAX) {
            vkDestroyBuffer(device, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            return HE_ALLOC;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mtype;
        if (vkAllocateMemory(device, &mai, nullptr, &out_mem) != VK_SUCCESS) {
            // If preferred allocation (e.g. small ReBAR heap) ran out of memory, retry fallback.
            if (fallback != 0 && fallback != preferred) {
                const uint32_t fb_type = find_memory_type(req.memoryTypeBits, fallback);
                if (fb_type != UINT32_MAX && fb_type != mtype) {
                    mai.memoryTypeIndex = fb_type;
                    if (vkAllocateMemory(device, &mai, nullptr, &out_mem) == VK_SUCCESS) {
                        mtype = fb_type;
                        goto bind_mem;
                    }
                }
            }
            vkDestroyBuffer(device, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            return HE_ALLOC;
        }

    bind_mem:
        if (vkBindBufferMemory(device, out_buf, out_mem, 0) != VK_SUCCESS) {
            vkFreeMemory(device, out_mem, nullptr);
            vkDestroyBuffer(device, out_buf, nullptr);
            out_mem = VK_NULL_HANDLE;
            out_buf = VK_NULL_HANDLE;
            return HE_ALLOC;
        }
        out_actual_flags = mem_props.memoryTypes[mtype].propertyFlags;
        return HE_OK;
    }

    int ensure_staging(size_t bytes) {
        const size_t need = bytes < 256 ? 256 : bytes;
        if (staging_bytes >= need && staging_buf != VK_NULL_HANDLE) return HE_OK;
        HE_TRY(sync());
        if (staging_buf != VK_NULL_HANDLE) {
            if (staging_mapped) vkUnmapMemory(device, staging_mem);
            vkDestroyBuffer(device, staging_buf, nullptr);
            vkFreeMemory(device, staging_mem, nullptr);
            staging_buf = VK_NULL_HANDLE;
            staging_mem = VK_NULL_HANDLE;
            staging_mapped = nullptr;
            staging_bytes = 0;
        }
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(need,
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 host_vis, host_vis, staging_buf, staging_mem, actual));
        if (vkMapMemory(device, staging_mem, 0, VK_WHOLE_SIZE, 0, &staging_mapped) != VK_SUCCESS) {
            return HE_ALLOC;
        }
        staging_bytes = need;
        return HE_OK;
    }

    int ensure_params_capacity(size_t needed_specs) {
        const size_t need = needed_specs < 64 ? 64 : needed_specs;
        if (params_cap >= need && params_buf != VK_NULL_HANDLE) return HE_OK;
        HE_TRY(sync());
        if (params_buf != VK_NULL_HANDLE) {
            if (params_mapped) vkUnmapMemory(device, params_mem);
            vkDestroyBuffer(device, params_buf, nullptr);
            vkFreeMemory(device, params_mem, nullptr);
            params_buf = VK_NULL_HANDLE;
            params_mem = VK_NULL_HANDLE;
            params_mapped = nullptr;
            params_cap = 0;
        }
        size_t new_cap = 512;
        while (new_cap < need) new_cap *= 2;
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(new_cap * sizeof(VkOpSpec),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis,
                                 host_vis, params_buf, params_mem, actual));
        void *mapped = nullptr;
        if (vkMapMemory(device, params_mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
            return HE_ALLOC;
        }
        params_mapped = static_cast<VkOpSpec *>(mapped);
        params_cap = new_cap;
        return HE_OK;
    }

    int create_compute_pipeline(const uint32_t *code, size_t code_bytes, VkPipeline &out_pipe) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code_bytes;
        smci.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) return HE_DEVICE;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pipe_layout;

        const VkResult r =
            vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_pipe);
        vkDestroyShaderModule(device, mod, nullptr);
        return r == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int grow_descriptor_pool() {
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = kVkDescPoolSets * 5u;

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kVkDescPoolSets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_size;

        VkDescriptorPool pool = VK_NULL_HANDLE;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &pool) != VK_SUCCESS) return HE_ALLOC;
        desc_pools.push_back(pool);
        return HE_OK;
    }

    // --- Lifecycle ---

    int init(int32_t ordinal) {
        if (create_vk_instance(instance) != VK_SUCCESS) return HE_DEVICE;
        std::vector<VkPhysicalDevice> devs;
        if (!enumerate_compute_devices(instance, devs) ||
            ordinal < 0 || static_cast<size_t>(ordinal) >= devs.size()) {
            return HE_DEVICE;
        }
        phys = devs[static_cast<size_t>(ordinal)];
        if (!find_compute_queue_family(phys, queue_family, timestamp_valid_bits)) {
            return HE_DEVICE;
        }

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        timestamp_period = props.limits.timestampPeriod;
        max_wg_x = props.limits.maxComputeWorkGroupCount[0];
        max_wg_y = props.limits.maxComputeWorkGroupCount[1];
        max_wg_z = props.limits.maxComputeWorkGroupCount[2];
        if (max_wg_x == 0) max_wg_x = 65535u;
        if (max_wg_y == 0) max_wg_y = 65535u;
        if (max_wg_z == 0) max_wg_z = 65535u;

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) return HE_DEVICE;
        vkGetDeviceQueue(device, queue_family, 0, &queue);

        // Shared descriptor set layout: bindings 0..4 (buf_a, buf_b, buf_c, buf_out, params_buf).
        VkDescriptorSetLayoutBinding bindings[5]{};
        for (uint32_t b = 0; b < 5; ++b) {
            bindings[b].binding = b;
            bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 5;
        dslci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) {
            return HE_DEVICE;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(uint32_t);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &desc_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
            return HE_DEVICE;
        }

        HE_TRY(create_compute_pipeline(kVkShader_elementwise, kVkShader_elementwise_size, pipe_elementwise));
        HE_TRY(create_compute_pipeline(kVkShader_structural, kVkShader_structural_size, pipe_structural));
        HE_TRY(create_compute_pipeline(kVkShader_reduce, kVkShader_reduce_size, pipe_reduce));
        HE_TRY(create_compute_pipeline(kVkShader_softmax, kVkShader_softmax_size, pipe_softmax));
        HE_TRY(create_compute_pipeline(kVkShader_indexing, kVkShader_indexing_size, pipe_indexing));
        HE_TRY(create_compute_pipeline(kVkShader_gemm, kVkShader_gemm_size, pipe_gemm));
        HE_TRY(create_compute_pipeline(kVkShader_validate, kVkShader_validate_size, pipe_validate));

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) return HE_DEVICE;

        VkCommandBuffer cbs[2]{};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 2;
        if (vkAllocateCommandBuffers(device, &cbai, cbs) != VK_SUCCESS) return HE_DEVICE;
        cmd = cbs[0];
        xfer_cmd = cbs[1];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) return HE_DEVICE;

        if (timestamp_period > 0.0f && timestamp_valid_bits > 0) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2;
            if (vkCreateQueryPool(device, &qpci, nullptr, &query_pool) != VK_SUCCESS) {
                query_pool = VK_NULL_HANDLE;
            }
        }

        HE_TRY(grow_descriptor_pool());
        HE_TRY(ensure_params_capacity(512));

        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(16,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host_vis,
                                 invalid_buf, invalid_mem, actual));
        HE_TRY(create_raw_buffer(16,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis, host_vis,
                                 val_buf, val_mem, actual));
        void *vm = nullptr;
        if (vkMapMemory(device, val_mem, 0, VK_WHOLE_SIZE, 0, &vm) != VK_SUCCESS) return HE_ALLOC;
        val_mapped = static_cast<uint32_t *>(vm);
        return HE_OK;
    }

    ~Vulkan() {
        if (device != VK_NULL_HANDLE) {
            (void)vkDeviceWaitIdle(device);
            for (auto &e : buffers) {
                if (e.mapped) vkUnmapMemory(device, e.memory);
#if HEME_VK_HAS_MMAP
                if (e.mmap_va && e.base) munmap(const_cast<uint8_t *>(e.base), e.bytes);
#endif
                if (e.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, e.buffer, nullptr);
                if (e.memory != VK_NULL_HANDLE) vkFreeMemory(device, e.memory, nullptr);
            }
            buffers.clear();
            if (staging_buf != VK_NULL_HANDLE) {
                if (staging_mapped) vkUnmapMemory(device, staging_mem);
                vkDestroyBuffer(device, staging_buf, nullptr);
                vkFreeMemory(device, staging_mem, nullptr);
            }
            if (val_buf != VK_NULL_HANDLE) {
                if (val_mapped) vkUnmapMemory(device, val_mem);
                vkDestroyBuffer(device, val_buf, nullptr);
                vkFreeMemory(device, val_mem, nullptr);
            }
            if (invalid_buf != VK_NULL_HANDLE) {
                vkDestroyBuffer(device, invalid_buf, nullptr);
                vkFreeMemory(device, invalid_mem, nullptr);
            }
            if (params_buf != VK_NULL_HANDLE) {
                if (params_mapped) vkUnmapMemory(device, params_mem);
                vkDestroyBuffer(device, params_buf, nullptr);
                vkFreeMemory(device, params_mem, nullptr);
            }
            for (VkDescriptorPool p : desc_pools) {
                if (p != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, p, nullptr);
            }
            desc_pools.clear();
            if (query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(device, query_pool, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, cmd_pool, nullptr);
            if (pipe_validate != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_validate, nullptr);
            if (pipe_gemm != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_gemm, nullptr);
            if (pipe_indexing != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_indexing, nullptr);
            if (pipe_softmax != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_softmax, nullptr);
            if (pipe_reduce != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_reduce, nullptr);
            if (pipe_structural != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_structural, nullptr);
            if (pipe_elementwise != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_elementwise, nullptr);
            if (pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipe_layout, nullptr);
            if (desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, desc_layout, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }

    int activate() { return device != VK_NULL_HANDLE ? HE_OK : HE_DEVICE; }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->enable_buffer_pool > 1) return HE_INVALID;
        if (opt->math_mode > HE_MATH_BF16 || opt->storage_dtype != HE_DTYPE_F32) {
            return HE_UNSUPPORTED;
        }
        if (opt->math_mode != math_mode) {
            HE_TRY(sync());
            math_mode = opt->math_mode;
        }
        return HE_OK;
    }

    int allocate_bytes(void **, size_t) { return HE_UNSUPPORTED; }
    void release_bytes(void *) {}
    int write_bytes(void *, const uint8_t *, size_t) { return HE_UNSUPPORTED; }
    int read_bytes(const void *, uint8_t *, size_t) { return HE_UNSUPPORTED; }
    int register_custom_op(const char *, HemeCustomOpFn, void *, uint64_t *) {
        return HE_UNSUPPORTED;
    }
    static int comm_unique_id(uint8_t *, size_t *) { return HE_UNSUPPORTED; }
    int comm_init_rank(int32_t, int32_t, const uint8_t *, size_t, void **) {
        return HE_UNSUPPORTED;
    }
    static int comm_destroy(void *) { return HE_UNSUPPORTED; }
    static int collective_allreduce(void *, Vulkan **, void *const *, const uint64_t *,
                                    const uint32_t *, size_t, size_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_broadcast(void *, Vulkan **, void **, size_t, uint64_t,
                                    uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_allgather(void *, Vulkan **, void *const *, void **, size_t,
                                    uint64_t, uint64_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_reduce_scatter(void *, Vulkan **, void *const *, void **, size_t,
                                         uint64_t, uint64_t, uint32_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_alltoall(void *, Vulkan **, void *const *, void **, size_t,
                                   uint64_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    int collective_p2p_send(void *, const void *, uint64_t, uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }
    int collective_p2p_recv(void *, void *, uint64_t, uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }

    void set_pool_active(bool) {}
    void invalidate_caches() { (void)sync(); }

    int sync() {
        if (!cmd_in_flight) return HE_OK;
        const VkResult r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        cmd_in_flight = false;
        return r == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    // --- Buffer registry (unified memory or device-local + staging) ---

    int allocate(float **ptr, size_t n) {
        if (!ptr) return HE_INVALID;
        if (n > SIZE_MAX / sizeof(float)) return HE_ALLOC;
        const size_t bytes = n == 0 ? 16 : n * sizeof(float);

        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        // Priority 1: unified/ReBAR DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (zero-copy).
        // Priority 2: dedicated DEVICE_LOCAL (full VRAM bandwidth with staging read/write).
        // Priority 3: HOST_VISIBLE | HOST_COHERENT fallback.
        int rc = create_raw_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf, mem, actual);
        if (rc != HE_OK) {
            HE_TRY(create_raw_buffer(bytes, usage, host_vis, host_vis, buf, mem, actual));
        }

        VkBufferEntry entry{};
        entry.bytes = bytes;
        entry.buffer = buf;
        entry.memory = mem;

        if ((actual & host_vis) == host_vis) {
            if (vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &entry.mapped) != VK_SUCCESS) {
                vkDestroyBuffer(device, buf, nullptr);
                vkFreeMemory(device, mem, nullptr);
                return HE_ALLOC;
            }
            entry.base = static_cast<const uint8_t *>(entry.mapped);
        } else {
#if HEME_VK_HAS_MMAP
            void *va = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (va == MAP_FAILED) {
                vkDestroyBuffer(device, buf, nullptr);
                vkFreeMemory(device, mem, nullptr);
                return HE_ALLOC;
            }
            entry.base = static_cast<const uint8_t *>(va);
            entry.mmap_va = true;
#else
            const size_t aligned = (bytes + 63u) & ~size_t(63u);
            entry.base = reinterpret_cast<const uint8_t *>(synthetic_va);
            synthetic_va += aligned + 64u;
#endif
        }

        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), entry.base,
            [](const VkBufferEntry &e, const uint8_t *p) { return e.base < p; });
        buffers.insert(it, entry);
        *ptr = const_cast<float *>(reinterpret_cast<const float *>(entry.base));
        return HE_OK;
    }

    void release(float *ptr) {
        if (!ptr) return;
        const auto *base = reinterpret_cast<const uint8_t *>(ptr);
        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), base,
            [](const VkBufferEntry &e, const uint8_t *p) { return e.base < p; });
        if (it != buffers.end() && it->base == base) {
            if (it->mapped) vkUnmapMemory(device, it->memory);
#if HEME_VK_HAS_MMAP
            if (it->mmap_va && it->base) munmap(const_cast<uint8_t *>(it->base), it->bytes);
#endif
            if (it->buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, it->buffer, nullptr);
            if (it->memory != VK_NULL_HANDLE) vkFreeMemory(device, it->memory, nullptr);
            buffers.erase(it);
        }
    }

    bool resolve(const float *ptr, const VkBufferEntry *&out_entry, uint32_t &out_elem_off) const {
        if (!ptr || buffers.empty()) return false;
        const auto *p = reinterpret_cast<const uint8_t *>(ptr);
        auto it = std::upper_bound(
            buffers.begin(), buffers.end(), p,
            [](const uint8_t *addr, const VkBufferEntry &e) { return addr < e.base; });
        if (it == buffers.begin()) return false;
        --it;
        const size_t delta = static_cast<size_t>(p - it->base);
        if (delta >= it->bytes || (delta % sizeof(float)) != 0) return false;
        const size_t elems = delta / sizeof(float);
        if (elems > UINT32_MAX) return false;
        out_entry = &(*it);
        out_elem_off = static_cast<uint32_t>(elems);
        return true;
    }

    int submit_transfer(VkBuffer src, VkDeviceSize src_off,
                        VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize bytes) {
        HE_TRY(sync());
        if (vkResetCommandBuffer(xfer_cmd, 0) != VK_SUCCESS) return HE_DEVICE;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(xfer_cmd, &bi) != VK_SUCCESS) return HE_DEVICE;
        VkBufferCopy region{src_off, dst_off, bytes};
        vkCmdCopyBuffer(xfer_cmd, src, dst, 1, &region);
        if (vkEndCommandBuffer(xfer_cmd) != VK_SUCCESS) return HE_DEVICE;

        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) return HE_DEVICE;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &xfer_cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return HE_DEVICE;
        cmd_in_flight = true;
        return sync();
    }

    template <bool ToDevice>
    int transfer_host(float *dst, const float *src, size_t n) {
        HE_TRY(sync());
        if (n == 0) return HE_OK;
        const VkBufferEntry *entry = nullptr;
        uint32_t off = 0;
        if (!resolve(ToDevice ? dst : src, entry, off)) return HE_INVALID;
        const size_t byte_off = static_cast<size_t>(off) * sizeof(float);
        const size_t bytes = n * sizeof(float);
        if (entry->mapped) {
            if constexpr (ToDevice) {
                std::memcpy(static_cast<uint8_t *>(entry->mapped) + byte_off, src, bytes);
            } else {
                std::memcpy(dst, static_cast<const uint8_t *>(entry->mapped) + byte_off, bytes);
            }
            return HE_OK;
        }
        HE_TRY(ensure_staging(bytes));
        if constexpr (ToDevice) {
            std::memcpy(staging_mapped, src, bytes);
            return submit_transfer(staging_buf, 0, entry->buffer, byte_off, bytes);
        } else {
            HE_TRY(submit_transfer(entry->buffer, byte_off, staging_buf, 0, bytes));
            std::memcpy(dst, staging_mapped, bytes);
            return HE_OK;
        }
    }

    int write(float *dst, const float *src, size_t n) { return transfer_host<true>(dst, src, n); }
    int read(const float *src, float *dst, size_t n) { return transfer_host<false>(dst, src, n); }

    // --- Command buffer recording and compute dispatch ---

    int begin_batch(size_t max_dispatches) {
        HE_TRY(sync());
        HE_TRY(ensure_params_capacity(max_dispatches));
        for (VkDescriptorPool p : desc_pools) {
            if (vkResetDescriptorPool(device, p, 0) != VK_SUCCESS) return HE_DEVICE;
        }
        cur_pool_idx = 0;
        cur_pool_used = 0;
        params_used = 0;

        if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return HE_DEVICE;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int submit_batch() {
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return HE_DEVICE;
        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) return HE_DEVICE;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return HE_DEVICE;
        cmd_in_flight = true;
        return HE_OK;
    }

    void emit_barrier() {
        VkMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
    }

    int alloc_and_bind_desc(VkBuffer ba, VkBuffer bb, VkBuffer bc, VkBuffer bout,
                            VkDescriptorSet &out_set) {
        if (cur_pool_used >= kVkDescPoolSets) {
            ++cur_pool_idx;
            cur_pool_used = 0;
            if (cur_pool_idx >= desc_pools.size()) {
                HE_TRY(grow_descriptor_pool());
            }
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pools[cur_pool_idx];
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &desc_layout;
        if (vkAllocateDescriptorSets(device, &dsai, &out_set) != VK_SUCCESS) return HE_ALLOC;
        ++cur_pool_used;

        const VkBuffer bufs[5] = {ba, bb, bc, bout, params_buf};
        VkDescriptorBufferInfo binfo[5]{};
        VkWriteDescriptorSet writes[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            binfo[i].buffer = bufs[i];
            binfo[i].offset = 0;
            binfo[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = out_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &binfo[i];
        }
        vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
        return HE_OK;
    }

    int record_dispatch(VkPipeline pipe, VkBuffer ba, VkBuffer bb, VkBuffer bc, VkBuffer bout,
                        const VkOpSpec &spec, uint32_t gx, uint32_t gy, uint32_t gz) {
        if (params_used >= params_cap) return HE_ALLOC;
        const uint32_t idx = params_used++;
        params_mapped[idx] = spec;

        VkDescriptorSet ds = VK_NULL_HANDLE;
        HE_TRY(alloc_and_bind_desc(ba, bb, bc, bout, ds));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &ds, 0,
                                nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t),
                           &idx);
        vkCmdDispatch(cmd, gx, gy, gz);
        emit_barrier();
        return HE_OK;
    }

    uint32_t groups_1d(uint64_t work) const {
        if (work == 0) return 1u;
        const uint64_t g = (work + kVkWgSize - 1u) / kVkWgSize;
        return static_cast<uint32_t>(g > max_wg_x ? max_wg_x : g);
    }

    uint32_t groups_rows(uint64_t rows) const {
        if (rows == 0) return 1u;
        return static_cast<uint32_t>(rows > max_wg_x ? max_wg_x : rows);
    }

    static bool pack_spec(const HemeSpec &s, uint32_t mmode, uint32_t a_off, uint32_t b_off,
                          uint32_t c_off, uint32_t out_off, VkOpSpec &out) {
        if (s.count > UINT32_MAX || s.rows > UINT32_MAX || s.cols > UINT32_MAX ||
            s.inner > UINT32_MAX || s.rank > HEME_RANK || s.flags > UINT32_MAX) {
            return false;
        }
        std::memset(&out, 0, sizeof(out));
        out.op = static_cast<uint32_t>(s.op);
        out.count = static_cast<uint32_t>(s.count);
        out.rows = static_cast<uint32_t>(s.rows);
        out.cols = static_cast<uint32_t>(s.cols);
        out.inner = static_cast<uint32_t>(s.inner);
        out.rank = static_cast<uint32_t>(s.rank);
        out.flags = static_cast<uint32_t>(s.flags);
        out.math_mode = mmode;
        out.a_off = a_off;
        out.b_off = b_off;
        out.c_off = c_off;
        out.out_off = out_off;
        for (size_t d = 0; d < HEME_RANK; ++d) {
            if (s.dims[d] > UINT32_MAX || s.left[d] > UINT32_MAX || s.right[d] > UINT32_MAX) {
                return false;
            }
            out.dims[d] = static_cast<uint32_t>(s.dims[d]);
            out.left[d] = static_cast<uint32_t>(s.left[d]);
            out.right[d] = static_cast<uint32_t>(s.right[d]);
        }
        return true;
    }

    int encode_op(const HemeSpec &s, const float *a, const float *b, const float *c, float *out) {
        if (s.op >= HE_CAST) return HE_UNSUPPORTED;
        const VkBufferEntry *ea = nullptr, *eb = nullptr, *ec = nullptr, *eout = nullptr;
        uint32_t oa = 0, ob = 0, oc = 0, oout = 0;
        if (!resolve(a, ea, oa) || !resolve(out, eout, oout)) return HE_INVALID;
        VkBuffer ba = ea->buffer;
        VkBuffer bb = ba;
        VkBuffer bc = ba;
        if (has_b_operand(s.op)) {
            if (!resolve(b, eb, ob)) return HE_INVALID;
            bb = eb->buffer;
        }
        if (has_c_operand(s.op)) {
            if (!resolve(c, ec, oc)) return HE_INVALID;
            bc = ec->buffer;
        }

        VkOpSpec sp{};
        if (!pack_spec(s, math_mode, oa, ob, oc, oout, sp)) return HE_INVALID;

        if (s.op == HE_MATMUL) {
            const uint64_t gx = (s.cols + 15u) / 16u;
            const uint64_t gy = (s.rows + 15u) / 16u;
            const uint64_t batches = s.count / (s.rows * s.cols);
            if (gx > max_wg_x || gy > max_wg_y) return HE_INVALID;
            const uint32_t gz =
                static_cast<uint32_t>(batches > max_wg_z ? max_wg_z : (batches == 0 ? 1 : batches));
            return record_dispatch(pipe_gemm, ba, bb, bc, eout->buffer, sp,
                                   static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), gz);
        }
        if (s.op == HE_COPY || s.op == HE_GATHER || s.op == HE_SELECT ||
            s.op == HE_RAND_UNIFORM || is_unary_op(s.op) || is_binary_op(s.op)) {
            return record_dispatch(pipe_elementwise, ba, bb, bc, eout->buffer, sp,
                                   groups_1d(s.count), 1u, 1u);
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD || s.op == HE_SLICE ||
            s.op == HE_CONCAT || s.op == HE_PAD) {
            return record_dispatch(pipe_structural, ba, bb, bc, eout->buffer, sp,
                                   groups_1d(s.count), 1u, 1u);
        }
        if (is_reduce_op(s.op)) {
            return record_dispatch(pipe_reduce, ba, bb, bc, eout->buffer, sp,
                                   groups_rows(s.count), 1u, 1u);
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            return record_dispatch(pipe_softmax, ba, bb, bc, eout->buffer, sp,
                                   groups_rows(rows), 1u, 1u);
        }
        if (s.op == HE_GATHER_AXIS || s.op == HE_INDEX_SELECT) {
            return record_dispatch(pipe_indexing, ba, bb, bc, eout->buffer, sp,
                                   groups_1d(s.count), 1u, 1u);
        }
        if (s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD) {
            VkOpSpec cp = sp;
            cp.op = HE_COPY;
            HE_TRY(record_dispatch(pipe_elementwise, ba, ba, ba, eout->buffer, cp,
                                   groups_1d(s.count), 1u, 1u));
            const uint64_t work = s.rows * s.cols * s.inner;
            return record_dispatch(pipe_indexing, ba, bb, bc, eout->buffer, sp,
                                   groups_1d(work), 1u, 1u);
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            return record_dispatch(pipe_indexing, ba, bb, bc, eout->buffer, sp,
                                   groups_rows(slices), 1u, 1u);
        }
        return HE_INVALID;
    }

    // --- Schedule execution, profiling, validation, and collectives ---

    template <class Fn>
    int replay(ReplayKey, Fn &&fn) { return fn(); }

    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int execute_slots(const Slot *slots, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF) continue;
            const float *pb = has_b_operand(s.op) ? slots[s.b].data : nullptr;
            const float *pc = has_c_operand(s.op) ? slots[s.c].data : nullptr;
            HE_TRY(encode_op(s, slots[s.a].data, pb, pc, slots[i].data));
        }
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t) {
        HE_TRY(begin_batch(static_cast<size_t>(count) * 2u + 4u));
        HE_TRY(execute_slots(slots, count));
        return submit_batch();
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_forward(slots, count, 0);
    }

    int begin_profile(const Slot *, uint64_t) { return sync(); }

    int profile_step(const Slot *, uint64_t, const HemeSpec &s,
                     const float *a, const float *b, const float *c, float *out,
                     uint64_t *elapsed_ns) {
        HE_TRY(begin_batch(4u));
        const bool use_ts = (query_pool != VK_NULL_HANDLE);
        if (use_ts) {
            vkCmdResetQueryPool(cmd, query_pool, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        }
        HE_TRY(encode_op(s, a, b, c, out));
        if (use_ts) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
        }
        const auto t0 = std::chrono::steady_clock::now();
        HE_TRY(submit_batch());
        HE_TRY(sync());
        const auto t1 = std::chrono::steady_clock::now();

        uint64_t ns = 0;
        if (use_ts) {
            uint64_t ts[2]{0, 0};
            const VkResult qr = vkGetQueryPoolResults(
                device, query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (qr == VK_SUCCESS) {
                const uint64_t mask = timestamp_valid_bits >= 64u
                                          ? ~uint64_t(0)
                                          : ((uint64_t(1) << timestamp_valid_bits) - 1u);
                const uint64_t delta = (ts[1] - ts[0]) & mask;
                const double gpu_ns = static_cast<double>(delta) * static_cast<double>(timestamp_period);
                if (gpu_ns > 0.0) ns = static_cast<uint64_t>(gpu_ns + 0.5);
            }
        }
        if (ns == 0) {
            ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
        *elapsed_ns = ns;
        return HE_OK;
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        HE_TRY(begin_batch(static_cast<size_t>(size) * 2u + changes + 4u));
        vkCmdFillBuffer(cmd, invalid_buf, 0, sizeof(uint32_t), 0u);
        emit_barrier();
        HE_TRY(execute_slots(slots, size));

        for (size_t u = 0; u < changes; ++u) {
            const uint64_t src = updates[u].source;
            const VkBufferEntry *es = nullptr;
            uint32_t os = 0;
            if (!resolve(slots[src].data, es, os)) return HE_INVALID;
            const uint64_t cnt = slots[src].spec.count;
            if (cnt > UINT32_MAX) return HE_INVALID;
            VkOpSpec fp{};
            fp.op = 0u;
            fp.count = static_cast<uint32_t>(cnt);
            fp.b_off = os;
            fp.out_off = 0u;
            HE_TRY(record_dispatch(pipe_validate, invalid_buf, es->buffer, es->buffer, invalid_buf,
                                   fp, groups_1d(cnt), 1u, 1u));
        }

        const VkBufferEntry *eo = nullptr;
        uint32_t oo = 0;
        if (!resolve(slots[objective].data, eo, oo)) return HE_INVALID;
        VkOpSpec pp{};
        pp.op = 1u;
        pp.a_off = 0u;
        pp.b_off = oo;
        pp.out_off = 0u;
        HE_TRY(record_dispatch(pipe_validate, invalid_buf, eo->buffer, eo->buffer, val_buf,
                               pp, 1u, 1u, 1u));
        return submit_batch();
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        const uint32_t failed = val_mapped[0];
        const uint32_t loss_bits = val_mapped[1];
        std::memcpy(loss, &loss_bits, sizeof(float));
        return failed != 0u ? HE_NONFINITE : HE_OK;
    }

    static int allreduce_mean(Vulkan **, float **, size_t, uint64_t) {
        return HE_UNSUPPORTED;
    }
};

} // namespace
} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Vulkan>::api();
}
