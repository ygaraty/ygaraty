/* Unified Vulkan 1.2 implementation of Ygaraty's yg_gpu_* C ABI. */
#define _POSIX_C_SOURCE 200809L
#include "gpu_runtime_vulkan.h"
#ifndef VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
#define VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT 0x00000010u
#endif
#ifndef VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
#define VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU 1
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct YGGpuDevice {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    YGGpuDeviceInfo info;
};

struct YGGpuBuffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    size_t size;
};

void yg_gpu_vk_handles(YGGpuDevice *dev, YGVulkanHandles *out) {
    if (!dev || !out) return;
    out->instance = dev->instance;
    out->physical = dev->physical;
    out->device = dev->device;
    out->queue = dev->queue;
    out->queue_family = dev->queue_family;
    out->cmd_pool = dev->cmd_pool;
    out->cmd = dev->cmd;
    out->fence = dev->fence;
    out->mem_props = dev->mem_props;
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *props,
                         uint32_t bits, VkFlags flags) {
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        if ((bits & (1u << i)) &&
            ((props->memoryTypes[i].propertyFlags & flags) == flags)) {
            return (int)i;
        }
    }
    return -1;
}

YGGpuDevice *yg_gpu_open(void) {
    YGGpuDevice *dev = (YGGpuDevice *)calloc(1, sizeof(YGGpuDevice));
    if (!dev) return NULL;

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Ygaraty";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &dev->instance) != VK_SUCCESS) {
        free(dev);
        return NULL;
    }

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(dev->instance, &count, NULL);
    if (count == 0) {
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }
    VkPhysicalDevice *gpus = (VkPhysicalDevice *)calloc(count, sizeof(VkPhysicalDevice));
    if (!gpus) {
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }
    vkEnumeratePhysicalDevices(dev->instance, &count, gpus);

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    uint32_t chosen_qf = 0;
    VkPhysicalDeviceProperties chosen_props;
    memset(&chosen_props, 0, sizeof(chosen_props));

    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpus[i], &p);
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpus[i], &qcount, NULL);
        VkQueueFamilyProperties *qprops =
            (VkQueueFamilyProperties *)calloc(qcount ? qcount : 1, sizeof(VkQueueFamilyProperties));
        if (!qprops) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(gpus[i], &qcount, qprops);
        int compute_qf = -1;
        for (uint32_t q = 0; q < qcount; q++) {
            if (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_qf = (int)q;
                break;
            }
        }
        free(qprops);
        if (compute_qf < 0) continue;

        int is_hw = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                     p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        if (!chosen || (is_hw && chosen_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                        chosen_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
            (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
             chosen_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
            chosen = gpus[i];
            chosen_qf = (uint32_t)compute_qf;
            chosen_props = p;
        }
    }
    free(gpus);

    if (!chosen) {
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }

    dev->physical = chosen;
    dev->queue_family = chosen_qf;
    vkGetPhysicalDeviceMemoryProperties(dev->physical, &dev->mem_props);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = dev->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    int enable_f16 = 0;
#ifdef VK_VERSION_1_2
    VkPhysicalDevice16BitStorageFeatures avail16;
    memset(&avail16, 0, sizeof(avail16));
    avail16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceVulkan12Features avail12;
    memset(&avail12, 0, sizeof(avail12));
    avail12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    avail12.pNext = &avail16;
    VkPhysicalDeviceFeatures2 feat2;
    memset(&feat2, 0, sizeof(feat2));
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &avail12;
    vkGetPhysicalDeviceFeatures2(dev->physical, &feat2);
    enable_f16 = (avail16.storageBuffer16BitAccess && avail12.shaderFloat16) ? 1 : 0;

    VkPhysicalDevice16BitStorageFeatures req16;
    memset(&req16, 0, sizeof(req16));
    req16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    req16.storageBuffer16BitAccess = enable_f16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan12Features req12;
    memset(&req12, 0, sizeof(req12));
    req12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    req12.shaderFloat16 = enable_f16 ? VK_TRUE : VK_FALSE;
    req12.pNext = &req16;
#endif

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
#ifdef VK_VERSION_1_2
    dci.pNext = enable_f16 ? &req12 : NULL;
#endif
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (vkCreateDevice(dev->physical, &dci, NULL, &dev->device) != VK_SUCCESS) {
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }
    vkGetDeviceQueue(dev->device, dev->queue_family, 0, &dev->queue);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = dev->queue_family;
    if (vkCreateCommandPool(dev->device, &cpci, NULL, &dev->cmd_pool) != VK_SUCCESS) {
        vkDestroyDevice(dev->device, NULL);
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = dev->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(dev->device, &cbai, &dev->cmd) != VK_SUCCESS) {
        vkDestroyCommandPool(dev->device, dev->cmd_pool, NULL);
        vkDestroyDevice(dev->device, NULL);
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(dev->device, &fci, NULL, &dev->fence) != VK_SUCCESS) {
        vkDestroyCommandPool(dev->device, dev->cmd_pool, NULL);
        vkDestroyDevice(dev->device, NULL);
        vkDestroyInstance(dev->instance, NULL);
        free(dev);
        return NULL;
    }

    dev->info.backend = YG_BACKEND_VULKAN;
    snprintf(dev->info.device_name, sizeof(dev->info.device_name), "%s",
             chosen_props.deviceName[0] ? chosen_props.deviceName : "Vulkan GPU");
    dev->info.max_buffer_bytes = chosen_props.limits.maxStorageBufferRange;
    dev->info.max_storage_binding_bytes = chosen_props.limits.maxStorageBufferRange;
    dev->info.max_storage_buffers_per_stage = chosen_props.limits.maxPerStageDescriptorStorageBuffers;
    dev->info.max_shared_memory_bytes = chosen_props.limits.maxComputeSharedMemorySize;
    dev->info.max_workgroup_invocations = chosen_props.limits.maxComputeWorkGroupInvocations;
    dev->info.supports_fp16 = enable_f16 ? 1u : 0u;
    dev->info.supports_bf16 = 0u;
    return dev;
}

void yg_gpu_close(YGGpuDevice *dev) {
    if (!dev) return;
    if (dev->device) {
        if (dev->queue) vkQueueWaitIdle(dev->queue);
        if (dev->fence) vkDestroyFence(dev->device, dev->fence, NULL);
        if (dev->cmd_pool) vkDestroyCommandPool(dev->device, dev->cmd_pool, NULL);
        vkDestroyDevice(dev->device, NULL);
    }
    if (dev->instance) vkDestroyInstance(dev->instance, NULL);
    free(dev);
}

void yg_gpu_info(YGGpuDevice *dev, YGGpuDeviceInfo *out) {
    if (!dev || !out) return;
    *out = dev->info;
}

YGGpuBuffer *yg_gpu_alloc(YGGpuDevice *dev, size_t bytes, uint32_t usage) {
    if (!dev || !dev->device) return NULL;
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    YGGpuBuffer *buf = (YGGpuBuffer *)calloc(1, sizeof(YGGpuBuffer));
    if (!buf) return NULL;

    VkFlags vk_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (usage & YG_BUF_UNIFORM) {
        vk_usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    }

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_bytes;
    bci.usage = vk_usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev->device, &bci, NULL, &buf->buffer) != VK_SUCCESS) {
        free(buf);
        return NULL;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev->device, buf->buffer, &req);
    int idx = find_mem_type(&dev->mem_props, req.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (idx < 0) {
        vkDestroyBuffer(dev->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)idx;
    if (vkAllocateMemory(dev->device, &mai, NULL, &buf->memory) != VK_SUCCESS) {
        vkDestroyBuffer(dev->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }
    if (vkBindBufferMemory(dev->device, buf->buffer, buf->memory, 0) != VK_SUCCESS ||
        vkMapMemory(dev->device, buf->memory, 0, alloc_bytes, 0, &buf->mapped) != VK_SUCCESS) {
        vkFreeMemory(dev->device, buf->memory, NULL);
        vkDestroyBuffer(dev->device, buf->buffer, NULL);
        free(buf);
        return NULL;
    }
    buf->size = alloc_bytes;
    return buf;
}

void yg_gpu_free(YGGpuDevice *dev, YGGpuBuffer *buf) {
    if (!dev || !buf) return;
    if (buf->buffer) {
        vkUnmapMemory(dev->device, buf->memory);
        vkDestroyBuffer(dev->device, buf->buffer, NULL);
        vkFreeMemory(dev->device, buf->memory, NULL);
    }
    free(buf);
}

size_t yg_gpu_size(const YGGpuBuffer *buf) {
    return buf ? buf->size : 0;
}

void *yg_gpu_host_ptr(YGGpuBuffer *buf) {
    return buf ? buf->mapped : NULL;
}

int yg_gpu_upload(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                  const void *src, size_t bytes) {
    (void)dev;
    if (!buf || !buf->mapped) return -1;
    if (bytes == 0) return 0;
    if (offset + bytes > buf->size) return -2;
    if (src && (const uint8_t *)src != (const uint8_t *)buf->mapped + offset) {
        memcpy((uint8_t *)buf->mapped + offset, src, bytes);
    }
    return 0;
}

int yg_gpu_download(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                    void *dst, size_t bytes) {
    (void)dev;
    if (!buf || !buf->mapped) return -1;
    if (bytes == 0) return 0;
    if (offset + bytes > buf->size) return -2;
    if (dst && (uint8_t *)dst != (uint8_t *)buf->mapped + offset) {
        memcpy(dst, (const uint8_t *)buf->mapped + offset, bytes);
    }
    return 0;
}

int yg_gpu_sync(YGGpuDevice *dev) {
    if (!dev || !dev->device) return -1;
    return vkQueueWaitIdle(dev->queue) == VK_SUCCESS ? 0 : -1;
}

void *yg_gpu_native_device(YGGpuDevice *dev) {
    return dev ? (void *)&dev->device : NULL;
}

void *yg_gpu_native_queue(YGGpuDevice *dev) {
    return dev ? (void *)&dev->queue : NULL;
}

void *yg_gpu_native_buffer(YGGpuBuffer *buf) {
    return buf ? (void *)&buf->buffer : NULL;
}
