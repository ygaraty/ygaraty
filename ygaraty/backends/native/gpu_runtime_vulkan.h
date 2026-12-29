#ifndef YGARATY_GPU_RUNTIME_VULKAN_H
#define YGARATY_GPU_RUNTIME_VULKAN_H

#if !defined(VK_NULL_HANDLE)
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#else
#include "qwen4_vk_min.h"
#endif
#endif

#include "gpu_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkPhysicalDeviceMemoryProperties mem_props;
} YGVulkanHandles;

void yg_gpu_vk_handles(YGGpuDevice *dev, YGVulkanHandles *out);

#ifdef __cplusplus
}
#endif

#endif /* YGARATY_GPU_RUNTIME_VULKAN_H */
