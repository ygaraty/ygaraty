// Direct Vulkan implementation of the packed stage's synchronous command batches.
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#else
#include "vulkan_min.h"
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" {
#include "../stage_commands.h"
}
namespace {
void require(bool ok, const char *msg) {
    if (!ok) { std::fprintf(stderr, "Vulkan: %s\n", msg); std::exit(1); }
}
void check(VkResult r, const char *msg) {
    if (r != VK_SUCCESS) { std::fprintf(stderr, "Vulkan: %s (%d)\n", msg, r); std::exit(1); }
}
struct Buffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void *mapped{};
    uint32_t size{};
};
struct Pipeline {
    VkPipeline pipeline{};
    VkPipelineLayout layout{};
    VkDescriptorSetLayout set{};
    std::vector<VkDescriptorType> types;
};
struct Binding { VkDescriptorSet set; uint32_t pipeline; };
}

struct Stage {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer command{};
    VkFence fence{};
    std::vector<Buffer> buffers{1};
    std::vector<uint32_t> freeBuffers;
    std::vector<Pipeline> pipelines{1};
    std::vector<Binding> bindings{1};
    std::vector<VkDescriptorPool> descriptors;
};

extern "C" Stage *yg_open(void) {
    auto *s = new Stage;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Ygaraty"; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo inst{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    inst.pApplicationInfo = &app;
    check(vkCreateInstance(&inst, nullptr, &s->instance), "create instance");
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(s->instance, &count, nullptr), "enumerate devices");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(s->instance, &count, devices.data()), "enumerate devices");
    uint32_t family = 0;
    for (auto gpu : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpu, &p);
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues.data());
        for (uint32_t i = 0; i < count; i++) {
            if (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                s->physical = gpu; s->props = p; family = i; break;
            }
        }
        if (s->physical) break;
    }
    require(s->physical, "no hardware compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueFamilyIndex = family; queue.queueCount = 1; queue.pQueuePriorities = &priority;
    VkPhysicalDeviceFeatures features{};
    features.robustBufferAccess = VK_TRUE;
    VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device.pQueueCreateInfos = &queue; device.queueCreateInfoCount = 1; device.pEnabledFeatures = &features;
    check(vkCreateDevice(s->physical, &device, nullptr, &s->device), "create device");
    vkGetPhysicalDeviceMemoryProperties(s->physical, &s->memory);
    vkGetDeviceQueue(s->device, family, 0, &s->queue);
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.queueFamilyIndex = family; pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    check(vkCreateCommandPool(s->device, &pool, nullptr, &s->pool), "create command pool");
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = s->pool; alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; alloc.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(s->device, &alloc, &s->command), "allocate command buffer");
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(s->device, &fence, nullptr, &s->fence), "create fence");
    return s;
}

extern "C" void yg_name(Stage *s, char out[256]) { std::snprintf(out, 256, "%s", s->props.deviceName); }
extern "C" void yg_limits(Stage *s, uint64_t out[6]) {
    const auto &l = s->props.limits;
    out[0] = out[1] = l.maxStorageBufferRange; out[2] = l.maxPerStageDescriptorStorageBuffers;
    out[3] = l.maxComputeSharedMemorySize; out[4] = l.maxComputeWorkGroupInvocations; out[5] = 0;
}
extern "C" uint32_t yg_buffer(Stage *s, uint32_t size, uint32_t usage) {
    Buffer b{}; b.size = size;
    VkBufferCreateInfo desc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    desc.size = size;
    desc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (usage & 64) desc.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (usage & 128) desc.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    check(vkCreateBuffer(s->device, &desc, nullptr, &b.buffer), "create buffer");
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(s->device, b.buffer, &req);
    // Host-coherent allocations are directly accessible to the integrated Radeon GPU.
    const auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkDeviceSize largest = 0;
    VkMemoryAllocateInfo mem{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mem.allocationSize = req.size;
    for (uint32_t i = 0; i < s->memory.memoryTypeCount; i++) {
        auto t = s->memory.memoryTypes[i];
        auto capacity = s->memory.memoryHeaps[t.heapIndex].size;
        if ((req.memoryTypeBits & (1u << i)) && (t.propertyFlags & flags) == flags && capacity > largest) {
            largest = capacity; mem.memoryTypeIndex = i;
        }
    }
    require(largest >= req.size, "no suitable coherent memory heap");
    check(vkAllocateMemory(s->device, &mem, nullptr, &b.memory), "allocate buffer memory");
    check(vkBindBufferMemory(s->device, b.buffer, b.memory, 0), "bind memory");
    check(vkMapMemory(s->device, b.memory, 0, req.size, 0, &b.mapped), "map buffer");
    std::memset(b.mapped, 0, size);
    if (s->freeBuffers.empty()) { s->buffers.push_back(b); return s->buffers.size()-1; }
    auto id = s->freeBuffers.back(); s->freeBuffers.pop_back(); s->buffers[id] = b; return id;
}
extern "C" void yg_release_buffer(Stage *s, uint32_t id) {
    auto &b = s->buffers.at(id);
    vkUnmapMemory(s->device, b.memory);
    vkDestroyBuffer(s->device, b.buffer, nullptr);
    vkFreeMemory(s->device, b.memory, nullptr);
    b = {}; s->freeBuffers.push_back(id);
}
extern "C" int yg_write(Stage *s, uint32_t id, uint32_t off, const void *data, uint32_t bytes) {
    auto &b = s->buffers.at(id);
    if (uint64_t(off) + bytes > b.size) return 0;
    std::memcpy(static_cast<char *>(b.mapped) + off, data, bytes); return 1;
}
extern "C" int yg_map(Stage *s, uint32_t id, void *out, uint32_t bytes) {
    auto &b = s->buffers.at(id);
    if (bytes > b.size) return 0;
    std::memcpy(out, b.mapped, bytes); return 1;
}
extern "C" int yg_wait(Stage *) { return 1; } // Every submission completes before returning.

extern "C" uint32_t yg_spirv(Stage *s, const uint32_t *words, size_t count, const char *entry,
                             const uint32_t *uniforms, uint32_t slots) {
    Pipeline p;
    std::vector<VkDescriptorSetLayoutBinding> bindings(slots);
    for (uint32_t i = 0; i < slots; i++) {
        auto type = uniforms[i] ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i] = {i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        p.types.push_back(type);
    }
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = slots; layout.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(s->device, &layout, nullptr, &p.set), "create descriptor layout");
    VkPushConstantRange pushRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1; pl.pSetLayouts = &p.set;
    pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pushRange;
    check(vkCreatePipelineLayout(s->device, &pl, nullptr, &p.layout), "create pipeline layout");
    VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader.codeSize = count * sizeof(*words); shader.pCode = words;
    VkShaderModule module;
    check(vkCreateShaderModule(s->device, &shader, nullptr, &module), "load SPIR-V");
    VkComputePipelineCreateInfo compute{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    compute.layout = p.layout;
    compute.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    compute.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    compute.stage.module = module; compute.stage.pName = entry;
    check(vkCreateComputePipelines(s->device, VK_NULL_HANDLE, 1, &compute, nullptr, &p.pipeline), "create compute pipeline");
    vkDestroyShaderModule(s->device, module, nullptr);
    s->pipelines.push_back(std::move(p)); return s->pipelines.size()-1;
}

extern "C" uint32_t yg_bind(Stage *s, uint32_t pid, const uint32_t *triples, uint32_t n) {
    const Pipeline &p = s->pipelines.at(pid);
    require(n == p.types.size(), "descriptor count mismatch");
    constexpr uint32_t block = 128;
    if ((s->bindings.size()-1) % block == 0) {
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, block*32}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, block*32}};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = block; info.poolSizeCount = 2; info.pPoolSizes = sizes;
        VkDescriptorPool pool;
        check(vkCreateDescriptorPool(s->device, &info, nullptr, &pool), "create descriptor pool");
        s->descriptors.push_back(pool);
    }
    Binding binding{}; binding.pipeline = pid;
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = s->descriptors.back(); alloc.descriptorSetCount = 1; alloc.pSetLayouts = &p.set;
    check(vkAllocateDescriptorSets(s->device, &alloc, &binding.set), "allocate descriptor set");
    std::vector<VkDescriptorBufferInfo> desc(n);
    std::vector<VkWriteDescriptorSet> writes(n);
    for (uint32_t i = 0; i < n; i++) {
        auto *v = triples + 3*i;
        auto &b = s->buffers.at(v[0]);
        require(v[2] && uint64_t(v[1])+v[2] <= b.size, "invalid descriptor range");
        desc[i] = {b.buffer, v[1], v[2]};
        auto &wr = writes[i]; wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr.dstSet = binding.set; wr.dstBinding = i; wr.descriptorCount = 1;
        wr.descriptorType = p.types[i]; wr.pBufferInfo = &desc[i];
    }
    vkUpdateDescriptorSets(s->device, n, writes.data(), 0, nullptr);
    s->bindings.push_back(binding); return s->bindings.size()-1;
}

static void compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &b, 0, nullptr, 0, nullptr);
}

static void barrier(VkCommandBuffer cmd, bool host) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = host ? VK_ACCESS_HOST_READ_BIT : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         host ? VK_PIPELINE_STAGE_HOST_BIT
                              : (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT),
                         0, 1, &b, 0, nullptr, 0, nullptr);
}
extern "C" int yg_execute(Stage *s, const uint32_t *ops, uint32_t count, int timed, double *ms) {
    if (timed) return 0;
    *ms = 0;
    VkCommandBuffer cmd = s->command;
    check(vkResetCommandBuffer(cmd, 0), "reset command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");
    uint32_t push_buf[16] = {0};
    uint32_t push_words = 0;
    bool prev_compute = false;
    bool any_emitted = false;
    for (uint32_t i = 0; i < count; i++) {
        auto w = ops + 6*i;
        if (w[0] == YG_CMD_PUSH_4) {
            uint32_t off = w[1];
            if (off + 4 > 16) return 0;
            std::memcpy(push_buf + off, w + 2, 16);
            if (off + 4 > push_words) push_words = off + 4;
            continue;
        }
        bool is_direct_compute = (w[0] == YG_CMD_DISPATCH);
        if (any_emitted) {
            if (prev_compute && is_direct_compute) compute_barrier(cmd);
            else barrier(cmd, false);
        }
        any_emitted = true;
        prev_compute = is_direct_compute;
        if (w[0] == YG_CMD_DISPATCH || w[0] == YG_CMD_DISPATCH_INDIRECT) {
            auto b = s->bindings.at(w[1]); auto &p = s->pipelines.at(b.pipeline);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &b.set, 0, nullptr);
            if (push_words) {
                vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_words * 4, push_buf);
                push_words = 0;
            }
            if (w[0] == YG_CMD_DISPATCH) {
                vkCmdDispatch(cmd, w[2], w[3], w[4]);
            } else {
                vkCmdDispatchIndirect(cmd, s->buffers.at(w[2]).buffer, w[3]);
            }
        } else if (w[0] == YG_CMD_COPY) {
            VkBufferCopy region{w[3], w[4], w[5]};
            vkCmdCopyBuffer(cmd, s->buffers.at(w[1]).buffer, s->buffers.at(w[2]).buffer, 1, &region);
        } else if (w[0] == 2) {
            vkCmdFillBuffer(cmd, s->buffers.at(w[1]).buffer, w[2], w[3], 0);
        } else return 0;
    }
    barrier(cmd, true);
    check(vkEndCommandBuffer(cmd), "finish command buffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
    check(vkResetFences(s->device, 1, &s->fence), "reset fence");
    check(vkQueueSubmit(s->queue, 1, &submit, s->fence), "submit");
    check(vkWaitForFences(s->device, 1, &s->fence, VK_TRUE, UINT64_MAX), "wait for completion");
    return 1;
}
extern "C" void yg_close(Stage *s) {
    for (auto pool : s->descriptors) vkDestroyDescriptorPool(s->device, pool, nullptr);
    for (auto &p : s->pipelines) if (p.pipeline) {
        vkDestroyPipeline(s->device, p.pipeline, nullptr);
        vkDestroyPipelineLayout(s->device, p.layout, nullptr);
        vkDestroyDescriptorSetLayout(s->device, p.set, nullptr);
    }
    for (uint32_t i = 1; i < s->buffers.size(); i++) if (s->buffers[i].buffer) yg_release_buffer(s, i);
    vkDestroyFence(s->device, s->fence, nullptr);
    vkDestroyCommandPool(s->device, s->pool, nullptr);
    vkDestroyDevice(s->device, nullptr);
    vkDestroyInstance(s->instance, nullptr); delete s;
}
