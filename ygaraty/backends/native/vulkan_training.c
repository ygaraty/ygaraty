// Native Vulkan 1.2 single-command-buffer training runtime.
// Exports the exact same yg_train_* C ABI as metal_training.m.
#define _POSIX_C_SOURCE 200809L
#include "qwen4_vk_min.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Minimal descriptor-set ABI additions (keeps zero vulkan-headers dependency).
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU 1
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2

typedef struct {
    uint32_t binding, descriptorType, descriptorCount;
    VkFlags stageFlags;
    const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;
typedef struct {
    VkStructureType sType; const void *pNext; VkFlags flags;
    uint32_t bindingCount; const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;
typedef struct { uint32_t type, descriptorCount; } VkDescriptorPoolSize;
typedef struct {
    VkStructureType sType; const void *pNext; VkFlags flags;
    uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;
typedef struct {
    VkStructureType sType; const void *pNext;
    VkDescriptorPool descriptorPool; uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct {
    VkStructureType sType; const void *pNext;
    VkDescriptorSet dstSet; uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType;
    const void *pImageInfo; const VkDescriptorBufferInfo *pBufferInfo; const void *pTexelBufferView;
} VkWriteDescriptorSet;

VkResult vkCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
void vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, const void *);
VkResult vkCreateDescriptorPool(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
void vkDestroyDescriptorPool(VkDevice, VkDescriptorPool, const void *);
VkResult vkAllocateDescriptorSets(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
void vkUpdateDescriptorSets(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
void vkCmdBindDescriptorSets(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t offset;
    uint32_t stride;
} YGViewDesc;

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t op;
    YGViewDesc a;
    YGViewDesc b;
    YGViewDesc c;
    YGViewDesc dest;
    float p0;
    float p1;
    float p2;
    float p3;
    float p4;
    float p5;
    uint32_t count;
    uint32_t ignore_index;
    uint32_t targets_offset;
    uint32_t aux_index;
} YGPointDims;

typedef struct {
    uint32_t n;
    uint32_t ci;
    uint32_t h;
    uint32_t w;
    uint32_t co;
    uint32_t k;
    uint32_t op;
    uint32_t total;
    uint32_t a_offset;
    uint32_t b_offset;
    uint32_t bias_offset;
    uint32_t out_offset;
} YGConvDims;

// kind: 0 = point_f32, 1 = matmul_f32, 2 = matmul_f16, 3 = conv_f32
typedef struct {
    uint32_t kind;
    union {
        YGPointDims point;
        YGConvDims conv;
    } u;
} YGTrainOp;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
    size_t size;
} YGVkBuf;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qFamily;
    VkPhysicalDeviceMemoryProperties memProps;
    char deviceName[256];

    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipeLayout;
    VkDescriptorPool descPool;
    VkDescriptorSet descSet;
    VkCommandPool cmdPool;
    VkCommandBuffer cmd;
    VkFence fence;

    VkPipeline psoPoint;
    VkPipeline psoRowFast;
    VkPipeline psoMatmulF32;
    VkPipeline psoMatmulF16;
    VkPipeline psoConv;

    YGVkBuf arena;
    YGVkBuf targets;
    YGVkBuf fault;
} YGVkTrainContext;

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *props, uint32_t bits, VkFlags flags) {
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((props->memoryTypes[i].propertyFlags & flags) == flags)) {
            return (int)i;
        }
    }
    return -1;
}

static int alloc_buf(YGVkTrainContext *ctx, YGVkBuf *out, size_t size) {
    memset(out, 0, sizeof(*out));
    if (size < 4096) size = 4096;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->dev, out->buf, &req);
    int idx = find_mem_type(&ctx->memProps, req.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (idx < 0) return -1;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)idx,
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS) return -1;
    if (vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(ctx->dev, out->mem, 0, size, 0, &out->mapped) != VK_SUCCESS) return -1;
    out->size = size;
    return 0;
}

static void free_buf(YGVkTrainContext *ctx, YGVkBuf *b) {
    if (!b->buf) return;
    vkUnmapMemory(ctx->dev, b->mem);
    vkDestroyBuffer(ctx->dev, b->buf, NULL);
    vkFreeMemory(ctx->dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static void update_descriptors(YGVkTrainContext *ctx) {
    if (!ctx->arena.buf || !ctx->fault.buf || !ctx->targets.buf) return;
    VkDescriptorBufferInfo infos[3] = {
        {ctx->arena.buf, 0, VK_WHOLE_SIZE},
        {ctx->fault.buf, 0, VK_WHOLE_SIZE},
        {ctx->targets.buf, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet writes[3];
    for (int i = 0; i < 3; i++) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ctx->descSet,
            .dstBinding = (uint32_t)i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i],
        };
    }
    vkUpdateDescriptorSets(ctx->dev, 3, writes, 0, NULL);
}

static VkPipeline load_pipeline(YGVkTrainContext *ctx, const char *spv_dir, const char *name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.spv", spv_dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "vulkan_training: missing shader %s\n", path);
        return VK_NULL_HANDLE;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *code = (uint32_t *)malloc((size_t)len);
    if (!code || fread(code, 1, (size_t)len, f) != (size_t)len) {
        fclose(f);
        free(code);
        return VK_NULL_HANDLE;
    }
    fclose(f);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)len,
        .pCode = code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult rc = vkCreateShaderModule(ctx->dev, &smci, NULL, &mod);
    free(code);
    if (rc != VK_SUCCESS) return VK_NULL_HANDLE;

    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = ctx->pipeLayout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    rc = vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe);
    vkDestroyShaderModule(ctx->dev, mod, NULL);
    return (rc == VK_SUCCESS) ? pipe : VK_NULL_HANDLE;
}

void *yg_train_ctx_create(const char *spv_dir) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)calloc(1, sizeof(YGVkTrainContext));
    if (!ctx) return NULL;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ygaraty-vulkan-training",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) goto fail;

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &devCount, NULL);
    if (devCount == 0) goto fail;
    VkPhysicalDevice *devs = (VkPhysicalDevice *)malloc(devCount * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(ctx->instance, &devCount, devs);
    // Prefer discrete or integrated hardware GPU over software llvmpipe
    ctx->phys = devs[0];
    for (uint32_t i = 0; i < devCount; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            ctx->phys = devs[i];
            break;
        }
    }
    free(devs);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->phys, &props);
    snprintf(ctx->deviceName, sizeof(ctx->deviceName), "%s", props.deviceName);
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->memProps);

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qCount, NULL);
    VkQueueFamilyProperties *qProps = (VkQueueFamilyProperties *)malloc(qCount * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qCount, qProps);
    ctx->qFamily = UINT32_MAX;
    for (uint32_t i = 0; i < qCount; i++) {
        if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx->qFamily = i;
            break;
        }
    }
    free(qProps);
    if (ctx->qFamily == UINT32_MAX) goto fail;

    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .shaderFloat16 = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f12,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->qFamily,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    if (vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev) != VK_SUCCESS) {
        // Retry without shaderFloat16 feature if device lacks it
        dci.pNext = NULL;
        if (vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev) != VK_SUCCESS) goto fail;
    }
    vkGetDeviceQueue(ctx->dev, ctx->qFamily, 0, &ctx->queue);

    VkDescriptorSetLayoutBinding bindings[3];
    for (int i = 0; i < 3; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &ctx->dsl) != VK_SUCCESS) goto fail;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 128,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &ctx->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    if (vkCreatePipelineLayout(ctx->dev, &plci, NULL, &ctx->pipeLayout) != VK_SUCCESS) goto fail;

    VkDescriptorPoolSize poolSize = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &poolSize,
    };
    if (vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->descPool) != VK_SUCCESS) goto fail;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->descPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &ctx->dsl,
    };
    if (vkAllocateDescriptorSets(ctx->dev, &dsai, &ctx->descSet) != VK_SUCCESS) goto fail;

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->qFamily,
    };
    if (vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cmdPool) != VK_SUCCESS) goto fail;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmdPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(ctx->dev, &cbai, &ctx->cmd) != VK_SUCCESS) goto fail;

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(ctx->dev, &fci, NULL, &ctx->fence) != VK_SUCCESS) goto fail;

    ctx->psoPoint = load_pipeline(ctx, spv_dir, "point_f32");
    ctx->psoRowFast = load_pipeline(ctx, spv_dir, "row_fast_f32");
    ctx->psoMatmulF32 = load_pipeline(ctx, spv_dir, "matmul_f32");
    ctx->psoMatmulF16 = load_pipeline(ctx, spv_dir, "matmul_f16");
    ctx->psoConv = load_pipeline(ctx, spv_dir, "conv_f32");
    if (!ctx->psoPoint || !ctx->psoRowFast || !ctx->psoMatmulF32 || !ctx->psoConv) goto fail;
    if (!ctx->psoMatmulF16) ctx->psoMatmulF16 = ctx->psoMatmulF32;

    if (alloc_buf(ctx, &ctx->fault, 4096) != 0) goto fail;
    return ctx;

fail:
    free(ctx);
    return NULL;
}

void yg_train_ctx_destroy(void *raw_ctx) {
    if (!raw_ctx) return;
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    vkQueueWaitIdle(ctx->queue);
    free_buf(ctx, &ctx->arena);
    free_buf(ctx, &ctx->targets);
    free_buf(ctx, &ctx->fault);
    if (ctx->psoPoint) vkDestroyPipeline(ctx->dev, ctx->psoPoint, NULL);
    if (ctx->psoRowFast) vkDestroyPipeline(ctx->dev, ctx->psoRowFast, NULL);
    if (ctx->psoMatmulF16 && ctx->psoMatmulF16 != ctx->psoMatmulF32)
        vkDestroyPipeline(ctx->dev, ctx->psoMatmulF16, NULL);
    if (ctx->psoMatmulF32) vkDestroyPipeline(ctx->dev, ctx->psoMatmulF32, NULL);
    if (ctx->psoConv) vkDestroyPipeline(ctx->dev, ctx->psoConv, NULL);
    if (ctx->fence) vkDestroyFence(ctx->dev, ctx->fence, NULL);
    if (ctx->cmdPool) vkDestroyCommandPool(ctx->dev, ctx->cmdPool, NULL);
    if (ctx->descPool) vkDestroyDescriptorPool(ctx->dev, ctx->descPool, NULL);
    if (ctx->pipeLayout) vkDestroyPipelineLayout(ctx->dev, ctx->pipeLayout, NULL);
    if (ctx->dsl) vkDestroyDescriptorSetLayout(ctx->dev, ctx->dsl, NULL);
    if (ctx->dev) vkDestroyDevice(ctx->dev, NULL);
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

const char *yg_train_device_name(void *raw_ctx) {
    return ((YGVkTrainContext *)raw_ctx)->deviceName;
}

float *yg_train_ensure_arena(void *raw_ctx, size_t num_floats) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    size_t bytes = num_floats * sizeof(float);
    if (bytes < 4096) bytes = 4096;
    if (!ctx->arena.buf || ctx->arena.size < bytes) {
        free_buf(ctx, &ctx->arena);
        if (alloc_buf(ctx, &ctx->arena, bytes) != 0) return NULL;
        update_descriptors(ctx);
    }
    return (float *)ctx->arena.mapped;
}

uint32_t *yg_train_ensure_targets(void *raw_ctx, size_t num_u32) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    size_t bytes = num_u32 * sizeof(uint32_t);
    if (bytes < 4096) bytes = 4096;
    if (!ctx->targets.buf || ctx->targets.size < bytes) {
        free_buf(ctx, &ctx->targets);
        if (alloc_buf(ctx, &ctx->targets, bytes) != 0) return NULL;
        update_descriptors(ctx);
    }
    return (uint32_t *)ctx->targets.mapped;
}

int yg_train_execute_ops(void *raw_ctx, const YGTrainOp *ops, uint32_t num_ops) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    if (!ctx || !ctx->arena.buf || !ctx->targets.buf) return -1;

    uint32_t *fault_ptr = (uint32_t *)ctx->fault.mapped;
    *fault_ptr = 0;

    VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };

    const uint32_t CHUNK = 2u;
    for (uint32_t start = 0; start < num_ops; start += CHUNK) {
        uint32_t end = start + CHUNK;
        if (end > num_ops) end = num_ops;

        vkResetCommandBuffer(ctx->cmd, 0);
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(ctx->cmd, &bi) != VK_SUCCESS) return -2;

        vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                ctx->pipeLayout, 0, 1, &ctx->descSet, 0, NULL);

        for (uint32_t i = start; i < end; i++) {
            const YGTrainOp *op = &ops[i];
            if (i > start) {
            vkCmdPipelineBarrier(ctx->cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &barrier, 0, NULL, 0, NULL);
        }
        if (op->kind == 0) {
            uint32_t total = op->u.point.m * op->u.point.n;
            if (total == 0) continue;
            uint32_t op_code = op->u.point.op;
            uint32_t fast_groups = 0;
            if (op_code == 8u || op_code == 14u) {
                fast_groups = 1u;
            } else if (op_code == 15u || op_code == 20u || (op_code == 21u && op->u.point.aux_index == 0u)) {
                fast_groups = op->u.point.m;
            } else if (op_code == 21u && op->u.point.aux_index == 1u) {
                fast_groups = (op->u.point.n + 255u) / 256u;
            } else if ((op_code == 25u || op_code == 26u) && op->u.point.count > 0u && op->u.point.count <= 2048u && op->u.point.aux_index > 0u && op->u.point.aux_index <= 64u) {
                uint32_t T = op->u.point.count;
                uint32_t Dh = op->u.point.aux_index;
                uint32_t D = (op_code == 25u) ? op->u.point.n : op->u.point.b.cols;
                fast_groups = (op->u.point.m / T) * (D / Dh);
            } else if ((op_code == 28u || op_code == 29u || op_code == 30u) && op->u.point.count > 0u && op->u.point.count <= 2048u && op->u.point.ignore_index > 0u && op->u.point.aux_index > 0u && op->u.point.aux_index <= 64u) {
                uint32_t Tq = op->u.point.count;
                uint32_t Tkv = op->u.point.ignore_index;
                uint32_t Dh = op->u.point.aux_index;
                uint32_t D = (op_code == 30u) ? op->u.point.a.cols : op->u.point.n;
                uint32_t B = (op_code == 30u) ? (op->u.point.m / Tkv) : (op->u.point.m / Tq);
                fast_groups = B * (D / Dh);
            }
            if (fast_groups > 0u) {
                vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->psoRowFast);
                vkCmdPushConstants(ctx->cmd, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(YGPointDims), &op->u.point);
                vkCmdDispatch(ctx->cmd, fast_groups, 1, 1);
            } else {
                vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->psoPoint);
                vkCmdPushConstants(ctx->cmd, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(YGPointDims), &op->u.point);
                vkCmdDispatch(ctx->cmd, (total + 63u) / 64u, 1, 1);
            }
        } else if (op->kind == 1 || op->kind == 2) {
            vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              op->kind == 2 ? ctx->psoMatmulF16 : ctx->psoMatmulF32);
            vkCmdPushConstants(ctx->cmd, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(YGPointDims), &op->u.point);
            uint32_t gx = (op->u.point.n + 63u) / 64u;
            uint32_t gy = (op->u.point.m + 63u) / 64u;
            vkCmdDispatch(ctx->cmd, gx, gy, 1);
        } else if (op->kind == 3) {
            uint32_t total = op->u.conv.total;
            if (total == 0) continue;
            vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->psoConv);
            vkCmdPushConstants(ctx->cmd, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(YGConvDims), &op->u.conv);
            vkCmdDispatch(ctx->cmd, (total + 63u) / 64u, 1, 1);
        }
    }

        if (vkEndCommandBuffer(ctx->cmd) != VK_SUCCESS) return -2;

        vkResetFences(ctx->dev, 1, &ctx->fence);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &ctx->cmd,
        };
        if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) return -2;
        if (vkWaitForFences(ctx->dev, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -2;
    }

    return (*fault_ptr == 0) ? 0 : -3;
}
