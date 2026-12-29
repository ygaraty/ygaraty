// Native Vulkan 1.2 single-command-buffer training runtime.
// Built on the unified yg_gpu_* ABI (gpu_runtime.h / gpu_runtime_vulkan.c).
#define _POSIX_C_SOURCE 200809L
#include "../gpu_runtime_vulkan.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Minimal descriptor-set ABI additions (keeps zero vulkan-headers dependency when using qwen4_vk_min.h).
#if !__has_include(<vulkan/vulkan.h>)
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7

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
#endif

typedef struct {
    YGGpuDevice *gpu;
    YGGpuDeviceInfo info;
    VkDevice dev;
    VkQueue queue;
    VkCommandBuffer cmd;
    VkFence fence;

    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipeLayout;
    VkDescriptorPool descPool;
    VkDescriptorSet descSet;

    VkPipeline psoPoint;
    VkPipeline psoRowFast;
    VkPipeline psoMatmulF32;
    VkPipeline psoMatmulF16;
    VkPipeline psoConv;

    YGGpuBuffer *arena;
    YGGpuBuffer *targets;
    YGGpuBuffer *fault;
} YGVkTrainContext;

static void update_descriptors(YGVkTrainContext *ctx) {
    if (!ctx->arena || !ctx->fault || !ctx->targets) return;
    VkBuffer arena_buf = *(VkBuffer *)yg_gpu_native_buffer(ctx->arena);
    VkBuffer fault_buf = *(VkBuffer *)yg_gpu_native_buffer(ctx->fault);
    VkBuffer targets_buf = *(VkBuffer *)yg_gpu_native_buffer(ctx->targets);
    VkDescriptorBufferInfo infos[3] = {
        {arena_buf, 0, VK_WHOLE_SIZE},
        {fault_buf, 0, VK_WHOLE_SIZE},
        {targets_buf, 0, VK_WHOLE_SIZE},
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

    ctx->gpu = yg_gpu_open();
    if (!ctx->gpu) goto fail;
    yg_gpu_info(ctx->gpu, &ctx->info);
    YGVulkanHandles vh;
    yg_gpu_vk_handles(ctx->gpu, &vh);
    ctx->dev = vh.device;
    ctx->queue = vh.queue;
    ctx->cmd = vh.cmd;
    ctx->fence = vh.fence;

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

    ctx->psoPoint = load_pipeline(ctx, spv_dir, "point_f32");
    ctx->psoRowFast = load_pipeline(ctx, spv_dir, "row_fast_f32");
    ctx->psoMatmulF32 = load_pipeline(ctx, spv_dir, "matmul_f32");
    ctx->psoMatmulF16 = load_pipeline(ctx, spv_dir, "matmul_f16");
    ctx->psoConv = load_pipeline(ctx, spv_dir, "conv_f32");
    if (!ctx->psoPoint || !ctx->psoRowFast || !ctx->psoMatmulF32 || !ctx->psoConv) goto fail;
    if (!ctx->psoMatmulF16) ctx->psoMatmulF16 = ctx->psoMatmulF32;

    ctx->fault = yg_gpu_alloc(ctx->gpu, 4096, YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE);
    if (!ctx->fault) goto fail;
    return ctx;

fail:
    yg_train_ctx_destroy(ctx);
    return NULL;
}

void yg_train_ctx_destroy(void *raw_ctx) {
    if (!raw_ctx) return;
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    if (ctx->gpu) {
        yg_gpu_sync(ctx->gpu);
        if (ctx->arena) yg_gpu_free(ctx->gpu, ctx->arena);
        if (ctx->targets) yg_gpu_free(ctx->gpu, ctx->targets);
        if (ctx->fault) yg_gpu_free(ctx->gpu, ctx->fault);
        if (ctx->psoPoint) vkDestroyPipeline(ctx->dev, ctx->psoPoint, NULL);
        if (ctx->psoRowFast) vkDestroyPipeline(ctx->dev, ctx->psoRowFast, NULL);
        if (ctx->psoMatmulF16 && ctx->psoMatmulF16 != ctx->psoMatmulF32)
            vkDestroyPipeline(ctx->dev, ctx->psoMatmulF16, NULL);
        if (ctx->psoMatmulF32) vkDestroyPipeline(ctx->dev, ctx->psoMatmulF32, NULL);
        if (ctx->psoConv) vkDestroyPipeline(ctx->dev, ctx->psoConv, NULL);
        if (ctx->descPool) vkDestroyDescriptorPool(ctx->dev, ctx->descPool, NULL);
        if (ctx->pipeLayout) vkDestroyPipelineLayout(ctx->dev, ctx->pipeLayout, NULL);
        if (ctx->dsl) vkDestroyDescriptorSetLayout(ctx->dev, ctx->dsl, NULL);
        yg_gpu_close(ctx->gpu);
    }
    free(ctx);
}

const char *yg_train_device_name(void *raw_ctx) {
    return ((YGVkTrainContext *)raw_ctx)->info.device_name;
}

YGGpuDevice *yg_train_gpu_device(void *raw_ctx) {
    return raw_ctx ? ((YGVkTrainContext *)raw_ctx)->gpu : NULL;
}

int yg_train_device_info(void *raw_ctx, YGGpuDeviceInfo *out) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    if (!ctx || !ctx->gpu || !out) return -1;
    yg_gpu_info(ctx->gpu, out);
    return 0;
}

int yg_train_upload_arena(void *raw_ctx, size_t offset, size_t count) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    if (!ctx || !ctx->gpu || !ctx->arena || count == 0) return 0;
    return yg_gpu_upload(ctx->gpu, ctx->arena, offset * sizeof(float), NULL, count * sizeof(float));
}

int yg_train_download_arena(void *raw_ctx, size_t offset, size_t count) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    if (!ctx || !ctx->gpu || !ctx->arena || count == 0) return 0;
    return yg_gpu_download(ctx->gpu, ctx->arena, offset * sizeof(float), NULL, count * sizeof(float));
}

float *yg_train_ensure_arena(void *raw_ctx, size_t num_floats) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    size_t bytes = num_floats * sizeof(float);
    if (bytes < 4096) bytes = 4096;
    if (!ctx->arena || yg_gpu_size(ctx->arena) < bytes) {
        if (ctx->arena) yg_gpu_free(ctx->gpu, ctx->arena);
        ctx->arena = yg_gpu_alloc(ctx->gpu, bytes, YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE);
        if (!ctx->arena) return NULL;
        update_descriptors(ctx);
    }
    return (float *)yg_gpu_host_ptr(ctx->arena);
}

uint32_t *yg_train_ensure_targets(void *raw_ctx, size_t num_u32) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    size_t bytes = num_u32 * sizeof(uint32_t);
    if (bytes < 4096) bytes = 4096;
    if (!ctx->targets || yg_gpu_size(ctx->targets) < bytes) {
        if (ctx->targets) yg_gpu_free(ctx->gpu, ctx->targets);
        ctx->targets = yg_gpu_alloc(ctx->gpu, bytes, YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE);
        if (!ctx->targets) return NULL;
        update_descriptors(ctx);
    }
    return (uint32_t *)yg_gpu_host_ptr(ctx->targets);
}

int yg_train_execute_ops(void *raw_ctx, const YGTrainOp *ops, uint32_t num_ops) {
    YGVkTrainContext *ctx = (YGVkTrainContext *)raw_ctx;
    if (!ctx || !ctx->arena || !ctx->targets) return -1;

    uint32_t *fault_ptr = (uint32_t *)yg_gpu_host_ptr(ctx->fault);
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
