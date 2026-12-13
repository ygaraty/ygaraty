// Unified Native Vulkan 1.2/1.3 Compute Stage for Qwen4-35B-A3B (Linux / RADV).
// Runs all assigned layers (dense IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/BF16/F32,
// 4-stream HC, Layer-2 PLE, 30L Gated DeltaNet, 10L QSA Q8_0 KV, resident MoE,
// lm_head, argmax) inside ONE SINGLE VkCommandBuffer using 64-bit BDA push
// constants and wave32 subgroup reductions.
#define _POSIX_C_SOURCE 200809L
#include "qwen4_vk_min.h"
#include "qwen4_sampler.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define constant const
#include "qwen4_metal_iq_tables.h"
#undef constant

enum {
    MOE_IQ3_S = 0, MOE_IQ2_S = 1, MOE_IQ2_XS = 2, MOE_IQ2_XXS = 3,
    MOE_IQ1_M = 4, MOE_IQ1_S = 5, MOE_Q4_K = 6, MOE_IQ3_XXS = 7,
    MOE_KIND_COUNT = 8,
};
static const char *MOE_KIND_NAMES[MOE_KIND_COUNT] = {
    "IQ3_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S", "Q4_K", "IQ3_XXS"
};

enum {
    DENSE_IQ4_XS = 0, DENSE_Q4_K = 1, DENSE_Q5_K = 2, DENSE_Q6_K = 3,
    DENSE_Q8_0 = 4, DENSE_Q4_0 = 5, DENSE_BF16 = 6, DENSE_F32 = 7,
    DENSE_KIND_COUNT = 8,
};
static const char *DENSE_KIND_NAMES[DENSE_KIND_COUNT] = {
    "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "BF16", "F32"
};

static int parse_moe_kind(const char *s) {
    for (int i = 0; i < MOE_KIND_COUNT; i++) if (strcmp(s, MOE_KIND_NAMES[i]) == 0) return i;
    return -1;
}
static int parse_dense_kind(const char *s) {
    for (int i = 0; i < DENSE_KIND_COUNT; i++) if (strcmp(s, DENSE_KIND_NAMES[i]) == 0) return i;
    return -1;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceAddress addr;
    void *mapped;
    uint64_t size;
} VkBuf;

typedef struct {
    int kind;
    uint32_t rows, cols, rowBytes;
    VkBuf b;
} VkMat;

typedef struct {
    int index;
    bool recurrent, hasPle;
    VkBuf hcAttnNorm, hcFfnNorm;
    VkMat hcAttnDownInj, hcAttnUp, hcFfnDownInj, hcFfnUp;
    VkMat pleKey, pleValue;
    VkBuf pleNormKey, pleNormQuery, pleNormConv, pleConv1d;
    VkMat qkvGate, ssmBetaAlpha, ssmOut;
    VkBuf ssmConv1d, ssmHead, ssmNorm;
    VkBuf convState, deltaState, convSnapBuf, deltaSnapBuf;
    VkMat attnQ, attnK, attnV, attnO, idxKProj, idxQProj;
    VkBuf attnQNorm, attnKNorm, idxKNorm, idxQNorm;
    VkBuf kCache, vCache, poolRing, poolCache;
    VkMat router, sGate, sUp, sDown;
    VkBuf sGateInp;
    int moeGateKind, moeUpKind, moeDownKind;
    uint32_t moeGateRow, moeGateExp, moeUpRow, moeUpExp, moeDownRow, moeDownExp;
    VkBuf moeGateBuf, moeUpBuf, moeDownBuf;
} VkLayer;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qFamily;
    VkPhysicalDeviceMemoryProperties memProps;
    VkCommandPool cmdPool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkPipelineLayout pipeLayout;
    bool hasSubgroupControl;

    VkPipeline gemvPipe[DENSE_KIND_COUNT];
    VkPipeline gemvIq4xs2Pipe, gemvQ5k2Pipe, gemvIq4xs4Pipe, gemvQ5k4Pipe;
    VkPipeline moeFguPipes[8][8], moeDownPipes[8];
    VkPipeline normPipe, siluPipe, elemPipe, topkPipe, argmaxPipe, embedPipe;
    VkPipeline pleGatePipe, pleConvPipe, deltaConvPipe, deltaRecPipe;
    VkPipeline ropePipe, kvStorePipe, denseAttnPipe;
    VkPipeline qsaPoolPipe, qsaScorePipe, qsaTopkPipe, qsaSparsePipe;

    uint32_t first, last, totalLayers, context, vocab, maxTokens;
    uint32_t position, verifyStartPos, verifyCount;
    float eps;
    VkBuf lutBuf, invFreq, embTable, outHcNorm;
    VkMat outHcDown, outHcUp, lmHead;
    VkLayer *layers;
    uint32_t numLayers;

    VkBuf pleHistory, pleSnapBuf;
    VkBuf tokInBuf, pleInBuf, resBuf;
    VkBuf hcNormBuf, hcLowBuf, hcActBuf, hcGateBuf, hcInjBuf, hBuf;
    VkBuf pleKBuf, pleKNBuf, pleQBuf, pleVBuf, pleGatedBuf, pleNormBuf;
    VkBuf qkvBuf, convOutBuf, zGateBuf, abBuf, deltaOutBuf, deltaNormBuf, blkOutBuf;
    VkBuf attnQGBuf, attnQBuf, attnKBuf, attnKNBuf, attnVBuf, attnOutBuf;
    VkBuf idxKRawBuf, idxQRawBuf, idxQBuf, idxScoresBuf, idxSelBuf;
    VkBuf routerScoresBuf, topIdsBuf, topWeightsBuf, moeMidBuf, moeOutBuf;
    VkBuf sGateBuf, sUpBuf, sOutBuf, sScaleBuf;
    VkBuf logitsBuf, tokOutBuf;
    Qwen4Sampler sampler;

    // Track all allocated VkBufs for clean destruction
    VkBuf *owned;
    uint32_t ownedCount, ownedCap;
    uint64_t allocatedBytes;
} VkStageCtx;

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkFlags req, VkFlags pref) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & (req | pref)) == (req | pref))) return i;
    }
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    return UINT32_MAX;
}

static bool vk_alloc_buf(VkStageCtx *ctx, VkBuf *out, uint64_t size, bool preferDeviceOnly, bool hostMap) {
    memset(out, 0, sizeof(*out));
    uint64_t padded = (size + 15ULL) & ~15ULL;
    if (padded < 16) padded = 16;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = padded,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->dev, out->buf, &req);

    uint32_t mt = UINT32_MAX;
    if (hostMap) {
        // Prefer HOST_VISIBLE | HOST_COHERENT; for smaller buffers prefer DEVICE_LOCAL too (ReBAR/APU VRAM)
        VkFlags pref = (padded <= (32ULL << 20)) ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0;
        mt = find_mem_type(&ctx->memProps, req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, pref);
    } else if (preferDeviceOnly) {
        mt = find_mem_type(&ctx->memProps, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mt == UINT32_MAX) {
            mt = find_mem_type(&ctx->memProps, req.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        }
    }
    if (mt == UINT32_MAX) { vkDestroyBuffer(ctx->dev, out->buf, NULL); out->buf = VK_NULL_HANDLE; return false; }

    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        // Fallback to GTT HOST_VISIBLE if VRAM exhausted
        mt = find_mem_type(&ctx->memProps, req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        if (mt == UINT32_MAX) { vkDestroyBuffer(ctx->dev, out->buf, NULL); out->buf = VK_NULL_HANDLE; return false; }
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
            vkDestroyBuffer(ctx->dev, out->buf, NULL); out->buf = VK_NULL_HANDLE; return false;
        }
    }
    if (vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) return false;
    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = out->buf,
    };
    out->addr = vkGetBufferDeviceAddress(ctx->dev, &bdai);
    // Stage buffers (including host-visible allocations) live until stage destruction.
    ctx->allocatedBytes += mai.allocationSize;
    out->size = padded;
    if (hostMap) {
        if (vkMapMemory(ctx->dev, out->mem, 0, VK_WHOLE_SIZE, 0, &out->mapped) != VK_SUCCESS) return false;
    }
    if (ctx->ownedCount == ctx->ownedCap) {
        ctx->ownedCap = ctx->ownedCap ? ctx->ownedCap * 2 : 256;
        ctx->owned = realloc(ctx->owned, sizeof(VkBuf) * ctx->ownedCap);
    }
    ctx->owned[ctx->ownedCount++] = *out;
    return true;
}

static bool load_raw_vk(VkStageCtx *ctx, VkBuf *out, int fd, uint64_t off, uint64_t nbytes) {
    if (!vk_alloc_buf(ctx, out, nbytes, false, true)) return false;
    uint8_t *dst = (uint8_t *)out->mapped;
    uint64_t done = 0;
    while (done < nbytes) {
        ssize_t n = pread(fd, dst + done, (size_t)(nbytes - done), (off_t)(off + done));
        if (n <= 0) return false;
        done += (uint64_t)n;
    }
    if (out->size > nbytes) memset(dst + nbytes, 0, (size_t)(out->size - nbytes));
    return true;
}

// ---- Minimal JSON helper for manifest.json ----
typedef struct {
    char name[96];
    char kind[16];
    uint32_t shape[3];
    int ndim;
    int shard;
    uint64_t offset, nbytes;
    uint32_t row_bytes;
} TensorMeta;

typedef struct {
    uint32_t layers, context;
    float eps;
    double rope_theta;
    bool recurrent[64];
    bool has_ple[64];
    char paths[8][512];
    int npaths;
    TensorMeta *tensors;
    int ntensors, cap;
} Manifest;

static const char *skip_ws(const char *p) { while (*p && (*p==' '||*p=='\t'||*p=='\n'||*p=='\r')) p++; return p; }
static const char *parse_str(const char *p, char *out, size_t maxn) {
    p = skip_ws(p); if (*p != '"') return NULL; p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (i + 1 < maxn) out[i++] = *p;
        p++;
    }
    out[i] = 0;
    return (*p == '"') ? p + 1 : NULL;
}
static const char *skip_val(const char *p) {
    p = skip_ws(p);
    if (*p == '"') { char tmp[8]; return parse_str(p, tmp, sizeof(tmp)); }
    if (*p == '{' || *p == '[') {
        char open = *p++, close = (open == '{') ? '}' : ']';
        int depth = 1;
        while (*p && depth > 0) {
            if (*p == '"') { char tmp[8]; p = parse_str(p, tmp, sizeof(tmp)); if (!p) return NULL; continue; }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static bool parse_manifest(const char *path, Manifest *M) {
    memset(M, 0, sizeof(*M));
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf || (long)fread(buf, 1, (size_t)sz, f) != sz) { fclose(f); free(buf); return false; }
    buf[sz] = 0; fclose(f);

    const char *p = skip_ws(buf);
    if (*p != '{') { free(buf); return false; }
    p++;
    while (*(p = skip_ws(p)) && *p != '}') {
        char key[64]; p = parse_str(p, key, sizeof(key)); if (!p) break;
        p = skip_ws(p); if (*p != ':') break; p = skip_ws(p + 1);
        if (strcmp(key, "paths") == 0 && *p == '[') {
            p++;
            while (*(p = skip_ws(p)) && *p != ']') {
                if (M->npaths < 8) p = parse_str(p, M->paths[M->npaths++], 512);
                else p = skip_val(p);
                p = skip_ws(p); if (*p == ',') p++;
            }
            if (*p == ']') p++;
        } else if (strcmp(key, "config") == 0 && *p == '{') {
            p++;
            while (*(p = skip_ws(p)) && *p != '}') {
                char ck[64]; p = parse_str(p, ck, sizeof(ck)); if (!p) break;
                p = skip_ws(p); if (*p != ':') break; p = skip_ws(p + 1);
                if (strcmp(ck, "layers") == 0) { M->layers = (uint32_t)strtoul(p, (char **)&p, 10); }
                else if (strcmp(ck, "context") == 0) { M->context = (uint32_t)strtoul(p, (char **)&p, 10); }
                else if (strcmp(ck, "eps") == 0) { M->eps = strtof(p, (char **)&p); }
                else if (strcmp(ck, "rope_theta") == 0) { M->rope_theta = strtod(p, (char **)&p); }
                else if (strcmp(ck, "recurrent") == 0 && *p == '[') {
                    p++; int idx = 0;
                    while (*(p = skip_ws(p)) && *p != ']') {
                        bool v = (*p == 't' || *p == '1');
                        if (idx < 64) M->recurrent[idx++] = v;
                        p = skip_val(p); p = skip_ws(p); if (*p == ',') p++;
                    }
                    if (*p == ']') p++;
                } else if (strcmp(ck, "ple_layers") == 0 && *p == '[') {
                    p++;
                    while (*(p = skip_ws(p)) && *p != ']') {
                        int lv = (int)strtol(p, (char **)&p, 10);
                        if (lv >= 0 && lv < 64) M->has_ple[lv] = true;
                        p = skip_ws(p); if (*p == ',') p++;
                    }
                    if (*p == ']') p++;
                } else { p = skip_val(p); }
                p = skip_ws(p); if (*p == ',') p++;
            }
            if (*p == '}') p++;
        } else if (strcmp(key, "tensors") == 0 && *p == '{') {
            p++;
            while (*(p = skip_ws(p)) && *p != '}') {
                if (M->ntensors == M->cap) {
                    M->cap = M->cap ? M->cap * 2 : 1024;
                    M->tensors = realloc(M->tensors, sizeof(TensorMeta) * (size_t)M->cap);
                }
                TensorMeta *tm = &M->tensors[M->ntensors];
                memset(tm, 0, sizeof(*tm));
                p = parse_str(p, tm->name, sizeof(tm->name)); if (!p) break;
                p = skip_ws(p); if (*p != ':') break; p = skip_ws(p + 1);
                if (*p != '{') { p = skip_val(p); } else {
                    p++;
                    while (*(p = skip_ws(p)) && *p != '}') {
                        char tk[32]; p = parse_str(p, tk, sizeof(tk)); if (!p) break;
                        p = skip_ws(p); if (*p != ':') break; p = skip_ws(p + 1);
                        if (strcmp(tk, "kind") == 0) p = parse_str(p, tm->kind, sizeof(tm->kind));
                        else if (strcmp(tk, "shard") == 0) tm->shard = (int)strtol(p, (char **)&p, 10);
                        else if (strcmp(tk, "offset") == 0) tm->offset = strtoull(p, (char **)&p, 10);
                        else if (strcmp(tk, "nbytes") == 0) tm->nbytes = strtoull(p, (char **)&p, 10);
                        else if (strcmp(tk, "row_bytes") == 0) tm->row_bytes = (uint32_t)strtoul(p, (char **)&p, 10);
                        else if (strcmp(tk, "shape") == 0 && *p == '[') {
                            p++;
                            while (*(p = skip_ws(p)) && *p != ']') {
                                uint32_t sv = (uint32_t)strtoul(p, (char **)&p, 10);
                                if (tm->ndim < 3) tm->shape[tm->ndim++] = sv;
                                p = skip_ws(p); if (*p == ',') p++;
                            }
                            if (*p == ']') p++;
                        } else p = skip_val(p);
                        p = skip_ws(p); if (*p == ',') p++;
                    }
                    if (*p == '}') p++;
                }
                M->ntensors++;
                p = skip_ws(p); if (*p == ',') p++;
            }
            if (*p == '}') p++;
        } else { p = skip_val(p); }
        p = skip_ws(p); if (*p == ',') p++;
    }
    free(buf);
    return M->layers > 0 && M->ntensors > 0 && M->npaths > 0;
}

static const TensorMeta *find_tensor(const Manifest *M, const char *name) {
    for (int i = 0; i < M->ntensors; i++) if (strcmp(M->tensors[i].name, name) == 0) return &M->tensors[i];
    return NULL;
}

static bool load_f32_vec_vk(VkStageCtx *ctx, VkBuf *out, int *fds, const Manifest *M, const char *name) {
    const TensorMeta *t = find_tensor(M, name);
    if (!t) return false;
    if (strcmp(t->kind, "F32") == 0) return load_raw_vk(ctx, out, fds[t->shard], t->offset, t->nbytes);
    if (strcmp(t->kind, "BF16") == 0) {
        uint64_t cnt = t->nbytes / 2;
        uint16_t *tmp = malloc((size_t)t->nbytes);
        if (!tmp) return false;
        uint64_t done = 0;
        while (done < t->nbytes) {
            ssize_t n = pread(fds[t->shard], (uint8_t *)tmp + done, (size_t)(t->nbytes - done), (off_t)(t->offset + done));
            if (n <= 0) { free(tmp); return false; }
            done += (uint64_t)n;
        }
        if (!vk_alloc_buf(ctx, out, cnt * 4, false, true)) { free(tmp); return false; }
        float *dst = (float *)out->mapped;
        for (uint64_t i = 0; i < cnt; i++) dst[i] = bf16_to_f32(tmp[i]);
        free(tmp);
        return true;
    }
    return false;
}

static bool load_mat_vk(VkStageCtx *ctx, VkMat *out, int *fds, const Manifest *M, const char *name) {
    const TensorMeta *t = find_tensor(M, name);
    if (!t) return false;
    int kind = parse_dense_kind(t->kind);
    if (kind < 0) { fprintf(stderr, "[vk_stage] unsupported dense kind %s for %s\n", t->kind, name); return false; }
    out->kind = kind;
    out->rows = t->shape[0];
    out->cols = t->shape[1];
    out->rowBytes = t->row_bytes;
    return load_raw_vk(ctx, &out->b, fds[t->shard], t->offset, t->nbytes);
}

static VkPipeline load_pipe_spec(VkStageCtx *ctx, const char *spvDir, const char *name, bool reqWave32, const VkSpecializationInfo *spec) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.spv", spvDir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[vk_stage] missing %s\n", path); return VK_NULL_HANDLE; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t)sz);
    if (!code || (long)fread(code, 1, (size_t)sz, f) != sz) { fclose(f); free(code); return VK_NULL_HANDLE; }
    fclose(f);

    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = (size_t)sz, .pCode = code };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx->dev, &smci, NULL, &mod);
    free(code);
    if (r != VK_SUCCESS) return VK_NULL_HANDLE;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32,
    };
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = (reqWave32 && ctx->hasSubgroupControl) ? &sgci : NULL,
            .flags = (reqWave32 && ctx->hasSubgroupControl) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
            .pSpecializationInfo = spec,
        },
        .layout = ctx->pipeLayout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    vkDestroyShaderModule(ctx->dev, mod, NULL);
    if (r != VK_SUCCESS) { fprintf(stderr, "[vk_stage] pipeline %s failed (%d)\n", name, r); return VK_NULL_HANDLE; }
    return pipe;
}

static VkPipeline load_pipe(VkStageCtx *ctx, const char *spvDir, const char *name, bool reqWave32) {
    return load_pipe_spec(ctx, spvDir, name, reqWave32, NULL);
}

static inline void vk_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static inline void vk_gemv(VkCommandBuffer cb, VkStageCtx *ctx, const VkMat *m,
                           VkDeviceAddress x, VkDeviceAddress y,
                           uint32_t tokens, uint32_t rows, uint32_t rowOffset, uint32_t yStride) {
    struct { uint64_t W, x, y; uint32_t rows, cols, rowBytes, tokens, rowOffset, yStride; } pc = {
        m->b.addr, x, y, rows ? rows : m->rows, m->cols, m->rowBytes, tokens, rowOffset, yStride
    };
    if (tokens >= 3 && (m->kind == DENSE_IQ4_XS || m->kind == DENSE_Q5_K)) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->kind == DENSE_IQ4_XS ? ctx->gemvIq4xs4Pipe : ctx->gemvQ5k4Pipe);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (pc.rows + 3u) / 4u, (tokens + 3u) / 4u, 1);
    } else if (tokens == 2 && (m->kind == DENSE_IQ4_XS || m->kind == DENSE_Q5_K)) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->kind == DENSE_IQ4_XS ? ctx->gemvIq4xs2Pipe : ctx->gemvQ5k2Pipe);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (pc.rows + 3u) / 4u, 1, 1);
    } else {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemvPipe[m->kind]);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (pc.rows + 3u) / 4u, tokens, 1);
    }
}

static inline void vk_norm(VkCommandBuffer cb, VkStageCtx *ctx, VkDeviceAddress x, VkDeviceAddress w, VkDeviceAddress y,
                           uint32_t tokens, uint32_t size, uint32_t groups, uint32_t inStride, uint32_t inGroup, uint32_t wGroupStride) {
    struct { uint64_t x, w, y; uint32_t size, groups, inStride, inGroup, outStride, outGroup, wGroupStride; float eps; } pc = {
        x, w, y, size, groups, inStride, inGroup, size * groups, size, wGroupStride, ctx->eps
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->normPipe);
    vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, tokens * groups, 1, 1);
}

static inline void vk_elem(VkCommandBuffer cb, VkStageCtx *ctx, uint32_t mode,
                           VkDeviceAddress a, VkDeviceAddress b, VkDeviceAddress y,
                           uint32_t n, uint32_t width, uint32_t streams, float scale) {
    struct { uint64_t a, b, y; uint32_t n, width, streams, mode; float scale; } pc = {
        a, b, y, n, width, streams, mode, scale
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->elemPipe);
    vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, (n + 255u) / 256u, 1, 1);
}

static void vk_hc_mix(VkCommandBuffer cb, VkStageCtx *ctx, VkDeviceAddress normW,
                      const VkMat *downInj, const VkMat *upM, VkDeviceAddress res,
                      VkDeviceAddress hOut, VkDeviceAddress injOut, uint32_t tokens, bool hasInject) {
    uint32_t rank = upM->cols;
    vk_norm(cb, ctx, res, normW, ctx->hcNormBuf.addr, tokens, 2048, 4, 8192, 2048, 2048);
    vk_barrier(cb);
    vk_gemv(cb, ctx, downInj, ctx->hcNormBuf.addr, ctx->hcLowBuf.addr, tokens, rank, 0, rank);
    if (hasInject) vk_gemv(cb, ctx, downInj, ctx->hcNormBuf.addr, injOut, tokens, 4, rank, 4);
    vk_barrier(cb);
    vk_elem(cb, ctx, 0, ctx->hcLowBuf.addr, ctx->hcLowBuf.addr, ctx->hcActBuf.addr, tokens * rank, 1, 4, 0.25f);
    vk_barrier(cb);
    vk_gemv(cb, ctx, upM, ctx->hcActBuf.addr, ctx->hcGateBuf.addr, tokens, 8192, 0, 8192);
    vk_barrier(cb);
    vk_elem(cb, ctx, 1, ctx->hcNormBuf.addr, ctx->hcGateBuf.addr, hOut, tokens * 2048, 2048, 4, 1.0f);
    vk_barrier(cb);
}

void *qwen4_vulkan_stage_create(const char *spv_dir, const char *manifest_path,
                                uint32_t first, uint32_t last, uint32_t context_override, uint32_t max_tokens) {
    Manifest M;
    if (!parse_manifest(manifest_path, &M)) { fprintf(stderr, "[vk_stage] failed parsing manifest\n"); return NULL; }
    VkStageCtx *ctx = calloc(1, sizeof(*ctx));
    ctx->first = first; ctx->last = last; ctx->totalLayers = M.layers;
    ctx->context = context_override ? context_override : M.context;
    ctx->eps = M.eps; ctx->maxTokens = max_tokens;
    const TensorMeta *teM = find_tensor(&M, "token_embd.weight");
    ctx->vocab = teM ? teM->shape[0] : 248320;

    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "ygaraty", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    if (vkCreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) { free(M.tensors); free(ctx); return NULL; }

    uint32_t ndev = 0; vkEnumeratePhysicalDevices(ctx->instance, &ndev, NULL);
    if (ndev == 0) return NULL;
    VkPhysicalDevice devs[8]; if (ndev > 8) ndev = 8;
    vkEnumeratePhysicalDevices(ctx->instance, &ndev, devs);
    ctx->phys = devs[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->phys, &props);
    fprintf(stderr, "[vk_stage] device: %s\n", props.deviceName);

    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &nqf, NULL);
    VkQueueFamilyProperties qfs[16]; if (nqf > 16) nqf = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &nqf, qfs);
    ctx->qFamily = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx->qFamily = i; break; }
    }
    if (ctx->qFamily == UINT32_MAX) return NULL;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->memProps);

    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12 };
    vkGetPhysicalDeviceFeatures2(ctx->phys, &f2);
    f12.bufferDeviceAddress = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.shaderFloat16 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.shaderSubgroupExtendedTypes = VK_TRUE;
    ctx->hasSubgroupControl = (f13.subgroupSizeControl == VK_TRUE);
    f13.subgroupSizeControl = ctx->hasSubgroupControl ? VK_TRUE : VK_FALSE;
    f13.computeFullSubgroups = (f13.computeFullSubgroups == VK_TRUE) ? VK_TRUE : VK_FALSE;
    // Enable shaderInt64 in VkPhysicalDeviceFeatures (index 46 in Vulkan 1.0 VkPhysicalDeviceFeatures!)
    f2.features.f[46] = VK_TRUE; // shaderInt64
    fprintf(stderr, "[vk_stage] subgroupSizeControl=%u computeFullSubgroups=%u\n",
            (unsigned)f13.subgroupSizeControl, (unsigned)f13.computeFullSubgroups);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = ctx->qFamily, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &dqci };
    if (vkCreateDevice(ctx->phys, &dci, NULL, &ctx->dev) != VK_SUCCESS) { fprintf(stderr, "[vk_stage] vkCreateDevice failed\n"); return NULL; }
    vkGetDeviceQueue(ctx->dev, ctx->qFamily, 0, &ctx->queue);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 128 };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    if (vkCreatePipelineLayout(ctx->dev, &plci, NULL, &ctx->pipeLayout) != VK_SUCCESS) return NULL;

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = ctx->qFamily };
    if (vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cmdPool) != VK_SUCCESS) return NULL;
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = ctx->cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    if (vkAllocateCommandBuffers(ctx->dev, &cbai, &ctx->cmd) != VK_SUCCESS) return NULL;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(ctx->dev, &fci, NULL, &ctx->fence) != VK_SUCCESS) return NULL;

    // Load pipelines
    for (int k = 0; k < DENSE_KIND_COUNT; k++) {
        char nm[64]; snprintf(nm, sizeof(nm), "gemv_%s", DENSE_KIND_NAMES[k]);
        ctx->gemvPipe[k] = load_pipe(ctx, spv_dir, nm, true);
        if (!ctx->gemvPipe[k]) return NULL;
    }
    ctx->gemvIq4xs2Pipe = load_pipe(ctx, spv_dir, "gemv_IQ4_XS_2", true);
    ctx->gemvQ5k2Pipe = load_pipe(ctx, spv_dir, "gemv_Q5_K_2", true);
    ctx->gemvIq4xs4Pipe = load_pipe(ctx, spv_dir, "gemv_IQ4_XS_4", true);
    ctx->gemvQ5k4Pipe = load_pipe(ctx, spv_dir, "gemv_Q5_K_4", true);
    ctx->normPipe = load_pipe(ctx, spv_dir, "rms_norm", false);
    ctx->siluPipe = load_pipe(ctx, spv_dir, "silu_mul", false);
    ctx->elemPipe = load_pipe(ctx, spv_dir, "qwen4_element", false);
    ctx->topkPipe = load_pipe(ctx, spv_dir, "moe_topk", false);
    ctx->argmaxPipe = load_pipe(ctx, spv_dir, "argmax_vocab", false);
    ctx->embedPipe = load_pipe(ctx, spv_dir, "embed_bf16_broadcast", false);
    ctx->pleGatePipe = load_pipe(ctx, spv_dir, "ple_gate", false);
    ctx->pleConvPipe = load_pipe(ctx, spv_dir, "ple_conv", false);
    ctx->deltaConvPipe = load_pipe(ctx, spv_dir, "delta_conv", false);
    ctx->deltaRecPipe = load_pipe(ctx, spv_dir, "delta_recurrence", false);
    ctx->ropePipe = load_pipe(ctx, spv_dir, "partial_rope", false);
    ctx->kvStorePipe = load_pipe(ctx, spv_dir, "kv_store_q8", true);
    ctx->denseAttnPipe = load_pipe(ctx, spv_dir, "dense_attn_q8", false);
    ctx->qsaPoolPipe = load_pipe(ctx, spv_dir, "qsa_pool_update", false);
    ctx->qsaScorePipe = load_pipe(ctx, spv_dir, "qsa_score", false);
    ctx->qsaTopkPipe = load_pipe(ctx, spv_dir, "qsa_topk_512", false);
    ctx->qsaSparsePipe = load_pipe(ctx, spv_dir, "qsa_sparse_attn_q8", false);

    // Upload IQ LUTs (8448 uint32s = 33792 bytes)
    if (!vk_alloc_buf(ctx, &ctx->lutBuf, 8448 * 4, false, true)) return NULL;
    uint32_t *lp = (uint32_t *)ctx->lutBuf.mapped;
    memcpy(lp + 0,    IQ3_S_LUT,   512 * 4);
    memcpy(lp + 512,  IQ3_XXS_LUT, 256 * 4);
    memcpy(lp + 768,  IQ2_S_LUT,   2048 * 4);
    memcpy(lp + 2816, IQ2_XS_LUT,  1024 * 4);
    memcpy(lp + 3840, IQ2_XXS_LUT, 512 * 4);
    memcpy(lp + 4352, IQ1_M_LUT,   4096 * 4);

    // RoPE inv_freq
    if (!vk_alloc_buf(ctx, &ctx->invFreq, 32 * 4, false, true)) return NULL;
    float *invP = (float *)ctx->invFreq.mapped;
    for (int j = 0; j < 32; j++) invP[j] = (float)pow(M.rope_theta, -2.0 * j / 64.0);

    int fds[8];
    for (int i = 0; i < M.npaths; i++) { fds[i] = open(M.paths[i], O_RDONLY); if (fds[i] < 0) return NULL; }

    if (first == 0 && teM) {
        if (!load_raw_vk(ctx, &ctx->embTable, fds[teM->shard], teM->offset, teM->nbytes)) return NULL;
    }
    if (last == ctx->totalLayers) {
        if (!load_f32_vec_vk(ctx, &ctx->outHcNorm, fds, &M, "output_hc_norm.weight")) return NULL;
        if (!load_mat_vk(ctx, &ctx->outHcDown, fds, &M, "output_hc_down.weight")) return NULL;
        if (!load_mat_vk(ctx, &ctx->outHcUp, fds, &M, "output_hc_up.weight")) return NULL;
        const char *lmName = find_tensor(&M, "output.weight") ? "output.weight" : "token_embd.weight";
        if (!load_mat_vk(ctx, &ctx->lmHead, fds, &M, lmName)) return NULL;
    }

    ctx->numLayers = last - first;
    ctx->layers = calloc(ctx->numLayers, sizeof(VkLayer));
    uint32_t nSnaps = max_tokens > 1 ? (max_tokens - 1) : 1;
    for (uint32_t idx = 0; idx < ctx->numLayers; idx++) {
        uint32_t i = first + idx;
        VkLayer *L = &ctx->layers[idx];
        L->index = (int)i;
        L->recurrent = M.recurrent[i];
        L->hasPle = M.has_ple[i];
        char nm[96];
        #define TN(suf) (snprintf(nm, sizeof(nm), "blk.%u." suf, i), nm)
        if (!load_f32_vec_vk(ctx, &L->hcAttnNorm, fds, &M, TN("hc_attn_norm.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->hcAttnDownInj, fds, &M, TN("hc_attn_down_inject.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->hcAttnUp, fds, &M, TN("hc_attn_up.weight"))) return NULL;
        if (!load_f32_vec_vk(ctx, &L->hcFfnNorm, fds, &M, TN("hc_ffn_norm.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->hcFfnDownInj, fds, &M, TN("hc_ffn_down_inject.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->hcFfnUp, fds, &M, TN("hc_ffn_up.weight"))) return NULL;

        if (L->hasPle) {
            if (!load_mat_vk(ctx, &L->pleKey, fds, &M, TN("ple_key.weight"))) return NULL;
            if (!load_mat_vk(ctx, &L->pleValue, fds, &M, TN("ple_value.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->pleNormKey, fds, &M, TN("ple_norm_key.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->pleNormQuery, fds, &M, TN("ple_norm_query.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->pleNormConv, fds, &M, TN("ple_norm_conv.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->pleConv1d, fds, &M, TN("ple_conv1d.weight"))) return NULL;
            vk_alloc_buf(ctx, &ctx->pleHistory, 9 * 8192 * 4, false, true);
            memset(ctx->pleHistory.mapped, 0, ctx->pleHistory.size);
            vk_alloc_buf(ctx, &ctx->pleSnapBuf, (uint64_t)nSnaps * 9 * 8192 * 4, true, false);
        }
        if (L->recurrent) {
            if (!load_mat_vk(ctx, &L->qkvGate, fds, &M, TN("attn_qkv_gate.weight"))) return NULL;
            if (!load_mat_vk(ctx, &L->ssmBetaAlpha, fds, &M, TN("ssm_beta_alpha.weight"))) return NULL;
            if (!load_mat_vk(ctx, &L->ssmOut, fds, &M, TN("ssm_out.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->ssmConv1d, fds, &M, TN("ssm_conv1d.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->ssmNorm, fds, &M, TN("ssm_norm.weight"))) return NULL;
            VkBuf ssmA, ssmDt;
            if (!load_f32_vec_vk(ctx, &ssmA, fds, &M, TN("ssm_a"))) return NULL;
            if (!load_f32_vec_vk(ctx, &ssmDt, fds, &M, TN("ssm_dt.bias"))) return NULL;
            vk_alloc_buf(ctx, &L->ssmHead, 64 * 4, false, true);
            memcpy(L->ssmHead.mapped, ssmA.mapped, 32 * 4);
            memcpy((float *)L->ssmHead.mapped + 32, ssmDt.mapped, 32 * 4);
            vk_alloc_buf(ctx, &L->convState, 3 * 8192 * 4, false, true);
            vk_alloc_buf(ctx, &L->deltaState, 32 * 128 * 128 * 4, false, true);
            memset(L->convState.mapped, 0, L->convState.size);
            memset(L->deltaState.mapped, 0, L->deltaState.size);
            vk_alloc_buf(ctx, &L->convSnapBuf, (uint64_t)nSnaps * 3 * 8192 * 4, true, false);
            vk_alloc_buf(ctx, &L->deltaSnapBuf, (uint64_t)nSnaps * 32 * 128 * 128 * 4, true, false);
        } else {
            if (!load_mat_vk(ctx, &L->attnQ, fds, &M, TN("attn_q.weight"))) return NULL;
            if (!load_mat_vk(ctx, &L->attnK, fds, &M, TN("attn_k.weight"))) return NULL;
            if (!load_mat_vk(ctx, &L->attnV, fds, &M, TN("attn_v.weight"))) return NULL;
            if (!load_mat_vk(ctx, &L->attnO, fds, &M, TN("attn_output.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->attnQNorm, fds, &M, TN("attn_q_norm.weight"))) return NULL;
            if (!load_f32_vec_vk(ctx, &L->attnKNorm, fds, &M, TN("attn_k_norm.weight"))) return NULL;
            load_mat_vk(ctx, &L->idxKProj, fds, &M, TN("indexer.k_proj.weight"));
            load_mat_vk(ctx, &L->idxQProj, fds, &M, TN("indexer.q_proj.weight"));
            load_f32_vec_vk(ctx, &L->idxKNorm, fds, &M, TN("indexer.k_norm.weight"));
            load_f32_vec_vk(ctx, &L->idxQNorm, fds, &M, TN("indexer.q_norm.weight"));
            uint64_t kvBytes = (uint64_t)ctx->context * 2ULL * 272ULL;
            vk_alloc_buf(ctx, &L->kCache, kvBytes, true, false);
            vk_alloc_buf(ctx, &L->vCache, kvBytes, true, false);
            vk_alloc_buf(ctx, &L->poolRing, 4 * 128 * 4, true, false);
            vk_alloc_buf(ctx, &L->poolCache, ((ctx->context + 3u) / 4u) * 128ULL * 4ULL, true, false);
        }
        if (!load_mat_vk(ctx, &L->router, fds, &M, TN("ffn_gate_inp.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->sGate, fds, &M, TN("ffn_gate_shexp.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->sUp, fds, &M, TN("ffn_up_shexp.weight"))) return NULL;
        if (!load_mat_vk(ctx, &L->sDown, fds, &M, TN("ffn_down_shexp.weight"))) return NULL;
        if (!load_f32_vec_vk(ctx, &L->sGateInp, fds, &M, TN("ffn_gate_inp_shexp.weight"))) return NULL;

        const TensorMeta *mg = find_tensor(&M, TN("ffn_gate_exps.weight"));
        const TensorMeta *mu = find_tensor(&M, TN("ffn_up_exps.weight"));
        const TensorMeta *md = find_tensor(&M, TN("ffn_down_exps.weight"));
        if (!mg || !mu || !md) return NULL;
        L->moeGateKind = parse_moe_kind(mg->kind);
        L->moeUpKind = parse_moe_kind(mu->kind);
        L->moeDownKind = parse_moe_kind(md->kind);
        L->moeGateRow = mg->row_bytes; L->moeGateExp = (uint32_t)(mg->nbytes / 256ULL);
        L->moeUpRow = mu->row_bytes; L->moeUpExp = (uint32_t)(mu->nbytes / 256ULL);
        L->moeDownRow = md->row_bytes; L->moeDownExp = (uint32_t)(md->nbytes / 256ULL);
        if (!load_raw_vk(ctx, &L->moeGateBuf, fds[mg->shard], mg->offset, mg->nbytes)) return NULL;
        if (!load_raw_vk(ctx, &L->moeUpBuf, fds[mu->shard], mu->offset, mu->nbytes)) return NULL;
        if (!load_raw_vk(ctx, &L->moeDownBuf, fds[md->shard], md->offset, md->nbytes)) return NULL;
        if (!ctx->moeFguPipes[L->moeGateKind][L->moeUpKind]) {
            uint32_t specData[2] = { (uint32_t)L->moeGateKind, (uint32_t)L->moeUpKind };
            VkSpecializationMapEntry entries[2] = { { 0, 0, 4 }, { 1, 4, 4 } };
            VkSpecializationInfo si = { 2, entries, sizeof(specData), specData };
            ctx->moeFguPipes[L->moeGateKind][L->moeUpKind] = load_pipe_spec(ctx, spv_dir, "moe_fgu", true, &si);
            if (!ctx->moeFguPipes[L->moeGateKind][L->moeUpKind]) return NULL;
        }
        if (!ctx->moeDownPipes[L->moeDownKind]) {
            uint32_t specData[1] = { (uint32_t)L->moeDownKind };
            VkSpecializationMapEntry entries[1] = { { 2, 0, 4 } };
            VkSpecializationInfo si = { 1, entries, sizeof(specData), specData };
            ctx->moeDownPipes[L->moeDownKind] = load_pipe_spec(ctx, spv_dir, "moe_down", true, &si);
            if (!ctx->moeDownPipes[L->moeDownKind]) return NULL;
        }
        #undef TN
    }
    for (int i = 0; i < M.npaths; i++) close(fds[i]);
    free(M.tensors);

    // Scratch buffers
    uint32_t T = max_tokens;
    vk_alloc_buf(ctx, &ctx->tokInBuf, T * 4, false, true);
    vk_alloc_buf(ctx, &ctx->pleInBuf, T * 2048 * 4, false, true);
    vk_alloc_buf(ctx, &ctx->resBuf, T * 8192 * 4, false, true);
    vk_alloc_buf(ctx, &ctx->hcNormBuf, T * 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->hcLowBuf, T * 256 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->hcActBuf, T * 256 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->hcGateBuf, T * 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->hcInjBuf, T * 4 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->hBuf, T * 2048 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->pleKBuf, 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->pleKNBuf, 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->pleQBuf, 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->pleVBuf, 2048 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->pleGatedBuf, 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->pleNormBuf, 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->qkvBuf, T * 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->convOutBuf, T * 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->zGateBuf, T * 4096 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->abBuf, T * 64 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->deltaOutBuf, T * 4096 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->deltaNormBuf, T * 4096 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->blkOutBuf, T * 2048 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->attnQGBuf, T * 8192 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->attnQBuf, T * 4096 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->attnKBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->attnKNBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->attnVBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->attnOutBuf, T * 4096 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->idxKRawBuf, T * 128 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->idxQRawBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->idxQBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->idxScoresBuf, ((ctx->context + 3u) / 4u) * 4ULL, true, false);
    vk_alloc_buf(ctx, &ctx->idxSelBuf, 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->routerScoresBuf, T * 256 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->topIdsBuf, T * 8 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->topWeightsBuf, T * 8 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->moeMidBuf, T * 8 * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->moeOutBuf, T * 2048 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->sGateBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->sUpBuf, T * 512 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->sOutBuf, T * 2048 * 4, true, false);
    vk_alloc_buf(ctx, &ctx->sScaleBuf, T * 4, true, false);
    vk_alloc_buf(ctx, &ctx->logitsBuf, (uint64_t)T * ctx->vocab * 4ULL, false, true);
    vk_alloc_buf(ctx, &ctx->tokOutBuf, T * 4, false, true);
    return ctx;
}

int qwen4_vulkan_stage_forward(void *handle, const uint32_t *tokens, const float *ple_embs,
                               uint32_t count, const float *hidden_in,
                               uint32_t *out_tokens, float *out_hidden, int capture_snaps) {
    if (!handle || count < 1) return -1;
    VkStageCtx *ctx = (VkStageCtx *)handle;
    if (count > ctx->maxTokens || ctx->position + count > ctx->context) return -2;

    memcpy(ctx->tokInBuf.mapped, tokens, count * 4);
    if (ple_embs) memcpy(ctx->pleInBuf.mapped, ple_embs, (size_t)count * 2048 * 4);
    if (ctx->first > 0 && hidden_in) memcpy(ctx->resBuf.mapped, hidden_in, (size_t)count * 8192 * 4);

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkCommandBuffer cb = ctx->cmd;

    if (ctx->first == 0) {
        struct { uint64_t emb, tok, res; } pc = { ctx->embTable.addr, ctx->tokInBuf.addr, ctx->resBuf.addr };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->embedPipe);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, 2048 / 256, count, 1);
        vk_barrier(cb);
    }

    uint32_t startPos = ctx->position;
    for (uint32_t li = 0; li < ctx->numLayers; li++) {
        VkLayer *L = &ctx->layers[li];
        if (L->hasPle && ple_embs) {
            for (uint32_t j = 0; j < count; j++) {
                uint64_t rOff = (uint64_t)j * 8192 * 4, pOff = (uint64_t)j * 2048 * 4;
                vk_gemv(cb, ctx, &L->pleKey, ctx->pleInBuf.addr + pOff, ctx->pleKBuf.addr, 1, 8192, 0, 8192);
                vk_gemv(cb, ctx, &L->pleValue, ctx->pleInBuf.addr + pOff, ctx->pleVBuf.addr, 1, 2048, 0, 2048);
                vk_norm(cb, ctx, ctx->resBuf.addr + rOff, L->pleNormQuery.addr, ctx->pleQBuf.addr, 1, 2048, 4, 8192, 2048, 2048);
                vk_barrier(cb);
                vk_norm(cb, ctx, ctx->pleKBuf.addr, L->pleNormKey.addr, ctx->pleKNBuf.addr, 1, 2048, 4, 8192, 2048, 2048);
                vk_barrier(cb);
                struct { uint64_t k, q, v, y; } pg = { ctx->pleKNBuf.addr, ctx->pleQBuf.addr, ctx->pleVBuf.addr, ctx->pleGatedBuf.addr };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pleGatePipe);
                vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pg), &pg);
                vkCmdDispatch(cb, 4, 1, 1);
                vk_barrier(cb);
                vk_norm(cb, ctx, ctx->pleGatedBuf.addr, L->pleNormConv.addr, ctx->pleNormBuf.addr, 1, 2048, 4, 8192, 2048, 2048);
                vk_barrier(cb);
                struct { uint64_t x, w, h, r, g; } pcv = { ctx->pleNormBuf.addr, L->pleConv1d.addr, ctx->pleHistory.addr, ctx->resBuf.addr + rOff, ctx->pleGatedBuf.addr };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pleConvPipe);
                vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcv), &pcv);
                vkCmdDispatch(cb, 8192 / 256, 1, 1);
                vk_barrier(cb);
                if (capture_snaps && j + 1 < count) {
                    VkBufferCopy cp = { 0, (uint64_t)j * 9 * 8192 * 4, 9 * 8192 * 4 };
                    vkCmdCopyBuffer(cb, ctx->pleHistory.buf, ctx->pleSnapBuf.buf, 1, &cp);
                }
            }
        }

        vk_hc_mix(cb, ctx, L->hcAttnNorm.addr, &L->hcAttnDownInj, &L->hcAttnUp, ctx->resBuf.addr, ctx->hBuf.addr, ctx->hcInjBuf.addr, count, true);

        if (L->recurrent) {
            vk_gemv(cb, ctx, &L->qkvGate, ctx->hBuf.addr, ctx->qkvBuf.addr, count, 8192, 0, 8192);
            vk_gemv(cb, ctx, &L->qkvGate, ctx->hBuf.addr, ctx->zGateBuf.addr, count, 4096, 8192, 4096);
            vk_gemv(cb, ctx, &L->ssmBetaAlpha, ctx->hBuf.addr, ctx->abBuf.addr, count, 64, 0, 64);
            vk_barrier(cb);

            uint32_t saveS = (capture_snaps && count > 1) ? 1u : 0u;
            struct { uint64_t x, wt, st, y, sn; uint32_t tokens, channels, saveSnaps; } cp = {
                ctx->qkvBuf.addr, L->ssmConv1d.addr, L->convState.addr, ctx->convOutBuf.addr, L->convSnapBuf.addr, count, 8192, saveS
            };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->deltaConvPipe);
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
            vkCmdDispatch(cb, 8192 / 256, 1, 1);
            vk_barrier(cb);

            struct { uint64_t qkv, ab, hd, S, out, sn; uint32_t tokens, saveSnaps; } rp = {
                ctx->convOutBuf.addr, ctx->abBuf.addr, L->ssmHead.addr, L->deltaState.addr, ctx->deltaOutBuf.addr, L->deltaSnapBuf.addr, count, saveS
            };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->deltaRecPipe);
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
            vkCmdDispatch(cb, 32, 1, 1);
            vk_barrier(cb);

            vk_norm(cb, ctx, ctx->deltaOutBuf.addr, L->ssmNorm.addr, ctx->deltaNormBuf.addr, count, 128, 32, 4096, 128, 0);
            vk_barrier(cb);
            vk_elem(cb, ctx, 3, ctx->deltaNormBuf.addr, ctx->zGateBuf.addr, ctx->deltaOutBuf.addr, count * 4096, 1, 1, 1.0f);
            vk_barrier(cb);
            vk_gemv(cb, ctx, &L->ssmOut, ctx->deltaOutBuf.addr, ctx->blkOutBuf.addr, count, 2048, 0, 2048);
            vk_barrier(cb);
        } else {
            vk_gemv(cb, ctx, &L->attnQ, ctx->hBuf.addr, ctx->attnQGBuf.addr, count, 8192, 0, 8192);
            vk_gemv(cb, ctx, &L->attnK, ctx->hBuf.addr, ctx->attnKBuf.addr, count, 512, 0, 512);
            vk_gemv(cb, ctx, &L->attnV, ctx->hBuf.addr, ctx->attnVBuf.addr, count, 512, 0, 512);
            if (L->idxKProj.b.addr) vk_gemv(cb, ctx, &L->idxKProj, ctx->hBuf.addr, ctx->idxKRawBuf.addr, count, 128, 0, 128);
            vk_barrier(cb);

            vk_norm(cb, ctx, ctx->attnQGBuf.addr, L->attnQNorm.addr, ctx->attnQBuf.addr, count, 256, 16, 8192, 512, 0);
            vk_norm(cb, ctx, ctx->attnKBuf.addr, L->attnKNorm.addr, ctx->attnKNBuf.addr, count, 256, 2, 512, 256, 0);
            vk_barrier(cb);

            struct { uint64_t x, f; uint32_t t, h, s, hs, p; } rq = { ctx->attnQBuf.addr, ctx->invFreq.addr, count, 16, 4096, 256, startPos };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->ropePipe);
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rq), &rq);
            vkCmdDispatch(cb, count * 16, 1, 1);
            struct { uint64_t x, f; uint32_t t, h, s, hs, p; } rk = { ctx->attnKNBuf.addr, ctx->invFreq.addr, count, 2, 512, 256, startPos };
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rk), &rk);
            vkCmdDispatch(cb, count * 2, 1, 1);
            vk_barrier(cb);

            struct { uint64_t s, d; uint32_t t, p, cap, kvh; } ksk = { ctx->attnKNBuf.addr, L->kCache.addr, count, startPos, ctx->context, 2 };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->kvStorePipe);
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ksk), &ksk);
            vkCmdDispatch(cb, 2, count, 1);
            struct { uint64_t s, d; uint32_t t, p, cap, kvh; } ksv = { ctx->attnVBuf.addr, L->vCache.addr, count, startPos, ctx->context, 2 };
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ksv), &ksv);
            vkCmdDispatch(cb, 2, count, 1);
            if (L->idxKProj.b.addr) {
                struct { uint64_t kr, kn, f, r, pl; uint32_t t, p; float eps; } pp = {
                    ctx->idxKRawBuf.addr, L->idxKNorm.addr, ctx->invFreq.addr, L->poolRing.addr, L->poolCache.addr, count, startPos, ctx->eps
                };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->qsaPoolPipe);
                vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
                vkCmdDispatch(cb, 1, 1, 1);
            }
            vk_barrier(cb);

            if (startPos + count <= 2048 || !L->idxQProj.b.addr) {
                struct { uint64_t Q, K, V, QG, out; uint32_t t, p, cap, kvh; } da = {
                    ctx->attnQBuf.addr, L->kCache.addr, L->vCache.addr, ctx->attnQGBuf.addr, ctx->attnOutBuf.addr, count, startPos, ctx->context, 2
                };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->denseAttnPipe);
                vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(da), &da);
                vkCmdDispatch(cb, 16, count, 1);
            } else {
                vk_gemv(cb, ctx, &L->idxQProj, ctx->hBuf.addr, ctx->idxQRawBuf.addr, count, 512, 0, 512);
                vk_barrier(cb);
                vk_norm(cb, ctx, ctx->idxQRawBuf.addr, L->idxQNorm.addr, ctx->idxQBuf.addr, count, 128, 4, 512, 128, 0);
                vk_barrier(cb);
                struct { uint64_t x, f; uint32_t t, h, s, hs, p; } riq = { ctx->idxQBuf.addr, ctx->invFreq.addr, count, 4, 512, 128, startPos };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->ropePipe);
                vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(riq), &riq);
                vkCmdDispatch(cb, count * 4, 1, 1);
                vk_barrier(cb);
                for (uint32_t j = 0; j < count; j++) {
                    uint32_t pos = startPos + j;
                    if (pos >= 2048) {
                        uint32_t nPools = pos >> 2;
                        struct { uint64_t q, pl, sc; uint32_t np; } qs = { ctx->idxQBuf.addr + (uint64_t)j*512*4, L->poolCache.addr, ctx->idxScoresBuf.addr, nPools };
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->qsaScorePipe);
                        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qs), &qs);
                        vkCmdDispatch(cb, (nPools + 63) / 64, 1, 1);
                        vk_barrier(cb);
                        struct { uint64_t sc, sl; uint32_t np; } qt = { ctx->idxScoresBuf.addr, ctx->idxSelBuf.addr, nPools };
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->qsaTopkPipe);
                        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qt), &qt);
                        vkCmdDispatch(cb, 1, 1, 1);
                        vk_barrier(cb);
                        struct { uint64_t Q, K, V, QG, sl, out; uint32_t p, cap; } qsp = {
                            ctx->attnQBuf.addr + (uint64_t)j*4096*4, L->kCache.addr, L->vCache.addr, ctx->attnQGBuf.addr + (uint64_t)j*8192*4, ctx->idxSelBuf.addr, ctx->attnOutBuf.addr + (uint64_t)j*4096*4, pos, ctx->context
                        };
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->qsaSparsePipe);
                        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qsp), &qsp);
                        vkCmdDispatch(cb, 16, 1, 1);
                    } else {
                        struct { uint64_t Q, K, V, QG, out; uint32_t t, p, cap, kvh; } da = {
                            ctx->attnQBuf.addr + (uint64_t)j*4096*4, L->kCache.addr, L->vCache.addr, ctx->attnQGBuf.addr + (uint64_t)j*8192*4, ctx->attnOutBuf.addr + (uint64_t)j*4096*4, 1, pos, ctx->context, 2
                        };
                        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->denseAttnPipe);
                        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(da), &da);
                        vkCmdDispatch(cb, 16, 1, 1);
                    }
                }
            }
            vk_barrier(cb);
            vk_gemv(cb, ctx, &L->attnO, ctx->attnOutBuf.addr, ctx->blkOutBuf.addr, count, 2048, 0, 2048);
            vk_barrier(cb);
        }

        // Attention residual + FFN HC mix
        vk_elem(cb, ctx, 2, ctx->blkOutBuf.addr, ctx->hcInjBuf.addr, ctx->resBuf.addr, count * 8192, 2048, 4, 0.25f);
        vk_barrier(cb);
        vk_hc_mix(cb, ctx, L->hcFfnNorm.addr, &L->hcFfnDownInj, &L->hcFfnUp, ctx->resBuf.addr, ctx->hBuf.addr, ctx->hcInjBuf.addr, count, true);

        // Router + Top-8 + Routed MoE + Shared expert
        vk_gemv(cb, ctx, &L->router, ctx->hBuf.addr, ctx->routerScoresBuf.addr, count, 256, 0, 256);
        vk_gemv(cb, ctx, &L->sGate, ctx->hBuf.addr, ctx->sGateBuf.addr, count, 512, 0, 512);
        vk_gemv(cb, ctx, &L->sUp, ctx->hBuf.addr, ctx->sUpBuf.addr, count, 512, 0, 512);
        struct { uint64_t W, x, y; uint32_t rows, cols, rowBytes, tokens, rowOffset, yStride; } sgp = {
            L->sGateInp.addr, ctx->hBuf.addr, ctx->sScaleBuf.addr, 1, 2048, 2048 * 4, count, 0, 1
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->gemvPipe[DENSE_F32]);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sgp), &sgp);
        vkCmdDispatch(cb, 1, count, 1);
        vk_barrier(cb);

        struct { uint64_t sc, id, wt; } tkp = { ctx->routerScoresBuf.addr, ctx->topIdsBuf.addr, ctx->topWeightsBuf.addr };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->topkPipe);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tkp), &tkp);
        vkCmdDispatch(cb, count, 1, 1);
        struct { uint64_t a, b; uint32_t n; } sp = { ctx->sGateBuf.addr, ctx->sUpBuf.addr, count * 512 };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->siluPipe);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
        vkCmdDispatch(cb, (count * 512 + 255) / 256, 1, 1);
        vk_barrier(cb);

        struct {
            uint64_t Wg, Wu, x, topIds, topWeights, outBuf, lut;
            uint32_t gateRowBytes, gateExpBytes, upRowBytes, upExpBytes, downRowBytes, downExpBytes;
            uint32_t kindG, kindU, kindD;
        } mp = {
            L->moeGateBuf.addr, L->moeUpBuf.addr, ctx->hBuf.addr, ctx->topIdsBuf.addr, ctx->topWeightsBuf.addr,
            ctx->moeMidBuf.addr, ctx->lutBuf.addr,
            L->moeGateRow, L->moeGateExp, L->moeUpRow, L->moeUpExp, L->moeDownRow, L->moeDownExp,
            (uint32_t)L->moeGateKind, (uint32_t)L->moeUpKind, (uint32_t)L->moeDownKind
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moeFguPipes[L->moeGateKind][L->moeUpKind]);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp), &mp);
        vkCmdDispatch(cb, 512 / 4, 8, count);
        vk_gemv(cb, ctx, &L->sDown, ctx->sUpBuf.addr, ctx->sOutBuf.addr, count, 2048, 0, 2048);
        vk_barrier(cb);

        mp.Wg = L->moeDownBuf.addr; mp.x = ctx->moeMidBuf.addr; mp.outBuf = ctx->moeOutBuf.addr;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moeDownPipes[L->moeDownKind]);
        vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp), &mp);
        vkCmdDispatch(cb, 2048 / 4, 1, count);
        vk_barrier(cb);

        vk_elem(cb, ctx, 7, ctx->sOutBuf.addr, ctx->sScaleBuf.addr, ctx->moeOutBuf.addr, count * 2048, 2048, 1, 1.0f);
        vk_barrier(cb);
        vk_elem(cb, ctx, 2, ctx->moeOutBuf.addr, ctx->hcInjBuf.addr, ctx->resBuf.addr, count * 8192, 2048, 4, 0.25f);
        vk_barrier(cb);
    }

    if (ctx->last == ctx->totalLayers && out_tokens) {
        if (count > 1 && !capture_snaps) {
            uint64_t lastOff = (uint64_t)(count - 1) * 8192 * 4;
            vk_hc_mix(cb, ctx, ctx->outHcNorm.addr, &ctx->outHcDown, &ctx->outHcUp, ctx->resBuf.addr + lastOff, ctx->hBuf.addr, ctx->hcInjBuf.addr, 1, false);
            vk_gemv(cb, ctx, &ctx->lmHead, ctx->hBuf.addr, ctx->logitsBuf.addr, 1, ctx->vocab, 0, ctx->vocab);
            vk_barrier(cb);
            struct { uint64_t l, o; uint32_t v; } ap = { ctx->logitsBuf.addr, ctx->tokOutBuf.addr + (uint64_t)(count - 1) * 4, ctx->vocab };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->argmaxPipe);
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
            vkCmdDispatch(cb, 1, 1, 1);
        } else {
            vk_hc_mix(cb, ctx, ctx->outHcNorm.addr, &ctx->outHcDown, &ctx->outHcUp, ctx->resBuf.addr, ctx->hBuf.addr, ctx->hcInjBuf.addr, count, false);
            vk_gemv(cb, ctx, &ctx->lmHead, ctx->hBuf.addr, ctx->logitsBuf.addr, count, ctx->vocab, 0, ctx->vocab);
            vk_barrier(cb);
            struct { uint64_t l, o; uint32_t v; } ap = { ctx->logitsBuf.addr, ctx->tokOutBuf.addr, ctx->vocab };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->argmaxPipe);
            vkCmdPushConstants(cb, ctx->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
            vkCmdDispatch(cb, count, 1, 1);
        }
    }

    vkEndCommandBuffer(cb);
    vkResetFences(ctx->dev, 1, &ctx->fence);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) return -4;
    vkWaitForFences(ctx->dev, 1, &ctx->fence, VK_TRUE, UINT64_MAX);

    ctx->position += count;
    if (capture_snaps) { ctx->verifyStartPos = startPos; ctx->verifyCount = count; }
    if (out_tokens) {
        if (ctx->last == ctx->totalLayers && ctx->sampler.temperature > 0.0f && ctx->logitsBuf.mapped) {
            const float *lp = (const float *)ctx->logitsBuf.mapped;
            if (count > 1 && !capture_snaps) {
                out_tokens[count - 1] = qwen4_sample_logits(lp, ctx->vocab, &ctx->sampler);
            } else {
                for (uint32_t j = 0; j < count; j++) {
                    out_tokens[j] = qwen4_sample_logits(lp + (size_t)j * ctx->vocab, ctx->vocab, &ctx->sampler);
                }
            }
        } else {
            memcpy(out_tokens, ctx->tokOutBuf.mapped, count * 4);
        }
    }
    if (out_hidden) memcpy(out_hidden, ctx->resBuf.mapped, (size_t)count * 8192 * 4);
    return 0;
}

void qwen4_vulkan_stage_set_sampling(void *handle, float temperature, float top_p, uint32_t top_k, uint64_t seed) {
    if (!handle) return;
    VkStageCtx *ctx = (VkStageCtx *)handle;
    qwen4_sampler_configure(&ctx->sampler, temperature, top_p, top_k, seed);
}

int qwen4_vulkan_stage_commit_verify(void *handle, uint32_t accepted) {
    if (!handle) return -1;
    VkStageCtx *ctx = (VkStageCtx *)handle;
    if (accepted < 1 || accepted > ctx->verifyCount) return -2;
    ctx->position = ctx->verifyStartPos + accepted;
    if (accepted < ctx->verifyCount) {
        uint32_t idx = accepted - 1;
        vkResetCommandBuffer(ctx->cmd, 0);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        vkBeginCommandBuffer(ctx->cmd, &bi);
        for (uint32_t li = 0; li < ctx->numLayers; li++) {
            VkLayer *L = &ctx->layers[li];
            if (L->recurrent) {
                VkBufferCopy c1 = { (uint64_t)idx * 3 * 8192 * 4, 0, 3 * 8192 * 4 };
                VkBufferCopy c2 = { (uint64_t)idx * 32 * 128 * 128 * 4, 0, 32 * 128 * 128 * 4 };
                vkCmdCopyBuffer(ctx->cmd, L->convSnapBuf.buf, L->convState.buf, 1, &c1);
                vkCmdCopyBuffer(ctx->cmd, L->deltaSnapBuf.buf, L->deltaState.buf, 1, &c2);
            }
        }
        if (ctx->pleHistory.buf) {
            VkBufferCopy cp = { (uint64_t)idx * 9 * 8192 * 4, 0, 9 * 8192 * 4 };
            vkCmdCopyBuffer(ctx->cmd, ctx->pleSnapBuf.buf, ctx->pleHistory.buf, 1, &cp);
        }
        vkEndCommandBuffer(ctx->cmd);
        vkResetFences(ctx->dev, 1, &ctx->fence);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd };
        vkQueueSubmit(ctx->queue, 1, &si, ctx->fence);
        vkWaitForFences(ctx->dev, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    }
    return 0;
}

void qwen4_vulkan_stage_reset(void *handle) {
    if (!handle) return;
    VkStageCtx *ctx = (VkStageCtx *)handle;
    ctx->position = 0;
    for (uint32_t li = 0; li < ctx->numLayers; li++) {
        VkLayer *L = &ctx->layers[li];
        if (L->recurrent) {
            memset(L->convState.mapped, 0, L->convState.size);
            memset(L->deltaState.mapped, 0, L->deltaState.size);
        }
    }
    if (ctx->pleHistory.mapped) memset(ctx->pleHistory.mapped, 0, ctx->pleHistory.size);
}

uint64_t qwen4_vulkan_stage_allocated_bytes(void *handle) {
    return handle ? ((VkStageCtx *)handle)->allocatedBytes : 0;
}

void qwen4_vulkan_stage_destroy(void *handle) {
    if (!handle) return;
    VkStageCtx *ctx = (VkStageCtx *)handle;
    vkQueueWaitIdle(ctx->queue);
    for (uint32_t i = 0; i < ctx->ownedCount; i++) {
        VkBuf *b = &ctx->owned[i];
        if (b->mapped) vkUnmapMemory(ctx->dev, b->mem);
        if (b->buf) vkDestroyBuffer(ctx->dev, b->buf, NULL);
        if (b->mem) vkFreeMemory(ctx->dev, b->mem, NULL);
    }
    free(ctx->owned);
    free(ctx->layers);
    vkDestroyFence(ctx->dev, ctx->fence, NULL);
    vkDestroyCommandPool(ctx->dev, ctx->cmdPool, NULL);
    vkDestroyPipelineLayout(ctx->dev, ctx->pipeLayout, NULL);
    vkDestroyDevice(ctx->dev, NULL);
    vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}
