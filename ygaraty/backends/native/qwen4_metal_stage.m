// Unified Native Apple Silicon Metal Stage for Qwen4-35B-A3B.
// Runs all 40 layers (dense IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0/BF16, 4-stream HC,
// Layer-2 PLE, 30L Gated DeltaNet, 10L QSA Q8_0 KV, 40L routed MoE, lm_head,
// argmax) inside ONE SINGLE MTLCommandBuffer with zero wgpu-native overhead.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    MOE_IQ3_S = 0, MOE_IQ2_S = 1, MOE_IQ2_XS = 2, MOE_IQ2_XXS = 3,
    MOE_IQ1_M = 4, MOE_IQ1_S = 5, MOE_Q4_K = 6, MOE_IQ3_XXS = 7,
    MOE_Q4_0 = 8,
    MOE_KIND_COUNT = 9,
};
static const char *MOE_KIND_NAMES[MOE_KIND_COUNT] = {
    "IQ3_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S", "Q4_K", "IQ3_XXS", "Q4_0"
};

enum {
    DENSE_IQ4_XS = 0, DENSE_Q4_K = 1, DENSE_Q5_K = 2, DENSE_Q6_K = 3,
    DENSE_Q8_0 = 4, DENSE_Q4_0 = 5, DENSE_BF16 = 6, DENSE_F32 = 7,
    DENSE_KIND_COUNT = 8,
};
static const char *DENSE_KIND_NAMES[DENSE_KIND_COUNT] = {
    "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "BF16", "F32"
};

static int parse_moe_kind(NSString *s) {
    for (int i = 0; i < MOE_KIND_COUNT; i++) if ([s isEqualToString:@(MOE_KIND_NAMES[i])]) return i;
    return -1;
}
static int parse_dense_kind(NSString *s) {
    for (int i = 0; i < DENSE_KIND_COUNT; i++) if ([s isEqualToString:@(DENSE_KIND_NAMES[i])]) return i;
    return -1;
}

typedef struct {
    uint32_t gateRowBytes, gateExpBytes, upRowBytes, upExpBytes, downRowBytes, downExpBytes, tokens, pad;
} MoeParams;

typedef struct {
    uint32_t rows, cols, rowBytes, tokens, rowOffset, yStride, pad0, pad1;
} GemvParams;

typedef struct {
    uint32_t size, groups, inStride, inGroup, outStride, outGroup, wGroupStride;
    float eps;
} NormParams;

typedef struct { uint32_t n, width, streams, mode; float scale; } ElemParams;
typedef struct { uint32_t tokens, channels, saveSnaps, pad; } ConvParams;
typedef struct { uint32_t tokens, saveSnaps; } RecParams;
typedef struct { uint32_t tokens, heads, stride, headStride, pos; } RopeParams;
typedef struct { uint32_t tokens, pos, capacity, kvHeads; } KvParams;
typedef struct { uint32_t tokens, pos; float eps; uint32_t pad; } PoolParams;

@interface MetalMat : NSObject {
@public
    int kind;
    uint32_t rows, cols, rowBytes;
    id<MTLBuffer> buf;
}
@end
@implementation MetalMat @end

@interface MetalLayer : NSObject {
@public
    int index;
    BOOL recurrent;
    BOOL hasPle;
    // HC attn & ffn
    id<MTLBuffer> hcAttnNorm, hcFfnNorm;
    MetalMat *hcAttnDownInj, *hcAttnUp, *hcFfnDownInj, *hcFfnUp;
    // PLE (Layer 2)
    MetalMat *pleKey, *pleValue;
    id<MTLBuffer> pleNormKey, pleNormQuery, pleNormConv, pleConv1d;
    // Recurrent (DeltaNet)
    MetalMat *qkvGate, *ssmBetaAlpha, *ssmOut;
    id<MTLBuffer> ssmConv1d, ssmHead, ssmNorm; // ssmHead = [ssm_a(32), dt_bias(32)]
    id<MTLBuffer> convState, deltaState;
    id<MTLBuffer> convSnapBuf, deltaSnapBuf;
    // Attention (QSA)
    MetalMat *attnQ, *attnK, *attnV, *attnO, *idxKProj, *idxQProj;
    id<MTLBuffer> attnQNorm, attnKNorm, idxKNorm, idxQNorm;
    id<MTLBuffer> kCache, vCache, poolRing, poolCache;
    // MoE + Shared expert
    MetalMat *router, *sGate, *sUp, *sDown;
    id<MTLBuffer> sGateInp;
    int moeGateKind, moeUpKind, moeDownKind;
    uint32_t moeGateRow, moeGateExp, moeUpRow, moeUpExp, moeDownRow, moeDownExp;
    id<MTLBuffer> moeGateBuf, moeUpBuf, moeDownBuf;
}
@end
@implementation MetalLayer @end

@interface MetalMtp : NSObject {
@public
    id<MTLBuffer> embTable; // Q4_0 [vocab, 2048]
    id<MTLBuffer> enorm, hnorm;
    MetalMat *ehProj;
    id<MTLBuffer> hcAttnNorm, hcFfnNorm, hcHeadNorm;
    MetalMat *hcAttnDownInj, *hcAttnUp, *hcFfnDownInj, *hcFfnUp, *hcHeadDown, *hcHeadUp;
    MetalMat *attnQ, *attnK, *attnV, *attnO;
    id<MTLBuffer> attnQNorm, attnKNorm;
    id<MTLBuffer> kCache, vCache;
    MetalMat *router, *sGate, *sUp, *sDown, *lmHead;
    id<MTLBuffer> sGateInp;
    int moeGateKind, moeUpKind, moeDownKind;
    uint32_t moeGateRow, moeGateExp, moeUpRow, moeUpExp, moeDownRow, moeDownExp;
    id<MTLBuffer> moeGateBuf, moeUpBuf, moeDownBuf;
    id<MTLBuffer> embBuf, eNormBuf, hNormBuf, ehBuf, resBuf, hInBuf;
    uint32_t position;
}
@end
@implementation MetalMtp @end

@interface MetalStageCtx : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> gemvPipe[DENSE_KIND_COUNT];
    id<MTLComputePipelineState> gemvIq4xs2Pipe, gemvQ5k2Pipe;
    id<MTLComputePipelineState> fguPipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> gatePipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> upPipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> downPipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> normPipe, siluPipe, elemPipe, topkPipe, argmaxPipe, embedPipe;
    id<MTLComputePipelineState> embedQ4Pipe, mtpConcatPipe;
    id<MTLComputePipelineState> pleGatePipe, pleConvPipe, deltaConvPipe, deltaRecPipe;
    id<MTLComputePipelineState> ropePipe, kvStorePipe, denseAttnPipe;
    id<MTLComputePipelineState> qsaPoolPipe, qsaScorePipe, qsaTopkPipe, qsaSparsePipe;

    uint32_t first, last, totalLayers, context, vocab, maxTokens;
    uint32_t position, verifyStartPos, verifyCount;
    float eps;
    id<MTLBuffer> invFreq;
    id<MTLBuffer> embTable; // BF16 [vocab, 2048]
    id<MTLBuffer> outHcNorm;
    MetalMat *outHcDown, *outHcUp, *lmHead;
    NSMutableArray<MetalLayer *> *layers;
    MetalMtp *mtp;

    // PLE persistent history + verify snaps
    id<MTLBuffer> pleHistory;
    NSMutableArray<id<MTLBuffer>> *pleSnaps;

    // Shared / private scratch buffers (sized for maxTokens)
    id<MTLBuffer> tokInBuf, pleInBuf, resBuf, resVerifySnaps;
    id<MTLBuffer> hcNormBuf, hcLowBuf, hcActBuf, hcGateBuf, hcInjBuf, hBuf;
    id<MTLBuffer> pleKBuf, pleKNBuf, pleQBuf, pleVBuf, pleGatedBuf, pleNormBuf;
    id<MTLBuffer> qkvBuf, convOutBuf, zGateBuf, abBuf, deltaOutBuf, deltaNormBuf, blkOutBuf;
    id<MTLBuffer> attnQGBuf, attnQBuf, attnKBuf, attnKNBuf, attnVBuf, attnOutBuf;
    id<MTLBuffer> idxKRawBuf, idxQRawBuf, idxQBuf, idxScoresBuf, idxSelBuf;
    id<MTLBuffer> routerScoresBuf, topIdsBuf, topWeightsBuf, moeMidBuf, moeOutBuf;
    id<MTLBuffer> sGateBuf, sUpBuf, sOutBuf, sScaleBuf;
    id<MTLBuffer> logitsBuf, tokOutBuf;
}
@end
@implementation MetalStageCtx @end

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static id<MTLBuffer> load_raw_buf(id<MTLDevice> dev, int fd, uint64_t off, uint64_t nbytes) {
    uint64_t padded = (nbytes + 15ULL) & ~15ULL;
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)padded options:MTLResourceStorageModeShared];
    if (!b) return nil;
    uint8_t *dst = (uint8_t *)b.contents;
    uint64_t done = 0;
    while (done < nbytes) {
        ssize_t n = pread(fd, dst + done, (size_t)(nbytes - done), (off_t)(off + done));
        if (n <= 0) return nil;
        done += (uint64_t)n;
    }
    if (padded > nbytes) memset(dst + nbytes, 0, (size_t)(padded - nbytes));
    return b;
}

static id<MTLBuffer> load_f32_vec(id<MTLDevice> dev, int *fds, NSDictionary *tensors, NSString *name) {
    NSDictionary *t = tensors[name];
    if (!t) return nil;
    int shard = [t[@"shard"] intValue];
    uint64_t off = [t[@"offset"] unsignedLongLongValue];
    uint64_t nbytes = [t[@"nbytes"] unsignedLongLongValue];
    NSString *kind = t[@"kind"];
    if ([kind isEqualToString:@"F32"]) {
        return load_raw_buf(dev, fds[shard], off, nbytes);
    }
    if ([kind isEqualToString:@"BF16"]) {
        uint64_t count = nbytes / 2;
        uint16_t *tmp = (uint16_t *)malloc((size_t)nbytes);
        uint64_t done = 0;
        while (done < nbytes) {
            ssize_t n = pread(fds[shard], (uint8_t *)tmp + done, (size_t)(nbytes - done), (off_t)(off + done));
            if (n <= 0) { free(tmp); return nil; }
            done += (uint64_t)n;
        }
        id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)(count * 4) options:MTLResourceStorageModeShared];
        float *dst = (float *)b.contents;
        for (uint64_t i = 0; i < count; i++) dst[i] = bf16_to_f32(tmp[i]);
        free(tmp);
        return b;
    }
    return nil;
}

static MetalMat *load_mat(id<MTLDevice> dev, int *fds, NSDictionary *tensors, NSString *name) {
    NSDictionary *t = tensors[name];
    if (!t) return nil;
    int kind = parse_dense_kind(t[@"kind"]);
    if (kind < 0) {
        fprintf(stderr, "[metal_stage] unsupported dense kind %s for %s\n",
                [t[@"kind"] UTF8String], name.UTF8String);
        return nil;
    }
    NSArray *sh = t[@"shape"];
    int shard = [t[@"shard"] intValue];
    uint64_t off = [t[@"offset"] unsignedLongLongValue];
    uint64_t nbytes = [t[@"nbytes"] unsignedLongLongValue];
    MetalMat *m = [MetalMat new];
    m->kind = kind;
    m->rows = [sh[0] unsignedIntValue];
    m->cols = [sh[1] unsignedIntValue];
    m->rowBytes = [t[@"row_bytes"] unsignedIntValue];
    m->buf = load_raw_buf(dev, fds[shard], off, nbytes);
    return m->buf ? m : nil;
}

static inline void enc_gemv(id<MTLComputeCommandEncoder> enc, MetalStageCtx *ctx, MetalMat *m,
                            id<MTLBuffer> x, uint64_t xOff, id<MTLBuffer> y, uint64_t yOff,
                            uint32_t tokens, uint32_t rows, uint32_t rowOffset, uint32_t yStride) {
    GemvParams gp = { rows ? rows : m->rows, m->cols, m->rowBytes, tokens, rowOffset, yStride, 0, 0 };
    if (tokens == 2 && (m->kind == DENSE_IQ4_XS || m->kind == DENSE_Q5_K)) {
        [enc setComputePipelineState:(m->kind == DENSE_IQ4_XS ? ctx->gemvIq4xs2Pipe : ctx->gemvQ5k2Pipe)];
        [enc setBuffer:m->buf offset:0 atIndex:0];
        [enc setBuffer:x offset:(NSUInteger)xOff atIndex:1];
        [enc setBuffer:y offset:(NSUInteger)yOff atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((gp.rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    [enc setComputePipelineState:ctx->gemvPipe[m->kind]];
    [enc setBuffer:m->buf offset:0 atIndex:0];
    [enc setBuffer:x offset:(NSUInteger)xOff atIndex:1];
    [enc setBuffer:y offset:(NSUInteger)yOff atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((gp.rows + 3u) / 4u, tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

static inline void enc_norm(id<MTLComputeCommandEncoder> enc, MetalStageCtx *ctx,
                            id<MTLBuffer> x, uint64_t xOff, id<MTLBuffer> w, id<MTLBuffer> y, uint64_t yOff,
                            uint32_t tokens, uint32_t size, uint32_t groups,
                            uint32_t inStride, uint32_t inGroup, uint32_t wGroupStride) {
    NormParams np = {
        size, groups,
        inStride ? inStride : size * groups,
        inGroup ? inGroup : size,
        size * groups, size, wGroupStride, ctx->eps
    };
    [enc setComputePipelineState:ctx->normPipe];
    [enc setBuffer:x offset:(NSUInteger)xOff atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:y offset:(NSUInteger)yOff atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(tokens * groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void enc_elem(id<MTLComputeCommandEncoder> enc, MetalStageCtx *ctx,
                            uint32_t mode, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> y,
                            uint32_t n, uint32_t width, uint32_t streams, float scale) {
    ElemParams ep = { n, width, streams, mode, scale };
    [enc setComputePipelineState:ctx->elemPipe];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_hc_mix_off(id<MTLComputeCommandEncoder> enc, MetalStageCtx *ctx,
                           id<MTLBuffer> normW, MetalMat *downInj, MetalMat *upM,
                           id<MTLBuffer> res, uint64_t resOff, id<MTLBuffer> hOut, id<MTLBuffer> injOut,
                           uint32_t tokens, BOOL hasInject) {
    uint32_t rank = upM->cols; // 256
    enc_norm(enc, ctx, res, resOff, normW, ctx->hcNormBuf, 0, tokens, 2048, 4, 8192, 2048, 2048);
    enc_gemv(enc, ctx, downInj, ctx->hcNormBuf, 0, ctx->hcLowBuf, 0, tokens, rank, 0, rank);
    enc_elem(enc, ctx, 0, ctx->hcLowBuf, ctx->hcLowBuf, ctx->hcActBuf, tokens * rank, 1, 4, 0.25f);
    enc_gemv(enc, ctx, upM, ctx->hcActBuf, 0, ctx->hcGateBuf, 0, tokens, 8192, 0, 8192);
    enc_elem(enc, ctx, 1, ctx->hcNormBuf, ctx->hcGateBuf, hOut, tokens * 2048, 2048, 4, 1.0f);
    if (hasInject) {
        enc_gemv(enc, ctx, downInj, ctx->hcNormBuf, 0, injOut, 0, tokens, 4, rank, 4);
    }
}

static void enc_hc_mix(id<MTLComputeCommandEncoder> enc, MetalStageCtx *ctx,
                       id<MTLBuffer> normW, MetalMat *downInj, MetalMat *upM,
                       id<MTLBuffer> res, id<MTLBuffer> hOut, id<MTLBuffer> injOut,
                       uint32_t tokens, BOOL hasInject) {
    enc_hc_mix_off(enc, ctx, normW, downInj, upM, res, 0, hOut, injOut, tokens, hasInject);
}

void *qwen4_metal_stage_create(const char *shader_dir, const char *manifest_path,
                               uint32_t first, uint32_t last, uint32_t context_override, uint32_t max_tokens) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSError *err = nil;
        NSString *sdir = @(shader_dir);
        NSString *tbl = [NSString stringWithContentsOfFile:[sdir stringByAppendingPathComponent:@"qwen4_metal_iq_tables.h"] encoding:NSUTF8StringEncoding error:&err];
        NSString *moe = [NSString stringWithContentsOfFile:[sdir stringByAppendingPathComponent:@"qwen4_metal_moe.metal"] encoding:NSUTF8StringEncoding error:&err];
        NSString *stg = [NSString stringWithContentsOfFile:[sdir stringByAppendingPathComponent:@"qwen4_metal_stage.metal"] encoding:NSUTF8StringEncoding error:&err];
        if (!tbl || !moe || !stg) { fprintf(stderr, "[metal_stage] failed reading metal sources\n"); return NULL; }
        moe = [moe stringByReplacingOccurrencesOfString:@"#include \"qwen4_metal_iq_tables.h\"" withString:tbl];
        stg = [stg stringByReplacingOccurrencesOfString:@"#include \"qwen4_metal_moe.metal\"" withString:moe];
        id<MTLLibrary> lib = [dev newLibraryWithSource:stg options:[MTLCompileOptions new] error:&err];
        if (!lib) {
            fprintf(stderr, "[metal_stage] compile failed: %s\n", err.localizedDescription.UTF8String);
            return NULL;
        }

        NSData *mdata = [NSData dataWithContentsOfFile:@(manifest_path)];
        NSDictionary *manifest = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
        if (!manifest) { fprintf(stderr, "[metal_stage] invalid manifest json\n"); return NULL; }
        NSDictionary *cfg = manifest[@"config"];
        NSDictionary *tensors = manifest[@"tensors"];
        NSArray *paths = manifest[@"paths"];
        int nfds = (int)paths.count;
        int *fds = (int *)malloc(sizeof(int) * (size_t)nfds);
        for (int i = 0; i < nfds; i++) {
            fds[i] = open([paths[i] UTF8String], O_RDONLY);
            if (fds[i] < 0) { for (int j = 0; j < i; j++) close(fds[j]); free(fds); return NULL; }
        }

        MetalStageCtx *ctx = [MetalStageCtx new];
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->first = first;
        ctx->last = last;
        ctx->totalLayers = [cfg[@"layers"] unsignedIntValue];
        ctx->context = context_override ? context_override : [cfg[@"context"] unsignedIntValue];
        ctx->eps = [cfg[@"eps"] floatValue];
        ctx->maxTokens = max_tokens;
        ctx->vocab = [tensors[@"token_embd.weight"][@"shape"][0] unsignedIntValue];
        ctx->position = 0;
        NSArray *recArr = cfg[@"recurrent"];
        NSArray *pleArr = cfg[@"ple_layers"];

        // Build pipelines
        #define MK_PIPE(field, name) do { \
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)]; \
            ctx->field = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil; \
            if (!ctx->field) { fprintf(stderr, "[metal_stage] pipeline %s failed: %s\n", name, err ? err.localizedDescription.UTF8String : "missing"); goto fail; } \
        } while(0)

        for (int k = 0; k < DENSE_KIND_COUNT; k++) {
            char nm[64]; snprintf(nm, sizeof(nm), "gemv_%s", DENSE_KIND_NAMES[k]);
            MK_PIPE(gemvPipe[k], nm);
        }
        MK_PIPE(gemvIq4xs2Pipe, "gemv_IQ4_XS_2");
        MK_PIPE(gemvQ5k2Pipe, "gemv_Q5_K_2");
        for (int k = 0; k < MOE_KIND_COUNT; k++) {
            char nm[64];
            snprintf(nm, sizeof(nm), "moe_fgu_%s", MOE_KIND_NAMES[k]); MK_PIPE(fguPipe[k], nm);
            snprintf(nm, sizeof(nm), "moe_gate_%s", MOE_KIND_NAMES[k]); MK_PIPE(gatePipe[k], nm);
            snprintf(nm, sizeof(nm), "moe_up_%s", MOE_KIND_NAMES[k]); MK_PIPE(upPipe[k], nm);
            snprintf(nm, sizeof(nm), "moe_down_%s", MOE_KIND_NAMES[k]); MK_PIPE(downPipe[k], nm);
        }
        MK_PIPE(normPipe, "rms_norm");
        MK_PIPE(siluPipe, "silu_mul");
        MK_PIPE(elemPipe, "qwen4_element");
        MK_PIPE(topkPipe, "moe_topk");
        MK_PIPE(argmaxPipe, "argmax_vocab");
        MK_PIPE(embedPipe, "embed_bf16_broadcast");
        MK_PIPE(embedQ4Pipe, "embed_q4_0");
        MK_PIPE(mtpConcatPipe, "mtp_concat");
        MK_PIPE(pleGatePipe, "ple_gate");
        MK_PIPE(pleConvPipe, "ple_conv");
        MK_PIPE(deltaConvPipe, "delta_conv");
        MK_PIPE(deltaRecPipe, "delta_recurrence");
        MK_PIPE(ropePipe, "partial_rope");
        MK_PIPE(kvStorePipe, "kv_store_q8");
        MK_PIPE(denseAttnPipe, "dense_attn_q8");
        MK_PIPE(qsaPoolPipe, "qsa_pool_update");
        MK_PIPE(qsaScorePipe, "qsa_score");
        MK_PIPE(qsaTopkPipe, "qsa_topk_512");
        MK_PIPE(qsaSparsePipe, "qsa_sparse_attn_q8");
        #undef MK_PIPE

        // RoPE inv_freq
        ctx->invFreq = [dev newBufferWithLength:32 * sizeof(float) options:MTLResourceStorageModeShared];
        float *invP = (float *)ctx->invFreq.contents;
        double theta = [cfg[@"rope_theta"] doubleValue];
        for (int j = 0; j < 32; j++) invP[j] = (float)pow(theta, -2.0 * j / 64.0);

        if (first == 0) {
            NSDictionary *te = tensors[@"token_embd.weight"];
            ctx->embTable = load_raw_buf(dev, fds[[te[@"shard"] intValue]], [te[@"offset"] unsignedLongLongValue], [te[@"nbytes"] unsignedLongLongValue]);
            if (!ctx->embTable) goto fail;
        }
        if (last == ctx->totalLayers) {
            ctx->outHcNorm = load_f32_vec(dev, fds, tensors, @"output_hc_norm.weight");
            ctx->outHcDown = load_mat(dev, fds, tensors, @"output_hc_down.weight");
            ctx->outHcUp = load_mat(dev, fds, tensors, @"output_hc_up.weight");
            ctx->lmHead = load_mat(dev, fds, tensors, tensors[@"output.weight"] ? @"output.weight" : @"token_embd.weight");
            if (!ctx->outHcNorm || !ctx->outHcDown || !ctx->outHcUp || !ctx->lmHead) goto fail;
        }

        ctx->layers = [NSMutableArray arrayWithCapacity:(last - first)];
        for (uint32_t i = first; i < last; i++) {
            NSString *p = [NSString stringWithFormat:@"blk.%u.", i];
            MetalLayer *L = [MetalLayer new];
            L->index = (int)i;
            L->recurrent = [recArr[i] boolValue];
            L->hasPle = [pleArr containsObject:@(i)];
            L->hcAttnNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"hc_attn_norm.weight"]);
            L->hcAttnDownInj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_attn_down_inject.weight"]);
            L->hcAttnUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_attn_up.weight"]);
            L->hcFfnNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"hc_ffn_norm.weight"]);
            L->hcFfnDownInj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_ffn_down_inject.weight"]);
            L->hcFfnUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_ffn_up.weight"]);
            if (!L->hcAttnNorm || !L->hcAttnDownInj || !L->hcAttnUp || !L->hcFfnNorm || !L->hcFfnDownInj || !L->hcFfnUp) goto fail;

            if (L->hasPle) {
                L->pleKey = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ple_key.weight"]);
                L->pleValue = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ple_value.weight"]);
                L->pleNormKey = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ple_norm_key.weight"]);
                L->pleNormQuery = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ple_norm_query.weight"]);
                L->pleNormConv = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ple_norm_conv.weight"]);
                L->pleConv1d = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ple_conv1d.weight"]);
                ctx->pleHistory = [dev newBufferWithLength:9 * 8192 * 4 options:MTLResourceStorageModeShared];
                memset(ctx->pleHistory.contents, 0, ctx->pleHistory.length);
                ctx->pleSnaps = [NSMutableArray array];
                for (uint32_t s = 0; s + 1 < max_tokens; s++) {
                    [ctx->pleSnaps addObject:[dev newBufferWithLength:9 * 8192 * 4 options:MTLResourceStorageModePrivate]];
                }
            }

            if (L->recurrent) {
                L->qkvGate = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_qkv_gate.weight"]);
                L->ssmBetaAlpha = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ssm_beta_alpha.weight"]);
                L->ssmOut = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ssm_out.weight"]);
                L->ssmConv1d = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ssm_conv1d.weight"]);
                L->ssmNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ssm_norm.weight"]);
                id<MTLBuffer> ssmA = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ssm_a"]);
                id<MTLBuffer> ssmDt = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ssm_dt.bias"]);
                L->ssmHead = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
                memcpy(L->ssmHead.contents, ssmA.contents, 32 * 4);
                memcpy((float *)L->ssmHead.contents + 32, ssmDt.contents, 32 * 4);
                L->convState = [dev newBufferWithLength:3 * 8192 * 4 options:MTLResourceStorageModeShared];
                L->deltaState = [dev newBufferWithLength:32 * 128 * 128 * 4 options:MTLResourceStorageModeShared];
                memset(L->convState.contents, 0, L->convState.length);
                memset(L->deltaState.contents, 0, L->deltaState.length);
                uint32_t nSnaps = max_tokens > 1 ? (max_tokens - 1) : 1;
                L->convSnapBuf = [dev newBufferWithLength:(size_t)nSnaps * 3 * 8192 * 4 options:MTLResourceStorageModePrivate];
                L->deltaSnapBuf = [dev newBufferWithLength:(size_t)nSnaps * 32 * 128 * 128 * 4 options:MTLResourceStorageModePrivate];
            } else {
                L->attnQ = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_q.weight"]);
                L->attnK = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_k.weight"]);
                L->attnV = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_v.weight"]);
                L->attnO = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_output.weight"]);
                L->attnQNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"attn_q_norm.weight"]);
                L->attnKNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"attn_k_norm.weight"]);
                L->idxKProj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"indexer.k_proj.weight"]);
                L->idxQProj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"indexer.q_proj.weight"]);
                L->idxKNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"indexer.k_norm.weight"]);
                L->idxQNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"indexer.q_norm.weight"]);
                size_t kvBytes = (size_t)ctx->context * 2 * 272;
                L->kCache = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
                L->vCache = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
                L->poolRing = [dev newBufferWithLength:4 * 128 * 4 options:MTLResourceStorageModePrivate];
                L->poolCache = [dev newBufferWithLength:((ctx->context + 3) / 4) * 128 * 4 options:MTLResourceStorageModePrivate];
            }

            L->router = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_gate_inp.weight"]);
            L->sGate = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_gate_shexp.weight"]);
            L->sUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_up_shexp.weight"]);
            L->sDown = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_down_shexp.weight"]);
            L->sGateInp = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ffn_gate_inp_shexp.weight"]);

            NSDictionary *mg = tensors[[p stringByAppendingString:@"ffn_gate_exps.weight"]];
            NSDictionary *mu = tensors[[p stringByAppendingString:@"ffn_up_exps.weight"]];
            NSDictionary *md = tensors[[p stringByAppendingString:@"ffn_down_exps.weight"]];
            L->moeGateKind = parse_moe_kind(mg[@"kind"]);
            L->moeUpKind = parse_moe_kind(mu[@"kind"]);
            L->moeDownKind = parse_moe_kind(md[@"kind"]);
            if (L->moeGateKind < 0 || L->moeUpKind < 0 || L->moeDownKind < 0) goto fail;
            L->moeGateRow = [mg[@"row_bytes"] unsignedIntValue];
            L->moeGateExp = (uint32_t)([mg[@"nbytes"] unsignedLongLongValue] / 256ULL);
            L->moeUpRow = [mu[@"row_bytes"] unsignedIntValue];
            L->moeUpExp = (uint32_t)([mu[@"nbytes"] unsignedLongLongValue] / 256ULL);
            L->moeDownRow = [md[@"row_bytes"] unsignedIntValue];
            L->moeDownExp = (uint32_t)([md[@"nbytes"] unsignedLongLongValue] / 256ULL);
            L->moeGateBuf = load_raw_buf(dev, fds[[mg[@"shard"] intValue]], [mg[@"offset"] unsignedLongLongValue], [mg[@"nbytes"] unsignedLongLongValue]);
            L->moeUpBuf = load_raw_buf(dev, fds[[mu[@"shard"] intValue]], [mu[@"offset"] unsignedLongLongValue], [mu[@"nbytes"] unsignedLongLongValue]);
            L->moeDownBuf = load_raw_buf(dev, fds[[md[@"shard"] intValue]], [md[@"offset"] unsignedLongLongValue], [md[@"nbytes"] unsignedLongLongValue]);
            if (!L->moeGateBuf || !L->moeUpBuf || !L->moeDownBuf) goto fail;
            [ctx->layers addObject:L];
        }

        // Scratch buffers
        MTLResourceOptions sh = MTLResourceStorageModeShared;
        MTLResourceOptions pr = MTLResourceStorageModePrivate;
        uint32_t T = max_tokens;
        ctx->tokInBuf = [dev newBufferWithLength:T * 4 options:sh];
        ctx->pleInBuf = [dev newBufferWithLength:T * 2048 * 4 options:sh];
        ctx->resBuf = [dev newBufferWithLength:T * 8192 * 4 options:sh];
        ctx->hcNormBuf = [dev newBufferWithLength:T * 8192 * 4 options:pr];
        ctx->hcLowBuf = [dev newBufferWithLength:T * 256 * 4 options:pr];
        ctx->hcActBuf = [dev newBufferWithLength:T * 256 * 4 options:pr];
        ctx->hcGateBuf = [dev newBufferWithLength:T * 8192 * 4 options:pr];
        ctx->hcInjBuf = [dev newBufferWithLength:T * 4 * 4 options:pr];
        ctx->hBuf = [dev newBufferWithLength:T * 2048 * 4 options:pr];
        ctx->pleKBuf = [dev newBufferWithLength:8192 * 4 options:pr];
        ctx->pleKNBuf = [dev newBufferWithLength:8192 * 4 options:pr];
        ctx->pleQBuf = [dev newBufferWithLength:8192 * 4 options:pr];
        ctx->pleVBuf = [dev newBufferWithLength:2048 * 4 options:pr];
        ctx->pleGatedBuf = [dev newBufferWithLength:8192 * 4 options:pr];
        ctx->pleNormBuf = [dev newBufferWithLength:8192 * 4 options:pr];
        ctx->qkvBuf = [dev newBufferWithLength:T * 8192 * 4 options:pr];
        ctx->convOutBuf = [dev newBufferWithLength:T * 8192 * 4 options:pr];
        ctx->zGateBuf = [dev newBufferWithLength:T * 4096 * 4 options:pr];
        ctx->abBuf = [dev newBufferWithLength:T * 64 * 4 options:pr];
        ctx->deltaOutBuf = [dev newBufferWithLength:T * 4096 * 4 options:pr];
        ctx->deltaNormBuf = [dev newBufferWithLength:T * 4096 * 4 options:pr];
        ctx->blkOutBuf = [dev newBufferWithLength:T * 2048 * 4 options:pr];
        ctx->attnQGBuf = [dev newBufferWithLength:T * 8192 * 4 options:pr];
        ctx->attnQBuf = [dev newBufferWithLength:T * 4096 * 4 options:pr];
        ctx->attnKBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->attnKNBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->attnVBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->attnOutBuf = [dev newBufferWithLength:T * 4096 * 4 options:pr];
        ctx->idxKRawBuf = [dev newBufferWithLength:T * 128 * 4 options:pr];
        ctx->idxQRawBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->idxQBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->idxScoresBuf = [dev newBufferWithLength:((ctx->context + 3) / 4) * 4 options:pr];
        ctx->idxSelBuf = [dev newBufferWithLength:512 * 4 options:pr];
        ctx->routerScoresBuf = [dev newBufferWithLength:T * 256 * 4 options:pr];
        ctx->topIdsBuf = [dev newBufferWithLength:T * 8 * 4 options:pr];
        ctx->topWeightsBuf = [dev newBufferWithLength:T * 8 * 4 options:pr];
        ctx->moeMidBuf = [dev newBufferWithLength:T * 8 * 512 * 4 options:pr];
        ctx->moeOutBuf = [dev newBufferWithLength:T * 2048 * 4 options:pr];
        ctx->sGateBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->sUpBuf = [dev newBufferWithLength:T * 512 * 4 options:pr];
        ctx->sOutBuf = [dev newBufferWithLength:T * 2048 * 4 options:pr];
        ctx->sScaleBuf = [dev newBufferWithLength:T * 4 options:pr];
        ctx->logitsBuf = [dev newBufferWithLength:T * ctx->vocab * 4 options:pr];
        ctx->tokOutBuf = [dev newBufferWithLength:T * 4 options:sh];

        for (int i = 0; i < nfds; i++) close(fds[i]);
        free(fds);
        return (__bridge_retained void *)ctx;
    fail:
        for (int i = 0; i < nfds; i++) close(fds[i]);
        free(fds);
        return NULL;
    }
}

int qwen4_metal_stage_forward(
    void *handle,
    const uint32_t *tokens,
    const float *ple_embs,
    uint32_t count,
    const float *hidden_in,
    uint32_t *out_tokens,
    float *out_hidden,
    int capture_snaps
) {
    @autoreleasepool {
        if (!handle || count < 1) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        if (count > ctx->maxTokens || ctx->position + count > ctx->context) return -2;

        memcpy(ctx->tokInBuf.contents, tokens, count * sizeof(uint32_t));
        if (ple_embs) memcpy(ctx->pleInBuf.contents, ple_embs, (size_t)count * 2048 * sizeof(float));
        if (ctx->first > 0 && hidden_in) memcpy(ctx->resBuf.contents, hidden_in, (size_t)count * 8192 * sizeof(float));

        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (ctx->first == 0) {
            [enc setComputePipelineState:ctx->embedPipe];
            [enc setBuffer:ctx->embTable offset:0 atIndex:0];
            [enc setBuffer:ctx->tokInBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->resBuf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        uint32_t startPos = ctx->position;
        for (MetalLayer *L in ctx->layers) {
            // PLE on Layer 2
            if (L->hasPle && ple_embs) {
                for (uint32_t j = 0; j < count; j++) {
                    uint64_t rOff = (uint64_t)j * 8192 * 4;
                    uint64_t pOff = (uint64_t)j * 2048 * 4;
                    enc_gemv(enc, ctx, L->pleKey, ctx->pleInBuf, pOff, ctx->pleKBuf, 0, 1, 8192, 0, 8192);
                    enc_gemv(enc, ctx, L->pleValue, ctx->pleInBuf, pOff, ctx->pleVBuf, 0, 1, 2048, 0, 2048);
                    enc_norm(enc, ctx, ctx->pleKBuf, 0, L->pleNormKey, ctx->pleKNBuf, 0, 1, 2048, 4, 8192, 2048, 2048);
                    enc_norm(enc, ctx, ctx->resBuf, rOff, L->pleNormQuery, ctx->pleQBuf, 0, 1, 2048, 4, 8192, 2048, 2048);
                    [enc setComputePipelineState:ctx->pleGatePipe];
                    [enc setBuffer:ctx->pleKNBuf offset:0 atIndex:0];
                    [enc setBuffer:ctx->pleQBuf offset:0 atIndex:1];
                    [enc setBuffer:ctx->pleVBuf offset:0 atIndex:2];
                    [enc setBuffer:ctx->pleGatedBuf offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_norm(enc, ctx, ctx->pleGatedBuf, 0, L->pleNormConv, ctx->pleNormBuf, 0, 1, 2048, 4, 8192, 2048, 2048);
                    [enc setComputePipelineState:ctx->pleConvPipe];
                    [enc setBuffer:ctx->pleNormBuf offset:0 atIndex:0];
                    [enc setBuffer:L->pleConv1d offset:0 atIndex:1];
                    [enc setBuffer:ctx->pleHistory offset:0 atIndex:2];
                    [enc setBuffer:ctx->resBuf offset:(NSUInteger)rOff atIndex:3];
                    [enc setBuffer:ctx->pleGatedBuf offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(8192 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (capture_snaps && j + 1 < count) {
                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        [blit copyFromBuffer:ctx->pleHistory sourceOffset:0 toBuffer:ctx->pleSnaps[j] destinationOffset:0 size:9 * 8192 * 4];
                        [blit endEncoding];
                        enc = [cb computeCommandEncoder];
                    }
                }
            }

            // Attention HC mix
            enc_hc_mix(enc, ctx, L->hcAttnNorm, L->hcAttnDownInj, L->hcAttnUp, ctx->resBuf, ctx->hBuf, ctx->hcInjBuf, count, YES);

            if (L->recurrent) {
                enc_gemv(enc, ctx, L->qkvGate, ctx->hBuf, 0, ctx->qkvBuf, 0, count, 8192, 0, 8192);
                enc_gemv(enc, ctx, L->qkvGate, ctx->hBuf, 0, ctx->zGateBuf, 0, count, 4096, 8192, 4096);
                enc_gemv(enc, ctx, L->ssmBetaAlpha, ctx->hBuf, 0, ctx->abBuf, 0, count, 64, 0, 64);

                uint32_t saveS = (capture_snaps && count > 1) ? 1u : 0u;
                ConvParams cp = { count, 8192, saveS, 0 };
                [enc setComputePipelineState:ctx->deltaConvPipe];
                [enc setBuffer:ctx->qkvBuf offset:0 atIndex:0];
                [enc setBuffer:L->ssmConv1d offset:0 atIndex:1];
                [enc setBuffer:L->convState offset:0 atIndex:2];
                [enc setBuffer:ctx->convOutBuf offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc setBuffer:L->convSnapBuf offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                RecParams rp = { count, saveS };
                [enc setComputePipelineState:ctx->deltaRecPipe];
                [enc setBuffer:ctx->convOutBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->abBuf offset:0 atIndex:1];
                [enc setBuffer:L->ssmHead offset:0 atIndex:2];
                [enc setBuffer:L->deltaState offset:0 atIndex:3];
                [enc setBuffer:ctx->deltaOutBuf offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc setBuffer:L->deltaSnapBuf offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                enc_norm(enc, ctx, ctx->deltaOutBuf, 0, L->ssmNorm, ctx->deltaNormBuf, 0, count, 128, 32, 4096, 128, 0);
                enc_elem(enc, ctx, 3, ctx->deltaNormBuf, ctx->zGateBuf, ctx->deltaOutBuf, count * 4096, 1, 1, 1.0f);
                enc_gemv(enc, ctx, L->ssmOut, ctx->deltaOutBuf, 0, ctx->blkOutBuf, 0, count, 2048, 0, 2048);
            } else {
                // QSA Full Attention
                enc_gemv(enc, ctx, L->attnQ, ctx->hBuf, 0, ctx->attnQGBuf, 0, count, 8192, 0, 8192);
                enc_gemv(enc, ctx, L->attnK, ctx->hBuf, 0, ctx->attnKBuf, 0, count, 512, 0, 512);
                enc_gemv(enc, ctx, L->attnV, ctx->hBuf, 0, ctx->attnVBuf, 0, count, 512, 0, 512);
                if (L->idxKProj) {
                    enc_gemv(enc, ctx, L->idxKProj, ctx->hBuf, 0, ctx->idxKRawBuf, 0, count, 128, 0, 128);
                }
                enc_norm(enc, ctx, ctx->attnQGBuf, 0, L->attnQNorm, ctx->attnQBuf, 0, count, 256, 16, 8192, 512, 0);
                enc_norm(enc, ctx, ctx->attnKBuf, 0, L->attnKNorm, ctx->attnKNBuf, 0, count, 256, 2, 512, 256, 0);
                RopeParams rq = { count, 16, 4096, 256, startPos };
                [enc setComputePipelineState:ctx->ropePipe];
                [enc setBuffer:ctx->attnQBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->invFreq offset:0 atIndex:1];
                [enc setBytes:&rq length:sizeof(rq) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(count * 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                RopeParams rk = { count, 2, 512, 256, startPos };
                [enc setBuffer:ctx->attnKNBuf offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(count * 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                KvParams kvp = { count, startPos, ctx->context, 2 };
                [enc setComputePipelineState:ctx->kvStorePipe];
                [enc setBuffer:ctx->attnKNBuf offset:0 atIndex:0];
                [enc setBuffer:L->kCache offset:0 atIndex:1];
                [enc setBytes:&kvp length:sizeof(kvp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(2, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:ctx->attnVBuf offset:0 atIndex:0];
                [enc setBuffer:L->vCache offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(2, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (L->idxKProj) {
                    PoolParams pp = { count, startPos, ctx->eps, 0 };
                    [enc setComputePipelineState:ctx->qsaPoolPipe];
                    [enc setBuffer:ctx->idxKRawBuf offset:0 atIndex:0];
                    [enc setBuffer:L->idxKNorm offset:0 atIndex:1];
                    [enc setBuffer:ctx->invFreq offset:0 atIndex:2];
                    [enc setBuffer:L->poolRing offset:0 atIndex:3];
                    [enc setBuffer:L->poolCache offset:0 atIndex:4];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (startPos + count <= 2048 || !L->idxQProj) {
                    [enc setComputePipelineState:ctx->denseAttnPipe];
                    [enc setBuffer:ctx->attnQBuf offset:0 atIndex:0];
                    [enc setBuffer:L->kCache offset:0 atIndex:1];
                    [enc setBuffer:L->vCache offset:0 atIndex:2];
                    [enc setBuffer:ctx->attnQGBuf offset:0 atIndex:3];
                    [enc setBuffer:ctx->attnOutBuf offset:0 atIndex:4];
                    [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(16, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_gemv(enc, ctx, L->idxQProj, ctx->hBuf, 0, ctx->idxQRawBuf, 0, count, 512, 0, 512);
                    enc_norm(enc, ctx, ctx->idxQRawBuf, 0, L->idxQNorm, ctx->idxQBuf, 0, count, 128, 4, 512, 128, 0);
                    RopeParams riq = { count, 4, 512, 128, startPos };
                    [enc setComputePipelineState:ctx->ropePipe];
                    [enc setBuffer:ctx->idxQBuf offset:0 atIndex:0];
                    [enc setBuffer:ctx->invFreq offset:0 atIndex:1];
                    [enc setBytes:&riq length:sizeof(riq) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(count * 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    for (uint32_t j = 0; j < count; j++) {
                        uint32_t pos = startPos + j;
                        KvParams kv1 = { 1, pos, ctx->context, 2 };
                        if (pos >= 2048) {
                            uint32_t nPools = pos >> 2;
                            [enc setComputePipelineState:ctx->qsaScorePipe];
                            [enc setBuffer:ctx->idxQBuf offset:(NSUInteger)j * 512 * 4 atIndex:0];
                            [enc setBuffer:L->poolCache offset:0 atIndex:1];
                            [enc setBuffer:ctx->idxScoresBuf offset:0 atIndex:2];
                            [enc setBytes:&nPools length:4 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((nPools + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [enc setComputePipelineState:ctx->qsaTopkPipe];
                            [enc setBuffer:ctx->idxScoresBuf offset:0 atIndex:0];
                            [enc setBuffer:ctx->idxSelBuf offset:0 atIndex:1];
                            [enc setBytes:&nPools length:4 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc setComputePipelineState:ctx->qsaSparsePipe];
                            [enc setBuffer:ctx->attnQBuf offset:(NSUInteger)j * 4096 * 4 atIndex:0];
                            [enc setBuffer:L->kCache offset:0 atIndex:1];
                            [enc setBuffer:L->vCache offset:0 atIndex:2];
                            [enc setBuffer:ctx->attnQGBuf offset:(NSUInteger)j * 8192 * 4 atIndex:3];
                            [enc setBuffer:ctx->idxSelBuf offset:0 atIndex:4];
                            [enc setBuffer:ctx->attnOutBuf offset:(NSUInteger)j * 4096 * 4 atIndex:5];
                            [enc setBytes:&kv1 length:sizeof(kv1) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            [enc setComputePipelineState:ctx->denseAttnPipe];
                            [enc setBuffer:ctx->attnQBuf offset:(NSUInteger)j * 4096 * 4 atIndex:0];
                            [enc setBuffer:L->kCache offset:0 atIndex:1];
                            [enc setBuffer:L->vCache offset:0 atIndex:2];
                            [enc setBuffer:ctx->attnQGBuf offset:(NSUInteger)j * 8192 * 4 atIndex:3];
                            [enc setBuffer:ctx->attnOutBuf offset:(NSUInteger)j * 4096 * 4 atIndex:4];
                            [enc setBytes:&kv1 length:sizeof(kv1) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }
                enc_gemv(enc, ctx, L->attnO, ctx->attnOutBuf, 0, ctx->blkOutBuf, 0, count, 2048, 0, 2048);
            }
            // Add attention residual
            enc_elem(enc, ctx, 2, ctx->blkOutBuf, ctx->hcInjBuf, ctx->resBuf, count * 8192, 2048, 4, 0.25f);

            // FFN HC mix
            enc_hc_mix(enc, ctx, L->hcFfnNorm, L->hcFfnDownInj, L->hcFfnUp, ctx->resBuf, ctx->hBuf, ctx->hcInjBuf, count, YES);

            // Router + Top-8 + Native Metal MoE (40/40 resident!) + Shared Expert
            enc_gemv(enc, ctx, L->router, ctx->hBuf, 0, ctx->routerScoresBuf, 0, count, 256, 0, 256);
            [enc setComputePipelineState:ctx->topkPipe];
            [enc setBuffer:ctx->routerScoresBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->topWeightsBuf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MoeParams mp = { L->moeGateRow, L->moeGateExp, L->moeUpRow, L->moeUpExp, L->moeDownRow, L->moeDownExp, count, 0 };
            MTLSize tg = MTLSizeMake(32, 4, 1);
            if (L->moeGateKind == L->moeUpKind) {
                [enc setComputePipelineState:ctx->fguPipe[L->moeGateKind]];
                [enc setBuffer:L->moeGateBuf offset:0 atIndex:0];
                [enc setBuffer:L->moeUpBuf offset:0 atIndex:1];
                [enc setBuffer:ctx->hBuf offset:0 atIndex:2];
                [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:3];
                [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(128, 8, count) threadsPerThreadgroup:tg];
            } else {
                [enc setComputePipelineState:ctx->gatePipe[L->moeGateKind]];
                [enc setBuffer:L->moeGateBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->hBuf offset:0 atIndex:1];
                [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:2];
                [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(128, 8, count) threadsPerThreadgroup:tg];
                [enc setComputePipelineState:ctx->upPipe[L->moeUpKind]];
                [enc setBuffer:L->moeUpBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->hBuf offset:0 atIndex:1];
                [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:2];
                [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(128, 8, count) threadsPerThreadgroup:tg];
            }
            [enc setComputePipelineState:ctx->downPipe[L->moeDownKind]];
            [enc setBuffer:L->moeDownBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->topWeightsBuf offset:0 atIndex:3];
            [enc setBuffer:ctx->moeOutBuf offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(512, 1, count) threadsPerThreadgroup:tg];

            // Shared expert
            enc_gemv(enc, ctx, L->sGate, ctx->hBuf, 0, ctx->sGateBuf, 0, count, 512, 0, 512);
            enc_gemv(enc, ctx, L->sUp, ctx->hBuf, 0, ctx->sUpBuf, 0, count, 512, 0, 512);
            uint32_t sn = count * 512;
            [enc setComputePipelineState:ctx->siluPipe];
            [enc setBuffer:ctx->sGateBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->sUpBuf offset:0 atIndex:1];
            [enc setBytes:&sn length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((sn + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_gemv(enc, ctx, L->sDown, ctx->sUpBuf, 0, ctx->sOutBuf, 0, count, 2048, 0, 2048);
            GemvParams sgp = { 1, 2048, 2048 * 4, count, 0, 1, 0, 0 };
            [enc setComputePipelineState:ctx->gemvPipe[DENSE_F32]];
            [enc setBuffer:L->sGateInp offset:0 atIndex:0];
            [enc setBuffer:ctx->hBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->sScaleBuf offset:0 atIndex:2];
            [enc setBytes:&sgp length:sizeof(sgp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            enc_elem(enc, ctx, 7, ctx->sOutBuf, ctx->sScaleBuf, ctx->moeOutBuf, count * 2048, 2048, 1, 1.0f);
            // Add FFN residual
            enc_elem(enc, ctx, 2, ctx->moeOutBuf, ctx->hcInjBuf, ctx->resBuf, count * 8192, 2048, 4, 0.25f);
        }

        // Output HC mix + LM head + argmax (only when out_tokens != NULL on final stage)
        // During prefill (count > 1 && !capture_snaps), only score the last token to avoid wasted vocab GEMVs.
        if (ctx->last == ctx->totalLayers && out_tokens) {
            if (count > 1 && !capture_snaps) {
                uint64_t lastOff = (uint64_t)(count - 1) * 8192 * 4;
                enc_hc_mix_off(enc, ctx, ctx->outHcNorm, ctx->outHcDown, ctx->outHcUp, ctx->resBuf, lastOff, ctx->hBuf, ctx->hcInjBuf, 1, NO);
                enc_gemv(enc, ctx, ctx->lmHead, ctx->hBuf, 0, ctx->logitsBuf, 0, 1, ctx->vocab, 0, ctx->vocab);
                [enc setComputePipelineState:ctx->argmaxPipe];
                [enc setBuffer:ctx->logitsBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->tokOutBuf offset:(NSUInteger)(count - 1) * 4 atIndex:1];
                [enc setBytes:&ctx->vocab length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_hc_mix(enc, ctx, ctx->outHcNorm, ctx->outHcDown, ctx->outHcUp, ctx->resBuf, ctx->hBuf, ctx->hcInjBuf, count, NO);
                enc_gemv(enc, ctx, ctx->lmHead, ctx->hBuf, 0, ctx->logitsBuf, 0, count, ctx->vocab, 0, ctx->vocab);
                [enc setComputePipelineState:ctx->argmaxPipe];
                [enc setBuffer:ctx->logitsBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->tokOutBuf offset:0 atIndex:1];
                [enc setBytes:&ctx->vocab length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;

        ctx->position += count;
        if (capture_snaps) {
            ctx->verifyStartPos = startPos;
            ctx->verifyCount = count;
        }
        if (out_tokens) memcpy(out_tokens, ctx->tokOutBuf.contents, count * sizeof(uint32_t));
        if (out_hidden) memcpy(out_hidden, ctx->resBuf.contents, (size_t)count * 8192 * sizeof(float));
        return 0;
    }
}

int qwen4_metal_stage_commit_verify(void *handle, uint32_t accepted) {
    @autoreleasepool {
        if (!handle) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        if (accepted < 1 || accepted > ctx->verifyCount) return -2;
        ctx->position = ctx->verifyStartPos + accepted;
        if (accepted < ctx->verifyCount) {
            uint32_t idx = accepted - 1;
            id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (MetalLayer *L in ctx->layers) {
                if (L->recurrent) {
                    [blit copyFromBuffer:L->convSnapBuf sourceOffset:(NSUInteger)idx * 3 * 8192 * 4 toBuffer:L->convState destinationOffset:0 size:3 * 8192 * 4];
                    [blit copyFromBuffer:L->deltaSnapBuf sourceOffset:(NSUInteger)idx * 32 * 128 * 128 * 4 toBuffer:L->deltaState destinationOffset:0 size:32 * 128 * 128 * 4];
                }
            }
            if (ctx->pleHistory) {
                [blit copyFromBuffer:ctx->pleSnaps[idx] sourceOffset:0 toBuffer:ctx->pleHistory destinationOffset:0 size:9 * 8192 * 4];
            }
            [blit endEncoding];
            [cb commit];
        }
        return 0;
    }
}

void qwen4_metal_stage_reset(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        ctx->position = 0;
        for (MetalLayer *L in ctx->layers) {
            if (L->recurrent) {
                memset(L->convState.contents, 0, L->convState.length);
                memset(L->deltaState.contents, 0, L->deltaState.length);
            }
        }
        if (ctx->pleHistory) memset(ctx->pleHistory.contents, 0, ctx->pleHistory.length);
        if (ctx->mtp) ctx->mtp->position = 0;
    }
}

int qwen4_metal_mtp_load(void *handle, const char *mtp_manifest_path) {
    @autoreleasepool {
        if (!handle || !mtp_manifest_path) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        id<MTLDevice> dev = ctx->device;
        NSError *err = nil;
        NSData *mdata = [NSData dataWithContentsOfFile:@(mtp_manifest_path)];
        NSDictionary *man = mdata ? [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err] : nil;
        if (!man) { fprintf(stderr, "[metal_mtp] invalid manifest json\n"); return -2; }
        NSString *path = man[@"path"];
        NSDictionary *tensors = man[@"tensors"];
        uint32_t layer = [man[@"config"][@"layer"] unsignedIntValue];
        int fd = open([path UTF8String], O_RDONLY);
        if (fd < 0) return -3;
        int fds[1] = { fd };
        NSString *p = [NSString stringWithFormat:@"blk.%u.", layer];

        MetalMtp *M = [MetalMtp new];
        NSDictionary *te = tensors[@"token_embd.weight"];
        M->embTable = load_raw_buf(dev, fd, [te[@"offset"] unsignedLongLongValue], [te[@"nbytes"] unsignedLongLongValue]);
        M->enorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"nextn.enorm.weight"]);
        M->hnorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"nextn.hnorm.weight"]);
        M->ehProj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"nextn.eh_proj.weight"]);
        M->hcAttnNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"hc_attn_norm.weight"]);
        M->hcAttnDownInj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_attn_down_inject.weight"]);
        M->hcAttnUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_attn_up.weight"]);
        M->hcFfnNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"hc_ffn_norm.weight"]);
        M->hcFfnDownInj = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_ffn_down_inject.weight"]);
        M->hcFfnUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"hc_ffn_up.weight"]);
        M->hcHeadNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"nextn.hc_head_norm.weight"]);
        M->hcHeadDown = load_mat(dev, fds, tensors, [p stringByAppendingString:@"nextn.hc_head_down.weight"]);
        M->hcHeadUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"nextn.hc_head_up.weight"]);
        M->attnQ = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_q.weight"]);
        M->attnK = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_k.weight"]);
        M->attnV = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_v.weight"]);
        M->attnO = load_mat(dev, fds, tensors, [p stringByAppendingString:@"attn_output.weight"]);
        M->attnQNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"attn_q_norm.weight"]);
        M->attnKNorm = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"attn_k_norm.weight"]);
        M->router = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_gate_inp.weight"]);
        M->sGate = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_gate_shexp.weight"]);
        M->sUp = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_up_shexp.weight"]);
        M->sDown = load_mat(dev, fds, tensors, [p stringByAppendingString:@"ffn_down_shexp.weight"]);
        M->sGateInp = load_f32_vec(dev, fds, tensors, [p stringByAppendingString:@"ffn_gate_inp_shexp.weight"]);
        M->lmHead = load_mat(dev, fds, tensors, @"output.weight");

        NSDictionary *mg = tensors[[p stringByAppendingString:@"ffn_gate_exps.weight"]];
        NSDictionary *mu = tensors[[p stringByAppendingString:@"ffn_up_exps.weight"]];
        NSDictionary *md = tensors[[p stringByAppendingString:@"ffn_down_exps.weight"]];
        M->moeGateKind = parse_moe_kind(mg[@"kind"]);
        M->moeUpKind = parse_moe_kind(mu[@"kind"]);
        M->moeDownKind = parse_moe_kind(md[@"kind"]);
        M->moeGateRow = [mg[@"row_bytes"] unsignedIntValue];
        M->moeGateExp = (uint32_t)([mg[@"nbytes"] unsignedLongLongValue] / 256ULL);
        M->moeUpRow = [mu[@"row_bytes"] unsignedIntValue];
        M->moeUpExp = (uint32_t)([mu[@"nbytes"] unsignedLongLongValue] / 256ULL);
        M->moeDownRow = [md[@"row_bytes"] unsignedIntValue];
        M->moeDownExp = (uint32_t)([md[@"nbytes"] unsignedLongLongValue] / 256ULL);
        M->moeGateBuf = load_raw_buf(dev, fd, [mg[@"offset"] unsignedLongLongValue], [mg[@"nbytes"] unsignedLongLongValue]);
        M->moeUpBuf = load_raw_buf(dev, fd, [mu[@"offset"] unsignedLongLongValue], [mu[@"nbytes"] unsignedLongLongValue]);
        M->moeDownBuf = load_raw_buf(dev, fd, [md[@"offset"] unsignedLongLongValue], [md[@"nbytes"] unsignedLongLongValue]);
        close(fd);

        if (!M->embTable || !M->ehProj || !M->lmHead || M->moeGateKind < 0 || !M->moeGateBuf || !M->moeUpBuf || !M->moeDownBuf) {
            fprintf(stderr, "[metal_mtp] missing required tensor\n");
            return -4;
        }
        size_t kvBytes = (size_t)ctx->context * 2 * 272;
        M->kCache = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
        M->vCache = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
        M->embBuf = [dev newBufferWithLength:2048 * 4 options:MTLResourceStorageModePrivate];
        M->eNormBuf = [dev newBufferWithLength:2048 * 4 options:MTLResourceStorageModePrivate];
        M->hNormBuf = [dev newBufferWithLength:8192 * 4 options:MTLResourceStorageModePrivate];
        M->ehBuf = [dev newBufferWithLength:16384 * 4 options:MTLResourceStorageModePrivate];
        M->resBuf = [dev newBufferWithLength:8192 * 4 options:MTLResourceStorageModePrivate];
        M->hInBuf = [dev newBufferWithLength:8192 * 4 options:MTLResourceStorageModeShared];
        M->position = 0;
        ctx->mtp = M;
        return 0;
    }
}

int qwen4_metal_mtp_step(
    void *handle,
    uint32_t token,
    const float *h_in,
    uint32_t h_slot,
    uint32_t pos,
    int select,
    uint32_t *out_token
) {
    @autoreleasepool {
        if (!handle) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        MetalMtp *M = ctx->mtp;
        if (!M || pos >= ctx->context) return -2;

        id<MTLBuffer> srcH;
        uint64_t srcHOff;
        if (h_in) {
            memcpy(M->hInBuf.contents, h_in, 8192 * sizeof(float));
            srcH = M->hInBuf;
            srcHOff = 0;
        } else if (h_slot == 0xFFFFFFFFu) {
            srcH = M->resBuf;
            srcHOff = 0;
        } else {
            srcH = ctx->resBuf;
            srcHOff = (uint64_t)h_slot * 8192 * 4;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Q4_0 embed + enorm + hnorm + concat + eh_proj
        [enc setComputePipelineState:ctx->embedQ4Pipe];
        [enc setBuffer:M->embTable offset:0 atIndex:0];
        [enc setBuffer:M->embBuf offset:0 atIndex:1];
        [enc setBytes:&token length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_norm(enc, ctx, M->embBuf, 0, M->enorm, M->eNormBuf, 0, 1, 2048, 1, 2048, 2048, 0);
        enc_norm(enc, ctx, srcH, srcHOff, M->hnorm, M->hNormBuf, 0, 1, 2048, 4, 8192, 2048, 2048);

        [enc setComputePipelineState:ctx->mtpConcatPipe];
        [enc setBuffer:M->eNormBuf offset:0 atIndex:0];
        [enc setBuffer:M->hNormBuf offset:0 atIndex:1];
        [enc setBuffer:M->ehBuf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(16384 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_gemv(enc, ctx, M->ehProj, M->ehBuf, 0, M->resBuf, 0, 4, 2048, 0, 2048);

        // 2. Full attention block (blk.40) with Q8_0 KV
        enc_hc_mix(enc, ctx, M->hcAttnNorm, M->hcAttnDownInj, M->hcAttnUp, M->resBuf, ctx->hBuf, ctx->hcInjBuf, 1, YES);
        enc_gemv(enc, ctx, M->attnQ, ctx->hBuf, 0, ctx->attnQGBuf, 0, 1, 8192, 0, 8192);
        enc_gemv(enc, ctx, M->attnK, ctx->hBuf, 0, ctx->attnKBuf, 0, 1, 512, 0, 512);
        enc_gemv(enc, ctx, M->attnV, ctx->hBuf, 0, ctx->attnVBuf, 0, 1, 512, 0, 512);
        enc_norm(enc, ctx, ctx->attnQGBuf, 0, M->attnQNorm, ctx->attnQBuf, 0, 1, 256, 16, 8192, 512, 0);
        enc_norm(enc, ctx, ctx->attnKBuf, 0, M->attnKNorm, ctx->attnKNBuf, 0, 1, 256, 2, 512, 256, 0);

        RopeParams rq = { 1, 16, 4096, 256, pos };
        [enc setComputePipelineState:ctx->ropePipe];
        [enc setBuffer:ctx->attnQBuf offset:0 atIndex:0];
        [enc setBuffer:ctx->invFreq offset:0 atIndex:1];
        [enc setBytes:&rq length:sizeof(rq) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        RopeParams rk = { 1, 2, 512, 256, pos };
        [enc setBuffer:ctx->attnKNBuf offset:0 atIndex:0];
        [enc setBytes:&rk length:sizeof(rk) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        KvParams kvp = { 1, pos, ctx->context, 2 };
        [enc setComputePipelineState:ctx->kvStorePipe];
        [enc setBuffer:ctx->attnKNBuf offset:0 atIndex:0];
        [enc setBuffer:M->kCache offset:0 atIndex:1];
        [enc setBytes:&kvp length:sizeof(kvp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setBuffer:ctx->attnVBuf offset:0 atIndex:0];
        [enc setBuffer:M->vCache offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->denseAttnPipe];
        [enc setBuffer:ctx->attnQBuf offset:0 atIndex:0];
        [enc setBuffer:M->kCache offset:0 atIndex:1];
        [enc setBuffer:M->vCache offset:0 atIndex:2];
        [enc setBuffer:ctx->attnQGBuf offset:0 atIndex:3];
        [enc setBuffer:ctx->attnOutBuf offset:0 atIndex:4];
        [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_gemv(enc, ctx, M->attnO, ctx->attnOutBuf, 0, ctx->blkOutBuf, 0, 1, 2048, 0, 2048);
        enc_elem(enc, ctx, 2, ctx->blkOutBuf, ctx->hcInjBuf, M->resBuf, 8192, 2048, 4, 0.25f);

        // 3. MoE + Shared expert (blk.40)
        enc_hc_mix(enc, ctx, M->hcFfnNorm, M->hcFfnDownInj, M->hcFfnUp, M->resBuf, ctx->hBuf, ctx->hcInjBuf, 1, YES);
        enc_gemv(enc, ctx, M->router, ctx->hBuf, 0, ctx->routerScoresBuf, 0, 1, 256, 0, 256);
        [enc setComputePipelineState:ctx->topkPipe];
        [enc setBuffer:ctx->routerScoresBuf offset:0 atIndex:0];
        [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:1];
        [enc setBuffer:ctx->topWeightsBuf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MoeParams mp = { M->moeGateRow, M->moeGateExp, M->moeUpRow, M->moeUpExp, M->moeDownRow, M->moeDownExp, 1, 0 };
        if (M->moeGateKind == M->moeUpKind) {
            [enc setComputePipelineState:ctx->fguPipe[M->moeGateKind]];
            [enc setBuffer:M->moeGateBuf offset:0 atIndex:0];
            [enc setBuffer:M->moeUpBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->hBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:3];
            [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(512 / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setComputePipelineState:ctx->gatePipe[M->moeGateKind]];
            [enc setBuffer:M->moeGateBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->hBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(512 / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc setComputePipelineState:ctx->upPipe[M->moeUpKind]];
            [enc setBuffer:M->moeUpBuf offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(512 / 4, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        [enc setComputePipelineState:ctx->downPipe[M->moeDownKind]];
        [enc setBuffer:M->moeDownBuf offset:0 atIndex:0];
        [enc setBuffer:ctx->moeMidBuf offset:0 atIndex:1];
        [enc setBuffer:ctx->topIdsBuf offset:0 atIndex:2];
        [enc setBuffer:ctx->topWeightsBuf offset:0 atIndex:3];
        [enc setBuffer:ctx->moeOutBuf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2048 / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        enc_gemv(enc, ctx, M->sGate, ctx->hBuf, 0, ctx->sGateBuf, 0, 1, 512, 0, 512);
        enc_gemv(enc, ctx, M->sUp, ctx->hBuf, 0, ctx->sUpBuf, 0, 1, 512, 0, 512);
        uint32_t sCount = 512;
        [enc setComputePipelineState:ctx->siluPipe];
        [enc setBuffer:ctx->sGateBuf offset:0 atIndex:0];
        [enc setBuffer:ctx->sUpBuf offset:0 atIndex:1];
        [enc setBytes:&sCount length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_gemv(enc, ctx, M->sDown, ctx->sUpBuf, 0, ctx->sOutBuf, 0, 1, 2048, 0, 2048);
        GemvParams sgp = { 1, 2048, 2048 * 4, 1, 0, 1, 0, 0 };
        [enc setComputePipelineState:ctx->gemvPipe[DENSE_F32]];
        [enc setBuffer:M->sGateInp offset:0 atIndex:0];
        [enc setBuffer:ctx->hBuf offset:0 atIndex:1];
        [enc setBuffer:ctx->sScaleBuf offset:0 atIndex:2];
        [enc setBytes:&sgp length:sizeof(sgp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        enc_elem(enc, ctx, 7, ctx->sOutBuf, ctx->sScaleBuf, ctx->moeOutBuf, 2048, 2048, 1, 1.0f);
        enc_elem(enc, ctx, 2, ctx->moeOutBuf, ctx->hcInjBuf, M->resBuf, 8192, 2048, 4, 0.25f);

        // 4. Optional head mix + Q4_0 output projection + argmax
        if (select && out_token) {
            enc_hc_mix(enc, ctx, M->hcHeadNorm, M->hcHeadDown, M->hcHeadUp, M->resBuf, ctx->hBuf, ctx->hcInjBuf, 1, NO);
            enc_gemv(enc, ctx, M->lmHead, ctx->hBuf, 0, ctx->logitsBuf, 0, 1, ctx->vocab, 0, ctx->vocab);
            [enc setComputePipelineState:ctx->argmaxPipe];
            [enc setBuffer:ctx->logitsBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->tokOutBuf offset:0 atIndex:1];
            [enc setBytes:&ctx->vocab length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;
        M->position = pos + 1;
        if (select && out_token) *out_token = ((const uint32_t *)ctx->tokOutBuf.contents)[0];
        return 0;
    }
}

void qwen4_metal_mtp_reset(void *handle) {
    if (!handle) return;
    MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
    if (ctx->mtp) ctx->mtp->position = 0;
}

void qwen4_metal_stage_destroy(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        MetalStageCtx *ctx = (__bridge_transfer MetalStageCtx *)handle;
        (void)ctx;
    }
}
