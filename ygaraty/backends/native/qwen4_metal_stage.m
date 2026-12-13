// Unified Native Apple Silicon Metal Stage for Qwen4-35B-A3B.
// Runs all 40 layers (dense IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0/BF16, 4-stream HC,
// Layer-2 PLE, 30L Gated DeltaNet, 10L QSA Q8_0 KV, 40L routed MoE, lm_head,
// argmax) inside ONE SINGLE MTLCommandBuffer with zero wgpu-native overhead.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_sampler.h"
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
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
typedef struct { uint32_t count, D, nt, tapIdx; } DfTapParams;
typedef struct { uint32_t rows, D, gs, kpOff, baseOff, G, pad0, pad1; } DfConvParams;
typedef struct { uint32_t rows, heads, hd, pos0; float theta; uint32_t p0, p1, p2; } DfRopeParams;
typedef struct { uint32_t rows, kvHeads, hd, cap, pos0, p0, p1, p2; } DfKvParams;
typedef struct { uint32_t rows, heads, kvHeads, hd, cap, pos0, causal; float scale; } DfAttnParams;
typedef struct { uint32_t V, K, splits, pad; } DfTopkParams;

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

@interface MetalDFlashLayer : NSObject {
@public
    id<MTLBuffer> ln1, ln2, qNorm, kNorm, attnConvBase, mlpConvBase;
    MetalMat *attnConvProj, *mlpConvProj, *q, *k, *v, *o, *gate, *up, *down;
    id<MTLBuffer> kCache, vCache;
}
@end
@implementation MetalDFlashLayer @end

@interface MetalDFlash : NSObject {
@public
    uint32_t hidden, vocab, numLayers, inter, heads, kvHeads, headDim;
    uint32_t slidingWindow, blockSize, numTargets, maskTokenId;
    uint32_t convGroupSize, convGroups, selectorRank, selectorTopK, causal;
    float eps, ropeTheta;
    int tapIndexForLayer[64];
    uint32_t tappedCount, ctxLen;

    MetalMat *fc, *hiddenProj;
    id<MTLBuffer> hiddenNorm, norm;
    NSMutableArray<MetalDFlashLayer *> *layers;

    // mmap'd safetensors for zero-copy codebook access
    void *stMap;
    size_t stMapSize;
    const uint16_t *predCodebook;
    const uint16_t *succCodebook;

    // Token embedding fd (when first > 0 and ctx->embTable == nil)
    int embFd;
    uint64_t embOffset, embRowBytes;
    float maskEmb[2048];

    // Scratch buffers
    id<MTLBuffer> featBuf, cxBuf, cnBuf, ckBuf, ckNormBuf, cvBuf;
    id<MTLBuffer> hBuf, nBuf, aBuf, tBuf, kpBuf;
    id<MTLBuffer> qbBuf, qbNormBuf, kbBuf, kbNormBuf, vbBuf, attBuf, gBuf, uBuf;
    id<MTLBuffer> finBuf, logitsBuf, topScBuf, topOutBuf, hgOutBuf;
}
@end
@implementation MetalDFlash
- (void)dealloc {
    if (stMap && stMap != MAP_FAILED) munmap(stMap, stMapSize);
    if (embFd >= 0) close(embFd);
}
@end

@interface MetalStageCtx : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> gemvPipe[DENSE_KIND_COUNT];
    id<MTLComputePipelineState> gemvIq4xs2Pipe, gemvQ5k2Pipe, gemvQ802Pipe;
    id<MTLComputePipelineState> gemvIq4xs4Pipe, gemvQ5k4Pipe, gemvQ804Pipe;
    id<MTLComputePipelineState> fguPipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> gatePipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> upPipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> downPipe[MOE_KIND_COUNT];
    id<MTLComputePipelineState> normPipe, siluPipe, elemPipe, topkPipe, argmaxPipe, embedPipe;
    id<MTLComputePipelineState> embedQ4Pipe, mtpConcatPipe;
    id<MTLComputePipelineState> pleGatePipe, pleConvPipe, deltaConvPipe, deltaRecPipe;
    id<MTLComputePipelineState> ropePipe, kvStorePipe, denseAttnPipe;
    id<MTLComputePipelineState> qsaPoolPipe, qsaScorePipe, qsaTopkPipe, qsaSparsePipe;
    id<MTLComputePipelineState> dfTapPipe, dfConvPipe, dfRopePipe, dfKvPipe, dfAttnPipe, dfAddPipe, dfTopk1Pipe, dfTopk2Pipe;

    uint32_t first, last, totalLayers, context, vocab, maxTokens;
    uint32_t position, verifyStartPos, verifyCount;
    float eps;
    NSString *embShardPath;
    uint64_t embOffset, embRowBytes;
    id<MTLBuffer> invFreq;
    id<MTLBuffer> embTable; // BF16 [vocab, 2048]
    id<MTLBuffer> outHcNorm;
    MetalMat *outHcDown, *outHcUp, *lmHead;
    NSMutableArray<MetalLayer *> *layers;
    MetalMtp *mtp;
    MetalDFlash *dflash;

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
    Qwen4Sampler sampler;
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
    if (tokens >= 3 && (m->kind == DENSE_IQ4_XS || m->kind == DENSE_Q5_K || m->kind == DENSE_Q8_0)) {
        id<MTLComputePipelineState> p4 = (m->kind == DENSE_IQ4_XS) ? ctx->gemvIq4xs4Pipe
            : (m->kind == DENSE_Q5_K ? ctx->gemvQ5k4Pipe : ctx->gemvQ804Pipe);
        [enc setComputePipelineState:p4];
        [enc setBuffer:m->buf offset:0 atIndex:0];
        [enc setBuffer:x offset:(NSUInteger)xOff atIndex:1];
        [enc setBuffer:y offset:(NSUInteger)yOff atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((gp.rows + 3u) / 4u, (tokens + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (tokens == 2 && (m->kind == DENSE_IQ4_XS || m->kind == DENSE_Q5_K || m->kind == DENSE_Q8_0)) {
        id<MTLComputePipelineState> p2 = (m->kind == DENSE_IQ4_XS) ? ctx->gemvIq4xs2Pipe
            : (m->kind == DENSE_Q5_K ? ctx->gemvQ5k2Pipe : ctx->gemvQ802Pipe);
        [enc setComputePipelineState:p2];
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
        MK_PIPE(gemvQ802Pipe, "gemv_Q8_0_2");
        MK_PIPE(gemvIq4xs4Pipe, "gemv_IQ4_XS_4");
        MK_PIPE(gemvQ5k4Pipe, "gemv_Q5_K_4");
        MK_PIPE(gemvQ804Pipe, "gemv_Q8_0_4");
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
        MK_PIPE(dfTapPipe, "df_tap_copy");
        MK_PIPE(dfConvPipe, "df_conv");
        MK_PIPE(dfRopePipe, "df_rope");
        MK_PIPE(dfKvPipe, "df_kv_store");
        MK_PIPE(dfAttnPipe, "df_causal_attn");
        MK_PIPE(dfAddPipe, "df_add");
        MK_PIPE(dfTopk1Pipe, "df_topk_pass1");
        MK_PIPE(dfTopk2Pipe, "df_topk_pass2");
        #undef MK_PIPE

        // RoPE inv_freq
        ctx->invFreq = [dev newBufferWithLength:32 * sizeof(float) options:MTLResourceStorageModeShared];
        float *invP = (float *)ctx->invFreq.contents;
        double theta = [cfg[@"rope_theta"] doubleValue];
        for (int j = 0; j < 32; j++) invP[j] = (float)pow(theta, -2.0 * j / 64.0);

        {
            NSDictionary *teInfo = tensors[@"token_embd.weight"];
            if (teInfo) {
                ctx->embShardPath = paths[[teInfo[@"shard"] intValue]];
                ctx->embOffset = [teInfo[@"offset"] unsignedLongLongValue];
                ctx->embRowBytes = [teInfo[@"row_bytes"] unsignedLongLongValue];
            }
            if (first == 0) {
                ctx->embTable = load_raw_buf(dev, fds[[teInfo[@"shard"] intValue]], ctx->embOffset, [teInfo[@"nbytes"] unsignedLongLongValue]);
                if (!ctx->embTable) goto fail;
            }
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
        ctx->logitsBuf = [dev newBufferWithLength:T * ctx->vocab * 4 options:sh];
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
            if (ctx->dflash && L->index < 64 && ctx->dflash->tapIndexForLayer[L->index] >= 0) {
                DfTapParams tp = { count, 2048, ctx->dflash->numTargets, (uint32_t)ctx->dflash->tapIndexForLayer[L->index] };
                [enc setComputePipelineState:ctx->dfTapPipe];
                [enc setBuffer:ctx->hBuf offset:0 atIndex:0];
                [enc setBuffer:ctx->dflash->featBuf offset:0 atIndex:1];
                [enc setBytes:&tp length:sizeof(tp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((count * 2048u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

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
        if (ctx->dflash) ctx->dflash->tappedCount = count;
        if (capture_snaps) {
            ctx->verifyStartPos = startPos;
            ctx->verifyCount = count;
        }
        if (out_tokens) {
            if (ctx->last == ctx->totalLayers && ctx->sampler.temperature > 0.0f) {
                const float *lp = (const float *)ctx->logitsBuf.contents;
                if (count > 1 && !capture_snaps) {
                    out_tokens[count - 1] = qwen4_sample_logits(lp, ctx->vocab, &ctx->sampler);
                } else {
                    for (uint32_t j = 0; j < count; j++) {
                        out_tokens[j] = qwen4_sample_logits(lp + (size_t)j * ctx->vocab, ctx->vocab, &ctx->sampler);
                    }
                }
            } else {
                memcpy(out_tokens, ctx->tokOutBuf.contents, count * sizeof(uint32_t));
            }
        }
        if (out_hidden) memcpy(out_hidden, ctx->resBuf.contents, (size_t)count * 8192 * sizeof(float));
        return 0;
    }
}

void qwen4_metal_stage_set_sampling(void *handle, float temperature, float top_p, uint32_t top_k, uint64_t seed) {
    if (!handle) return;
    MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
    qwen4_sampler_configure(&ctx->sampler, temperature, top_p, top_k, seed);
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

// Sample the worker's Metal allocations between tasks, including shared buffers.
uint64_t qwen4_metal_stage_allocated_bytes(void *handle) {
    if (!handle) return 0;
    MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
    return ctx->device.currentAllocatedSize;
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
        if (ctx->dflash) { ctx->dflash->tappedCount = 0; ctx->dflash->ctxLen = 0; }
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

// ---- Native Metal DFlash2 Drafter ----

static const uint16_t *df_st_ptr(const uint8_t *base, uint64_t dataStart, NSDictionary *hdr, NSString *name, uint64_t *outBytes) {
    NSDictionary *e = hdr[name];
    if (!e) { fprintf(stderr, "[metal_dflash] missing tensor %s\n", name.UTF8String); return NULL; }
    NSArray *offs = e[@"data_offsets"];
    uint64_t o0 = [offs[0] unsignedLongLongValue];
    uint64_t o1 = [offs[1] unsignedLongLongValue];
    if (outBytes) *outBytes = o1 - o0;
    return (const uint16_t *)(base + dataStart + o0);
}

static id<MTLBuffer> df_load_f32(id<MTLDevice> dev, const uint8_t *base, uint64_t dataStart, NSDictionary *hdr, NSString *name) {
    uint64_t nbytes = 0;
    const uint16_t *src = df_st_ptr(base, dataStart, hdr, name, &nbytes);
    if (!src) return nil;
    uint64_t n = nbytes / 2;
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)(n * 4) options:MTLResourceStorageModeShared];
    float *dst = (float *)b.contents;
    for (uint64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(src[i]);
    return b;
}

static MetalMat *df_load_q8(id<MTLDevice> dev, const uint8_t *base, uint64_t dataStart, NSDictionary *hdr, NSString *name, uint32_t rows, uint32_t cols) {
    uint64_t nbytes = 0;
    const uint16_t *src = df_st_ptr(base, dataStart, hdr, name, &nbytes);
    if (!src || nbytes != (uint64_t)rows * cols * 2ULL) {
        fprintf(stderr, "[metal_dflash] shape mismatch for %s\n", name.UTF8String);
        return nil;
    }
    uint32_t blocksPerRow = cols / 32u;
    uint32_t rowBytes = blocksPerRow * 34u;
    uint64_t total = ((uint64_t)rows * rowBytes + 15ULL) & ~15ULL;
    id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)total options:MTLResourceStorageModeShared];
    uint8_t *out = (uint8_t *)buf.contents;
    float tmp[32];
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t *sRow = src + (uint64_t)r * cols;
        uint8_t *dRow = out + (uint64_t)r * rowBytes;
        for (uint32_t b = 0; b < blocksPerRow; b++) {
            float amax = 0.0f;
            const uint16_t *sb = sRow + b * 32u;
            for (int i = 0; i < 32; i++) {
                float v = bf16_to_f32(sb[i]);
                tmp[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            __fp16 d16 = (__fp16)(amax / 127.0f);
            float d32 = (float)d16;
            float inv = d32 > 0.0f ? (1.0f / d32) : 0.0f;
            uint8_t *db = dRow + b * 34u;
            memcpy(db, &d16, 2);
            int8_t *qs = (int8_t *)(db + 2);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(tmp[i] * inv);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qs[i] = (int8_t)q;
            }
        }
    }
    MetalMat *m = [MetalMat new];
    m->kind = DENSE_Q8_0;
    m->rows = rows;
    m->cols = cols;
    m->rowBytes = rowBytes;
    m->buf = buf;
    return m;
}

static void df_read_emb_row(MetalStageCtx *ctx, MetalDFlash *D, uint32_t token, float *dst) {
    if (ctx->embTable) {
        const uint16_t *src = (const uint16_t *)ctx->embTable.contents + (uint64_t)token * 2048ULL;
        for (int i = 0; i < 2048; i++) dst[i] = bf16_to_f32(src[i]);
        return;
    }
    uint16_t raw[2048];
    off_t off = (off_t)(D->embOffset + (uint64_t)token * D->embRowBytes);
    ssize_t n = pread(D->embFd, raw, 2048 * sizeof(uint16_t), off);
    if (n == (ssize_t)(2048 * sizeof(uint16_t))) {
        for (int i = 0; i < 2048; i++) dst[i] = bf16_to_f32(raw[i]);
    } else {
        memset(dst, 0, 2048 * sizeof(float));
    }
}

int qwen4_metal_dflash_load(void *handle, const char *dflash_dir) {
    @autoreleasepool {
        if (!handle || !dflash_dir) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        id<MTLDevice> dev = ctx->device;
        NSString *dir = @(dflash_dir);
        NSError *err = nil;
        NSData *cfgData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"config.json"]];
        NSDictionary *rawCfg = cfgData ? [NSJSONSerialization JSONObjectWithData:cfgData options:0 error:&err] : nil;
        if (!rawCfg) { fprintf(stderr, "[metal_dflash] invalid config.json\n"); return -2; }
        NSDictionary *dc = rawCfg[@"dflash_config"];
        NSArray *tids = dc[@"target_layer_ids"];
        if (!tids || tids.count == 0) return -3;

        MetalDFlash *D = [MetalDFlash new];
        D->stMap = NULL; D->stMapSize = 0; D->embFd = -1;
        D->hidden = [rawCfg[@"hidden_size"] unsignedIntValue];
        D->vocab = [rawCfg[@"vocab_size"] unsignedIntValue];
        D->numLayers = [rawCfg[@"num_hidden_layers"] unsignedIntValue];
        D->inter = [rawCfg[@"intermediate_size"] unsignedIntValue];
        D->heads = [rawCfg[@"num_attention_heads"] unsignedIntValue];
        D->kvHeads = [rawCfg[@"num_key_value_heads"] unsignedIntValue];
        D->headDim = rawCfg[@"head_dim"] ? [rawCfg[@"head_dim"] unsignedIntValue] : (D->hidden / D->heads);
        D->eps = rawCfg[@"rms_norm_eps"] ? [rawCfg[@"rms_norm_eps"] floatValue] : 1e-6f;
        D->ropeTheta = rawCfg[@"rope_theta"] ? [rawCfg[@"rope_theta"] floatValue] : 10000000.0f;
        D->causal = rawCfg[@"is_causal"] ? ([rawCfg[@"is_causal"] boolValue] ? 1u : 0u) : 1u;
        D->slidingWindow = (rawCfg[@"sliding_window"] && rawCfg[@"sliding_window"] != [NSNull null]) ? [rawCfg[@"sliding_window"] unsignedIntValue] : 2048u;
        D->blockSize = dc[@"block_size"] ? [dc[@"block_size"] unsignedIntValue] : 8u;
        D->maskTokenId = [dc[@"mask_token_id"] unsignedIntValue];
        D->convGroupSize = dc[@"conv_group_size"] ? [dc[@"conv_group_size"] unsignedIntValue] : 16u;
        D->convGroups = D->hidden / D->convGroupSize;
        D->selectorRank = dc[@"selector_rank"] ? [dc[@"selector_rank"] unsignedIntValue] : 256u;
        D->selectorTopK = dc[@"selector_top_k"] ? [dc[@"selector_top_k"] unsignedIntValue] : 16u;
        D->numTargets = (uint32_t)tids.count;
        for (int i = 0; i < 64; i++) D->tapIndexForLayer[i] = -1;
        for (uint32_t i = 0; i < D->numTargets; i++) {
            int tapLayer = [tids[i] intValue] + 1;
            if (tapLayer < (int)ctx->first || tapLayer >= (int)ctx->last || tapLayer >= 64) {
                fprintf(stderr, "[metal_dflash] tap layer %d outside stage [%u, %u)\n", tapLayer, ctx->first, ctx->last);
                return -4;
            }
            D->tapIndexForLayer[tapLayer] = (int)i;
        }

        // mmap model.safetensors
        NSString *stPath = [dir stringByAppendingPathComponent:@"model.safetensors"];
        int stFd = open(stPath.UTF8String, O_RDONLY);
        if (stFd < 0) return -5;
        struct stat stStat;
        if (fstat(stFd, &stStat) != 0 || stStat.st_size < 16) { close(stFd); return -5; }
        void *map = mmap(NULL, (size_t)stStat.st_size, PROT_READ, MAP_PRIVATE, stFd, 0);
        close(stFd);
        if (map == MAP_FAILED) return -6;
        D->stMap = map;
        D->stMapSize = (size_t)stStat.st_size;

        uint64_t hLen = 0;
        memcpy(&hLen, map, 8);
        if (hLen == 0 || 8ULL + hLen > (uint64_t)stStat.st_size) return -7;
        NSData *hData = [NSData dataWithBytesNoCopy:(uint8_t *)map + 8 length:(NSUInteger)hLen freeWhenDone:NO];
        NSDictionary *hdr = [NSJSONSerialization JSONObjectWithData:hData options:0 error:&err];
        if (!hdr) return -8;
        uint64_t dataStart = 8ULL + hLen;
        const uint8_t *base = (const uint8_t *)map;

        D->fc = df_load_q8(dev, base, dataStart, hdr, @"fc.weight", D->hidden, D->numTargets * D->hidden);
        D->hiddenNorm = df_load_f32(dev, base, dataStart, hdr, @"hidden_norm.weight");
        D->norm = df_load_f32(dev, base, dataStart, hdr, @"norm.weight");
        D->hiddenProj = df_load_q8(dev, base, dataStart, hdr, @"candidate_selector.hidden_projection.weight", D->selectorRank, D->hidden);
        D->predCodebook = df_st_ptr(base, dataStart, hdr, @"candidate_selector.predecessor_codebook", NULL);
        D->succCodebook = df_st_ptr(base, dataStart, hdr, @"candidate_selector.successor_codebook", NULL);
        if (!D->fc || !D->hiddenNorm || !D->norm || !D->hiddenProj || !D->predCodebook || !D->succCodebook) return -9;

        size_t kvBytes = (size_t)D->kvHeads * D->slidingWindow * D->headDim * 4;
        D->layers = [NSMutableArray arrayWithCapacity:D->numLayers];
        for (uint32_t l = 0; l < D->numLayers; l++) {
            NSString *p = [NSString stringWithFormat:@"layers.%u.", l];
            MetalDFlashLayer *L = [MetalDFlashLayer new];
            L->ln1 = df_load_f32(dev, base, dataStart, hdr, [p stringByAppendingString:@"input_layernorm.weight"]);
            L->ln2 = df_load_f32(dev, base, dataStart, hdr, [p stringByAppendingString:@"post_attention_layernorm.weight"]);
            L->qNorm = df_load_f32(dev, base, dataStart, hdr, [p stringByAppendingString:@"self_attn.q_norm.weight"]);
            L->kNorm = df_load_f32(dev, base, dataStart, hdr, [p stringByAppendingString:@"self_attn.k_norm.weight"]);
            L->attnConvBase = df_load_f32(dev, base, dataStart, hdr, [p stringByAppendingString:@"attention_conv.base_kernel"]);
            L->mlpConvBase = df_load_f32(dev, base, dataStart, hdr, [p stringByAppendingString:@"mlp_conv.base_kernel"]);
            L->attnConvProj = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"attention_conv.kernel_projection.weight"], 4 * D->convGroups, D->hidden);
            L->mlpConvProj = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"mlp_conv.kernel_projection.weight"], 4 * D->convGroups, D->hidden);
            L->q = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"self_attn.q_proj.weight"], D->heads * D->headDim, D->hidden);
            L->k = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"self_attn.k_proj.weight"], D->kvHeads * D->headDim, D->hidden);
            L->v = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"self_attn.v_proj.weight"], D->kvHeads * D->headDim, D->hidden);
            L->o = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"self_attn.o_proj.weight"], D->hidden, D->heads * D->headDim);
            L->gate = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"mlp.gate_proj.weight"], D->inter, D->hidden);
            L->up = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"mlp.up_proj.weight"], D->inter, D->hidden);
            L->down = df_load_q8(dev, base, dataStart, hdr, [p stringByAppendingString:@"mlp.down_proj.weight"], D->hidden, D->inter);
            L->kCache = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
            L->vCache = [dev newBufferWithLength:kvBytes options:MTLResourceStorageModePrivate];
            if (!L->ln1 || !L->q || !L->down) return -10;
            [D->layers addObject:L];
        }

        // Open embFd for on-demand 4 KiB row reads if first > 0
        if (!ctx->embTable && ctx->embShardPath) {
            D->embFd = open(ctx->embShardPath.UTF8String, O_RDONLY);
            D->embOffset = ctx->embOffset;
            D->embRowBytes = ctx->embRowBytes;
            if (D->embFd < 0) return -11;
        }
        df_read_emb_row(ctx, D, D->maskTokenId, D->maskEmb);

        // Scratch buffers
        MTLResourceOptions sh = MTLResourceStorageModeShared;
        MTLResourceOptions pr = MTLResourceStorageModePrivate;
        uint32_t B = D->blockSize, R = B - 1;
        uint32_t qo = D->heads * D->headDim, kvo = D->kvHeads * D->headDim;
        uint32_t maxTap = ctx->maxTokens > 8 ? ctx->maxTokens : 8;
        D->featBuf = [dev newBufferWithLength:(size_t)maxTap * D->numTargets * D->hidden * 4 options:pr];
        D->cxBuf = [dev newBufferWithLength:(size_t)maxTap * D->hidden * 4 options:pr];
        D->cnBuf = [dev newBufferWithLength:(size_t)maxTap * D->hidden * 4 options:pr];
        D->ckBuf = [dev newBufferWithLength:(size_t)maxTap * kvo * 4 options:pr];
        D->ckNormBuf = [dev newBufferWithLength:(size_t)maxTap * kvo * 4 options:pr];
        D->cvBuf = [dev newBufferWithLength:(size_t)maxTap * kvo * 4 options:pr];
        D->hBuf = [dev newBufferWithLength:(size_t)B * D->hidden * 4 options:sh];
        D->nBuf = [dev newBufferWithLength:(size_t)B * D->hidden * 4 options:pr];
        D->aBuf = [dev newBufferWithLength:(size_t)B * D->hidden * 4 options:pr];
        D->tBuf = [dev newBufferWithLength:(size_t)B * D->hidden * 4 options:pr];
        D->kpBuf = [dev newBufferWithLength:(size_t)B * 4 * D->convGroups * 4 options:pr];
        D->qbBuf = [dev newBufferWithLength:(size_t)B * qo * 4 options:pr];
        D->qbNormBuf = [dev newBufferWithLength:(size_t)B * qo * 4 options:pr];
        D->kbBuf = [dev newBufferWithLength:(size_t)B * kvo * 4 options:pr];
        D->kbNormBuf = [dev newBufferWithLength:(size_t)B * kvo * 4 options:pr];
        D->vbBuf = [dev newBufferWithLength:(size_t)B * kvo * 4 options:pr];
        D->attBuf = [dev newBufferWithLength:(size_t)B * qo * 4 options:pr];
        D->gBuf = [dev newBufferWithLength:(size_t)B * D->inter * 4 options:pr];
        D->uBuf = [dev newBufferWithLength:(size_t)B * D->inter * 4 options:pr];
        D->finBuf = [dev newBufferWithLength:(size_t)R * D->hidden * 4 options:pr];
        D->logitsBuf = [dev newBufferWithLength:(size_t)R * D->vocab * 4 options:pr];
        D->topScBuf = [dev newBufferWithLength:(size_t)R * 64 * 2 * D->selectorTopK * 4 options:pr];
        D->topOutBuf = [dev newBufferWithLength:(size_t)R * 2 * D->selectorTopK * 4 options:sh];
        D->hgOutBuf = [dev newBufferWithLength:(size_t)R * D->selectorRank * 4 options:sh];
        D->tappedCount = 0;
        D->ctxLen = 0;
        ctx->dflash = D;
        return 0;
    }
}

int qwen4_metal_dflash_commit_context(void *handle, uint32_t count, uint32_t pos0) {
    @autoreleasepool {
        if (!handle) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        MetalDFlash *D = ctx->dflash;
        if (!D || count < 1 || count > D->tappedCount) return 0;

        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        enc_gemv(enc, ctx, D->fc, D->featBuf, 0, D->cxBuf, 0, count, D->hidden, 0, D->hidden);
        enc_norm(enc, ctx, D->cxBuf, 0, D->hiddenNorm, D->cnBuf, 0, count, D->hidden, 1, D->hidden, D->hidden, 0);

        uint32_t kvo = D->kvHeads * D->headDim;
        DfRopeParams rp = { count, D->kvHeads, D->headDim, pos0, D->ropeTheta, 0, 0, 0 };
        DfKvParams kp = { count, D->kvHeads, D->headDim, D->slidingWindow, pos0, 0, 0, 0 };
        for (MetalDFlashLayer *L in D->layers) {
            enc_gemv(enc, ctx, L->k, D->cnBuf, 0, D->ckBuf, 0, count, kvo, 0, kvo);
            enc_gemv(enc, ctx, L->v, D->cnBuf, 0, D->cvBuf, 0, count, kvo, 0, kvo);
            enc_norm(enc, ctx, D->ckBuf, 0, L->kNorm, D->ckNormBuf, 0, count, D->headDim, D->kvHeads, kvo, D->headDim, 0);
            [enc setComputePipelineState:ctx->dfRopePipe];
            [enc setBuffer:D->ckNormBuf offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((count * D->kvHeads * (D->headDim / 2) + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:ctx->dfKvPipe];
            [enc setBuffer:D->ckNormBuf offset:0 atIndex:0];
            [enc setBuffer:D->cvBuf offset:0 atIndex:1];
            [enc setBuffer:L->kCache offset:0 atIndex:2];
            [enc setBuffer:L->vCache offset:0 atIndex:3];
            [enc setBytes:&kp length:sizeof(kp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((count * kvo + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        // Async on FIFO command queue: next draft or forward waits automatically!
        D->ctxLen = pos0 + count;
        D->tappedCount = 0;
        return 0;
    }
}

int qwen4_metal_dflash_draft(void *handle, uint32_t verified_token, uint32_t pos, uint32_t K, uint32_t *out_drafts) {
    @autoreleasepool {
        if (!handle || !out_drafts) return -1;
        MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
        MetalDFlash *D = ctx->dflash;
        if (!D || !ctx->lmHead) return -2;

        uint32_t R = K < 1 ? 1 : (K >= D->blockSize ? D->blockSize - 1 : K);
        uint32_t Bf = D->causal ? (R + 1) : D->blockSize;

        // Row 0 = verifiedToken embedding, Rows 1..Bf-1 = maskToken embedding
        float *hPtr = (float *)D->hBuf.contents;
        df_read_emb_row(ctx, D, verified_token, hPtr);
        for (uint32_t r = 1; r < Bf; r++) {
            memcpy(hPtr + (size_t)r * D->hidden, D->maskEmb, D->hidden * sizeof(float));
        }

        uint32_t qo = D->heads * D->headDim;
        uint32_t kvo = D->kvHeads * D->headDim;
        uint32_t convN = Bf * D->hidden;
        uint32_t convWg = (convN + 255u) / 256u;

        DfConvParams preConv = { Bf, D->hidden, D->convGroupSize, 0, 0, D->convGroups, 0, 0 };
        DfConvParams postConv = { Bf, D->hidden, D->convGroupSize, 2 * D->convGroups, 2 * D->hidden, D->convGroups, 0, 0 };
        DfRopeParams ropeQ = { Bf, D->heads, D->headDim, pos, D->ropeTheta, 0, 0, 0 };
        DfRopeParams ropeK = { Bf, D->kvHeads, D->headDim, pos, D->ropeTheta, 0, 0, 0 };
        DfKvParams storeP = { Bf, D->kvHeads, D->headDim, D->slidingWindow, pos, 0, 0, 0 };
        DfAttnParams attnP = { Bf, D->heads, D->kvHeads, D->headDim, D->slidingWindow, pos, D->causal, 1.0f / sqrtf((float)D->headDim) };

        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (MetalDFlashLayer *L in D->layers) {
            // Attention sublayer
            enc_norm(enc, ctx, D->hBuf, 0, L->ln1, D->nBuf, 0, Bf, D->hidden, 1, D->hidden, D->hidden, 0);
            enc_gemv(enc, ctx, L->attnConvProj, D->nBuf, 0, D->kpBuf, 0, Bf, 4 * D->convGroups, 0, 4 * D->convGroups);
            [enc setComputePipelineState:ctx->dfConvPipe];
            [enc setBuffer:D->nBuf offset:0 atIndex:0];
            [enc setBuffer:D->kpBuf offset:0 atIndex:1];
            [enc setBuffer:L->attnConvBase offset:0 atIndex:2];
            [enc setBuffer:D->aBuf offset:0 atIndex:3];
            [enc setBytes:&preConv length:sizeof(preConv) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(convWg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_gemv(enc, ctx, L->q, D->aBuf, 0, D->qbBuf, 0, Bf, qo, 0, qo);
            enc_gemv(enc, ctx, L->k, D->aBuf, 0, D->kbBuf, 0, Bf, kvo, 0, kvo);
            enc_gemv(enc, ctx, L->v, D->aBuf, 0, D->vbBuf, 0, Bf, kvo, 0, kvo);
            enc_norm(enc, ctx, D->qbBuf, 0, L->qNorm, D->qbNormBuf, 0, Bf, D->headDim, D->heads, qo, D->headDim, 0);
            enc_norm(enc, ctx, D->kbBuf, 0, L->kNorm, D->kbNormBuf, 0, Bf, D->headDim, D->kvHeads, kvo, D->headDim, 0);

            [enc setComputePipelineState:ctx->dfRopePipe];
            [enc setBuffer:D->qbNormBuf offset:0 atIndex:0];
            [enc setBytes:&ropeQ length:sizeof(ropeQ) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((Bf * D->heads * (D->headDim / 2) + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setBuffer:D->kbNormBuf offset:0 atIndex:0];
            [enc setBytes:&ropeK length:sizeof(ropeK) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((Bf * D->kvHeads * (D->headDim / 2) + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx->dfKvPipe];
            [enc setBuffer:D->kbNormBuf offset:0 atIndex:0];
            [enc setBuffer:D->vbBuf offset:0 atIndex:1];
            [enc setBuffer:L->kCache offset:0 atIndex:2];
            [enc setBuffer:L->vCache offset:0 atIndex:3];
            [enc setBytes:&storeP length:sizeof(storeP) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((Bf * kvo + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx->dfAttnPipe];
            [enc setBuffer:D->qbNormBuf offset:0 atIndex:0];
            [enc setBuffer:L->kCache offset:0 atIndex:1];
            [enc setBuffer:L->vCache offset:0 atIndex:2];
            [enc setBuffer:D->attBuf offset:0 atIndex:3];
            [enc setBytes:&attnP length:sizeof(attnP) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D->heads, Bf, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_gemv(enc, ctx, L->o, D->attBuf, 0, D->tBuf, 0, Bf, D->hidden, 0, D->hidden);
            [enc setComputePipelineState:ctx->dfConvPipe];
            [enc setBuffer:D->tBuf offset:0 atIndex:0];
            [enc setBuffer:D->kpBuf offset:0 atIndex:1];
            [enc setBuffer:L->attnConvBase offset:0 atIndex:2];
            [enc setBuffer:D->aBuf offset:0 atIndex:3];
            [enc setBytes:&postConv length:sizeof(postConv) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(convWg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx->dfAddPipe];
            [enc setBuffer:D->hBuf offset:0 atIndex:0];
            [enc setBuffer:D->aBuf offset:0 atIndex:1];
            [enc setBytes:&convN length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(convWg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // MLP sublayer
            enc_norm(enc, ctx, D->hBuf, 0, L->ln2, D->nBuf, 0, Bf, D->hidden, 1, D->hidden, D->hidden, 0);
            enc_gemv(enc, ctx, L->mlpConvProj, D->nBuf, 0, D->kpBuf, 0, Bf, 4 * D->convGroups, 0, 4 * D->convGroups);
            [enc setComputePipelineState:ctx->dfConvPipe];
            [enc setBuffer:D->nBuf offset:0 atIndex:0];
            [enc setBuffer:D->kpBuf offset:0 atIndex:1];
            [enc setBuffer:L->mlpConvBase offset:0 atIndex:2];
            [enc setBuffer:D->aBuf offset:0 atIndex:3];
            [enc setBytes:&preConv length:sizeof(preConv) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(convWg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_gemv(enc, ctx, L->gate, D->aBuf, 0, D->gBuf, 0, Bf, D->inter, 0, D->inter);
            enc_gemv(enc, ctx, L->up, D->aBuf, 0, D->uBuf, 0, Bf, D->inter, 0, D->inter);
            uint32_t siluN = Bf * D->inter;
            [enc setComputePipelineState:ctx->siluPipe];
            [enc setBuffer:D->gBuf offset:0 atIndex:0];
            [enc setBuffer:D->uBuf offset:0 atIndex:1];
            [enc setBytes:&siluN length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((siluN + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_gemv(enc, ctx, L->down, D->uBuf, 0, D->tBuf, 0, Bf, D->hidden, 0, D->hidden);

            [enc setComputePipelineState:ctx->dfConvPipe];
            [enc setBuffer:D->tBuf offset:0 atIndex:0];
            [enc setBuffer:D->kpBuf offset:0 atIndex:1];
            [enc setBuffer:L->mlpConvBase offset:0 atIndex:2];
            [enc setBuffer:D->aBuf offset:0 atIndex:3];
            [enc setBytes:&postConv length:sizeof(postConv) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(convWg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx->dfAddPipe];
            [enc setBuffer:D->hBuf offset:0 atIndex:0];
            [enc setBuffer:D->aBuf offset:0 atIndex:1];
            [enc setBytes:&convN length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(convWg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Final norm on mask rows 1..R, target lmHead, top-K, selector hidden projection — all in ONE CB!
        enc_norm(enc, ctx, D->hBuf, (uint64_t)D->hidden * 4, D->norm, D->finBuf, 0, R, D->hidden, 1, D->hidden, D->hidden, 0);
        enc_gemv(enc, ctx, ctx->lmHead, D->finBuf, 0, D->logitsBuf, 0, R, D->vocab, 0, D->vocab);

        DfTopkParams tkp = { D->vocab, D->selectorTopK, 64, 0 };
        [enc setComputePipelineState:ctx->dfTopk1Pipe];
        [enc setBuffer:D->logitsBuf offset:0 atIndex:0];
        [enc setBuffer:D->topScBuf offset:0 atIndex:1];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(R, 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->dfTopk2Pipe];
        [enc setBuffer:D->topScBuf offset:0 atIndex:0];
        [enc setBuffer:D->topOutBuf offset:0 atIndex:1];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_gemv(enc, ctx, D->hiddenProj, D->finBuf, 0, D->hgOutBuf, 0, R, D->selectorRank, 0, D->selectorRank);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;

        // Pairwise codebook path selector on host (~0.05 ms)
        const float *topF = (const float *)D->topOutBuf.contents;
        const uint32_t *topU = (const uint32_t *)D->topOutBuf.contents;
        const float *hgF = (const float *)D->hgOutBuf.contents;
        uint32_t rk = D->selectorRank;
        float ag[512];
        uint32_t prev = verified_token;
        for (uint32_t t = 0; t < R; t++) {
            const uint16_t *aRow = D->predCodebook + (uint64_t)prev * rk;
            const float *gRow = hgF + (size_t)t * rk;
            for (uint32_t j = 0; j < rk; j++) ag[j] = bf16_to_f32(aRow[j]) * gRow[j];
            uint32_t base = t * 2u * D->selectorTopK;
            uint32_t bestId = topU[base + D->selectorTopK];
            float bestScore = -1e30f;
            for (uint32_t ci = 0; ci < D->selectorTopK; ci++) {
                uint32_t cid = topU[base + D->selectorTopK + ci];
                if (cid >= D->vocab) continue;
                const uint16_t *bRow = D->succCodebook + (uint64_t)cid * rk;
                float score = topF[base + ci];
                for (uint32_t j = 0; j < rk; j++) score += ag[j] * bf16_to_f32(bRow[j]);
                if (score > bestScore) { bestScore = score; bestId = cid; }
            }
            out_drafts[t] = bestId;
            prev = bestId;
        }
        return 0;
    }
}

void qwen4_metal_dflash_reset(void *handle) {
    if (!handle) return;
    MetalStageCtx *ctx = (__bridge MetalStageCtx *)handle;
    if (ctx->dflash) { ctx->dflash->tappedCount = 0; ctx->dflash->ctxLen = 0; }
}

void qwen4_metal_stage_destroy(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        MetalStageCtx *ctx = (__bridge_transfer MetalStageCtx *)handle;
        (void)ctx;
    }
}
