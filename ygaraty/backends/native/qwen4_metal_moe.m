// Native Apple Silicon Metal routed MoE FFI library for Qwen4-35B-A3B.
// Holds up to 40/40 routed MoE layers in contiguous MTLBuffers (no 128 MiB limit)
// and executes fused gate+up+SiLU -> down in a single MTLCommandBuffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    KIND_IQ3_S = 0,
    KIND_IQ2_S = 1,
    KIND_IQ2_XS = 2,
    KIND_IQ2_XXS = 3,
    KIND_IQ1_M = 4,
    KIND_IQ1_S = 5,
    KIND_Q4_K = 6,
    KIND_IQ3_XXS = 7,
    KIND_COUNT = 8,
};

static const char *KIND_NAMES[KIND_COUNT] = {
    "IQ3_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S", "Q4_K", "IQ3_XXS"
};

typedef struct {
    uint32_t gateRowBytes;
    uint32_t gateExpBytes;
    uint32_t upRowBytes;
    uint32_t upExpBytes;
    uint32_t downRowBytes;
    uint32_t downExpBytes;
    uint32_t tokens;
    uint32_t pad;
} MoeParams;

@interface MetalMoeLayer : NSObject {
@public
    int gateKind, upKind, downKind;
    uint32_t gateRowBytes, gateExpBytes;
    uint32_t upRowBytes, upExpBytes;
    uint32_t downRowBytes, downExpBytes;
    id<MTLBuffer> gateBuf, upBuf, downBuf;
}
@end
@implementation MetalMoeLayer
@end

@interface MetalMoeCtx : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> fguPipe[KIND_COUNT];
    id<MTLComputePipelineState> gatePipe[KIND_COUNT];
    id<MTLComputePipelineState> upPipe[KIND_COUNT];
    id<MTLComputePipelineState> downPipe[KIND_COUNT];
    NSMutableArray *layers;
    uint32_t maxLayers, maxTokens;
    id<MTLBuffer> xBuf, idsBuf, weightsBuf, midBuf, outBuf;
}
@end
@implementation MetalMoeCtx
@end

static id<MTLBuffer> load_slice(id<MTLDevice> dev, int fd, uint64_t offset, uint64_t nbytes) {
    uint64_t padded = (nbytes + 15ULL) & ~15ULL;
    id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)padded options:MTLResourceStorageModeShared];
    if (!buf) return nil;
    uint8_t *dst = (uint8_t *)buf.contents;
    uint64_t done = 0;
    while (done < nbytes) {
        ssize_t n = pread(fd, dst + done, (size_t)(nbytes - done), (off_t)(offset + done));
        if (n <= 0) return nil;
        done += (uint64_t)n;
    }
    if (padded > nbytes) memset(dst + nbytes, 0, (size_t)(padded - nbytes));
    return buf;
}

void *qwen4_metal_moe_create(const char *shader_dir, uint32_t max_layers, uint32_t max_tokens) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSError *err = nil;
        NSString *dir = @(shader_dir);
        NSString *tblPath = [dir stringByAppendingPathComponent:@"qwen4_metal_iq_tables.h"];
        NSString *srcPath = [dir stringByAppendingPathComponent:@"qwen4_metal_moe.metal"];
        NSString *tbl = [NSString stringWithContentsOfFile:tblPath encoding:NSUTF8StringEncoding error:&err];
        if (!tbl) {
            fprintf(stderr, "[metal_moe] read tables failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }
        NSString *src = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "[metal_moe] read metal source failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }
        src = [src stringByReplacingOccurrencesOfString:@"#include \"qwen4_metal_iq_tables.h\"" withString:tbl];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal_moe] compile metal failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }
        MetalMoeCtx *ctx = [MetalMoeCtx new];
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->maxLayers = max_layers;
        ctx->maxTokens = max_tokens;
        ctx->layers = [NSMutableArray arrayWithCapacity:max_layers];
        for (uint32_t i = 0; i < max_layers; i++) [ctx->layers addObject:[NSNull null]];

        for (int k = 0; k < KIND_COUNT; k++) {
            NSString *kn = @(KIND_NAMES[k]);
            NSString *names[4] = {
                [NSString stringWithFormat:@"moe_fgu_%@", kn],
                [NSString stringWithFormat:@"moe_gate_%@", kn],
                [NSString stringWithFormat:@"moe_up_%@", kn],
                [NSString stringWithFormat:@"moe_down_%@", kn],
            };
            __strong id<MTLComputePipelineState> *dsts[4] = {
                &ctx->fguPipe[k], &ctx->gatePipe[k], &ctx->upPipe[k], &ctx->downPipe[k]
            };
            for (int p = 0; p < 4; p++) {
                id<MTLFunction> fn = [lib newFunctionWithName:names[p]];
                if (!fn) {
                    fprintf(stderr, "[metal_moe] missing kernel %s\n", names[p].UTF8String);
                    return NULL;
                }
                *dsts[p] = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!*dsts[p]) {
                    fprintf(stderr, "[metal_moe] pipeline %s failed: %s\n",
                            names[p].UTF8String, err.localizedDescription.UTF8String);
                    return NULL;
                }
            }
        }
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        ctx->xBuf = [dev newBufferWithLength:max_tokens * 2048 * sizeof(float) options:shared];
        ctx->idsBuf = [dev newBufferWithLength:max_tokens * 8 * sizeof(uint32_t) options:shared];
        ctx->weightsBuf = [dev newBufferWithLength:max_tokens * 8 * sizeof(float) options:shared];
        ctx->midBuf = [dev newBufferWithLength:max_tokens * 8 * 512 * sizeof(float) options:MTLResourceStorageModePrivate];
        ctx->outBuf = [dev newBufferWithLength:max_tokens * 2048 * sizeof(float) options:shared];
        if (!ctx->queue || !ctx->xBuf || !ctx->idsBuf || !ctx->weightsBuf || !ctx->midBuf || !ctx->outBuf) {
            return NULL;
        }
        return (__bridge_retained void *)ctx;
    }
}

int qwen4_metal_moe_load_layer(
    void *handle,
    uint32_t layer,
    const char *path,
    int32_t gate_kind, uint64_t gate_off, uint64_t gate_bytes, uint32_t gate_row_bytes,
    int32_t up_kind, uint64_t up_off, uint64_t up_bytes, uint32_t up_row_bytes,
    int32_t down_kind, uint64_t down_off, uint64_t down_bytes, uint32_t down_row_bytes
) {
    @autoreleasepool {
        if (!handle) return -1;
        MetalMoeCtx *ctx = (__bridge MetalMoeCtx *)handle;
        if (layer >= ctx->maxLayers) return -2;
        if (gate_kind < 0 || gate_kind >= KIND_COUNT ||
            up_kind < 0 || up_kind >= KIND_COUNT ||
            down_kind < 0 || down_kind >= KIND_COUNT) return -3;
        int fd = open(path, O_RDONLY);
        if (fd < 0) return -4;
        MetalMoeLayer *L = [MetalMoeLayer new];
        L->gateKind = gate_kind;
        L->upKind = up_kind;
        L->downKind = down_kind;
        L->gateRowBytes = gate_row_bytes;
        L->gateExpBytes = (uint32_t)(gate_bytes / 256ULL);
        L->upRowBytes = up_row_bytes;
        L->upExpBytes = (uint32_t)(up_bytes / 256ULL);
        L->downRowBytes = down_row_bytes;
        L->downExpBytes = (uint32_t)(down_bytes / 256ULL);
        L->gateBuf = load_slice(ctx->device, fd, gate_off, gate_bytes);
        L->upBuf = load_slice(ctx->device, fd, up_off, up_bytes);
        L->downBuf = load_slice(ctx->device, fd, down_off, down_bytes);
        close(fd);
        if (!L->gateBuf || !L->upBuf || !L->downBuf) return -5;
        ctx->layers[layer] = L;
        return 0;
    }
}

int qwen4_metal_moe_run(
    void *handle,
    uint32_t layer,
    const float *x_in,
    const int32_t *ids_in,
    const float *weights_in,
    float *out_buf,
    uint32_t tokens
) {
    @autoreleasepool {
        if (!handle || tokens < 1) return -1;
        MetalMoeCtx *ctx = (__bridge MetalMoeCtx *)handle;
        if (layer >= ctx->maxLayers || tokens > ctx->maxTokens) return -2;
        id obj = ctx->layers[layer];
        if (obj == [NSNull null]) return -3;
        MetalMoeLayer *L = (MetalMoeLayer *)obj;

        memcpy(ctx->xBuf.contents, x_in, (size_t)tokens * 2048 * sizeof(float));
        memcpy(ctx->idsBuf.contents, ids_in, (size_t)tokens * 8 * sizeof(uint32_t));
        memcpy(ctx->weightsBuf.contents, weights_in, (size_t)tokens * 8 * sizeof(float));

        MoeParams params = {
            L->gateRowBytes, L->gateExpBytes,
            L->upRowBytes, L->upExpBytes,
            L->downRowBytes, L->downExpBytes,
            tokens, 0
        };

        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg = MTLSizeMake(32, 4, 1);

        if (L->gateKind == L->upKind) {
            [enc setComputePipelineState:ctx->fguPipe[L->gateKind]];
            [enc setBuffer:L->gateBuf offset:0 atIndex:0];
            [enc setBuffer:L->upBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->xBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->idsBuf offset:0 atIndex:3];
            [enc setBuffer:ctx->midBuf offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(128, 8, tokens) threadsPerThreadgroup:tg];
        } else {
            [enc setComputePipelineState:ctx->gatePipe[L->gateKind]];
            [enc setBuffer:L->gateBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->xBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->idsBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->midBuf offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, 8, tokens) threadsPerThreadgroup:tg];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ctx->upPipe[L->upKind]];
            [enc setBuffer:L->upBuf offset:0 atIndex:0];
            [enc setBuffer:ctx->xBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->idsBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->midBuf offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, 8, tokens) threadsPerThreadgroup:tg];
        }

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ctx->downPipe[L->downKind]];
        [enc setBuffer:L->downBuf offset:0 atIndex:0];
        [enc setBuffer:ctx->midBuf offset:0 atIndex:1];
        [enc setBuffer:ctx->idsBuf offset:0 atIndex:2];
        [enc setBuffer:ctx->weightsBuf offset:0 atIndex:3];
        [enc setBuffer:ctx->outBuf offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(512, 1, tokens) threadsPerThreadgroup:tg];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(out_buf, ctx->outBuf.contents, (size_t)tokens * 2048 * sizeof(float));
        return 0;
    }
}

void qwen4_metal_moe_destroy(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        MetalMoeCtx *ctx = (__bridge_transfer MetalMoeCtx *)handle;
        (void)ctx;
    }
}
