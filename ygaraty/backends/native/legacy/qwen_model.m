#import "layer_encoding.h"
#include <string.h>

enum { Width = 1024, Vocabulary = 248320, Layers = 24 };
@interface ModelStage : NSObject {
@public
    unsigned first, end;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> rows, table, scale, norm, logits, partial, token;
    id<MTLComputePipelineState> embed, normalize, head, argmaxTiles, argmaxToken;
}
@end
@implementation ModelStage
@end

void *model_stage_open(const char *source, unsigned first, unsigned end, char *error, size_t size) {
    @autoreleasepool {
        if (first >= end || end > Layers) return NULL;
        ModelStage *s = [ModelStage new];
        s->first = first;
        s->end = end;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        s->queue = [device newCommandQueue];
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        s->rows = [device newBufferWithLength:64*Width*sizeof(float) options:shared];
        if (!s->queue || !s->rows) { snprintf(error,size,"Metal device or buffer unavailable"); return NULL; }
        if (first == 0 || end == Layers) {
            s->table = [device newBufferWithLength:(size_t)Vocabulary*Width*2 options:shared];
            if (!s->table) { snprintf(error,size,"could not allocate vocabulary table"); return NULL; }
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:@(source) options:nil error:&err];
            NSArray *names = @[@"embed_tokens", @"normalize", @"vocab_head_1024_248320"];
            __strong id<MTLComputePipelineState> *targets[] = {&s->embed, &s->normalize, &s->head};
            for (unsigned i=0; i<3; ++i) {
                id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
                *targets[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
                if (!*targets[i] || (*targets[i]).threadExecutionWidth != 32 ||
                    (*targets[i]).maxTotalThreadsPerThreadgroup < 256) {
                    snprintf(error,size,"%s",err.localizedDescription.UTF8String ?: "unsupported pipeline");
                    return NULL;
                }
            }
            // Older stage images contain only the logits head.
            if (end == Layers && [lib.functionNames containsObject:@"argmax_tiles"]) {
                id<MTLFunction> tiles = [lib newFunctionWithName:@"argmax_tiles"];
                id<MTLFunction> token = [lib newFunctionWithName:@"argmax_token"];
                s->argmaxTiles = [device newComputePipelineStateWithFunction:tiles error:&err];
                s->argmaxToken = token ? [device newComputePipelineStateWithFunction:token error:&err] : nil;
                s->partial = [device newBufferWithLength:((Vocabulary+1023)/1024)*8 options:MTLResourceStorageModePrivate];
                s->token = [device newBufferWithLength:4 options:shared];
                if (s->argmaxTiles.threadExecutionWidth != 32 || s->argmaxToken.threadExecutionWidth != 32 ||
                    !s->partial || !s->token) {
                    snprintf(error,size,"%s",err.localizedDescription.UTF8String ?: "unsupported Metal argmax");
                    return NULL;
                }
            }
        }
        if (end == Layers) {
            s->norm = [device newBufferWithLength:Width*4 options:shared];
            s->scale = [device newBufferWithLength:Width*4 options:shared];
            s->logits = [device newBufferWithLength:Vocabulary*4 options:shared];
            if (!s->norm || !s->scale || !s->logits) { snprintf(error,size,"head allocation failed"); return NULL; }
        }
        return (__bridge_retained void *)s;
    }
}
bool model_stage_upload(void *handle, int first, const void *data, size_t bytes) {
    ModelStage *s = (__bridge ModelStage *)handle;
    if (first == -1 && s->scale && bytes == Width*4) { memcpy(s->scale.contents,data,bytes); return true; }
    if (!s->table || first < 0 || first >= Vocabulary || bytes > (size_t)(Vocabulary-first)*Width*2) return false;
    memcpy((char *)s->table.contents + (size_t)first*Width*2,data,bytes);
    return true;
}
static void launch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
                   NSArray<id<MTLBuffer>> *buffers, unsigned groups, unsigned width) {
    [enc setComputePipelineState:pipeline];
    for (unsigned i=0; i<buffers.count; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
}
// Input is token IDs for the first stage or hidden rows elsewhere. Only the final
// position needs logits for greedy prefill. Internal stage boundaries stay on GPU.
static bool run_stage(void *handle, void *const *blocks, const void *input, unsigned count,
                     bool emit, float *output, uint32_t *token, double *gpu_ms) {
    @autoreleasepool {
        ModelStage *s = (__bridge ModelStage *)handle;
        if (!count || count>64 || (token && !s->token)) return false;
        for (unsigned i=s->first; i<s->end; ++i)
            if (i%4 == 3 && count > attention_remaining(blocks[i-s->first])) return false;
        id<MTLCommandBuffer> cmd = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        if (!s->first) {
            [enc setComputePipelineState:s->embed];
            [enc setBuffer:s->table offset:0 atIndex:0];
            [enc setBytes:input length:count*4 atIndex:1];
            [enc setBuffer:s->rows offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(count*4,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        } else memcpy(s->rows.contents,input,count*Width*4);
        for (unsigned i=s->first; i<s->end; ++i) {
            if (i%4 == 3) attention_encode(blocks[i-s->first],enc,s->rows,count);
            else delta_encode(blocks[i-s->first],enc,s->rows,count);
        }
        if (s->end == Layers && emit) {
            [enc setComputePipelineState:s->normalize];
            [enc setBuffer:s->rows offset:(count-1)*Width*4 atIndex:0];
            [enc setBuffer:s->scale offset:0 atIndex:1];
            [enc setBuffer:s->norm offset:0 atIndex:2];
            unsigned width = MIN(1024,s->normalize.maxTotalThreadsPerThreadgroup)/32*32;
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            launch(enc,s->head,@[s->table,s->norm,s->logits],Vocabulary/8,128);
            if (token) {
                launch(enc,s->argmaxTiles,@[s->logits,s->partial],(Vocabulary+1023)/1024,32);
                launch(enc,s->argmaxToken,@[s->partial,s->logits,s->token],1,32);
            }
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        for (unsigned i=s->first; i<s->end; ++i)
            if (i%4 == 3) attention_advance(blocks[i-s->first],count);
        if (s->end < Layers) memcpy(output,s->rows.contents,count*Width*4);
        else if (emit && token) memcpy(token,s->token.contents,sizeof(*token));
        else if (emit) memcpy(output,s->logits.contents,Vocabulary*4);
        *gpu_ms = (cmd.GPUEndTime-cmd.GPUStartTime)*1000;
        return true;
    }
}
bool model_stage_run(void *stage, void *const *blocks, const void *input, unsigned count,
                     bool emit, float *output, double *gpu_ms) {
    return run_stage(stage,blocks,input,count,emit,output,NULL,gpu_ms);
}
bool model_stage_token(void *stage, void *const *blocks, const void *input, unsigned count,
                       bool emit, uint32_t *token, double *gpu_ms) {
    return run_stage(stage,blocks,input,count,emit,NULL,token,gpu_ms);
}
void model_stage_close(void *handle) { CFBridgingRelease(handle); }
