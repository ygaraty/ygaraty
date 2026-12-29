#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#import "layer_encoding.h"

enum { WNorm, WQuery, WKey, WValue, WQueryNorm, WKeyNorm, WOut, WPostNorm,
       WGate, WUp, WDown, WeightCount };
enum { Norm, Query, Key, Value, Mix, Hidden, KeyCache, ValueCache, Scores, ScratchCount };
static const size_t weightBytes[] = {4096,4096*1024*2,512*1024*2,512*1024*2,
    256*4,256*4,1024*2048*2,4096,3584*1024*2,3584*1024*2,1024*3584*2};

@interface AttentionLayer : NSObject {
@public
    id<MTLDevice> device;
    id<MTLComputePipelineState> norm, projection, append, attention, project, gateUp;
    unsigned position, capacity;
    id<MTLBuffer> w[WeightCount], s[ScratchCount];
}
@end
@implementation AttentionLayer
@end

void *attention_open(const char *source, unsigned context, char *error, size_t capacity) {
    @autoreleasepool {
        AttentionLayer *l = [AttentionLayer new];
        if (!context || context > 262144) { snprintf(error,capacity,"invalid context length"); return NULL; }
        l->capacity = context;
        l->device = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [l->device newLibraryWithSource:@(source) options:nil error:&err];
        if (!lib) {
            snprintf(error,capacity,"%s",err.localizedDescription.UTF8String ?: "Metal unavailable");
            return NULL;
        }
        NSArray *names = @[@"normalize",@"attention_project",@"append_position",
                           @"grouped_attention",@"project_add",@"gate_up_1024_3584"];
        __strong id<MTLComputePipelineState> *pipelines[] = {
            &l->norm,&l->projection,&l->append,&l->attention,&l->project,&l->gateUp};
        for (unsigned i=0; i<names.count; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            id<MTLComputePipelineState> p = fn ? [l->device newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 256) {
                snprintf(error,capacity,"pipeline %s: %s",[names[i] UTF8String],
                         err.localizedDescription.UTF8String ?: "unsupported device");
                return NULL;
            }
            *pipelines[i] = p;
        }
        size_t cacheBytes = (size_t)context * 512 * sizeof(uint16_t);
        size_t bytes[] = {4096,4096*4,512*4,512*4,2048*4,3584*4,
                          cacheBytes,cacheBytes,(size_t)context*8*4};
        for (unsigned i=0; i<ScratchCount; ++i) {
            l->s[i]=[l->device newBufferWithLength:bytes[i] options:MTLResourceStorageModeShared];
            if (!l->s[i]) { snprintf(error,capacity,"Metal buffer allocation failed"); return NULL; }
        }
        return (__bridge_retained void *)l;
    }
}

bool attention_weight(void *handle, unsigned index, const void *bytes, size_t size) {
    @autoreleasepool {
        AttentionLayer *l = (__bridge AttentionLayer *)handle;
        if (index >= WeightCount || size != weightBytes[index]) return false;
        l->w[index]=[l->device newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
        return l->w[index] != nil;
    }
}

static void bind(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                 NSArray<id<MTLBuffer>> *buffers) {
    [enc setComputePipelineState:p];
    for (NSUInteger i=0; i<buffers.count; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
}
static void dispatch(id<MTLComputeCommandEncoder> enc, unsigned groups, unsigned width) {
    [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
}
static void normalize(AttentionLayer *l,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> residual,unsigned scale,size_t offset) {
    bind(enc,l->norm,@[residual,l->w[scale],l->s[Norm]]);
    [enc setBufferOffset:offset atIndex:0];
    dispatch(enc,1,MIN(1024,l->norm.maxTotalThreadsPerThreadgroup)/32*32);
}
static void project_add(AttentionLayer *l,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> residual,unsigned weight,
                        unsigned input,uint32_t stride,size_t offset) {
    bind(enc,l->project,@[l->w[weight],l->s[input],residual]);
    [enc setBufferOffset:offset atIndex:2];
    [enc setBytes:&stride length:4 atIndex:3];
    dispatch(enc,128,256);
}

void attention_encode(void *handle,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> residual,unsigned rows) {
    AttentionLayer *l = (__bridge AttentionLayer *)handle;
    for (unsigned i=0;i<rows;i++) {
        size_t offset=i*4096;
        normalize(l,enc,residual,WNorm,offset);
        unsigned position = l->position+i;
        for (unsigned j=0; j<3; ++j) {
            bind(enc,l->projection,@[l->w[WQuery+j],l->s[Norm],l->s[Query+j]]);
            dispatch(enc,j==0 ? 512 : 64,256);
        }
        bind(enc,l->append,@[l->s[Query],l->s[Key],l->s[Value],l->w[WQueryNorm],
                             l->w[WKeyNorm],l->s[KeyCache],l->s[ValueCache]]);
        [enc setBytes:&position length:4 atIndex:7];
        dispatch(enc,10,256);
        bind(enc,l->attention,@[l->s[Query],l->s[KeyCache],l->s[ValueCache],
                                l->s[Scores],l->s[Mix]]);
        [enc setBytes:&position length:4 atIndex:5];
        [enc setBytes:&l->capacity length:4 atIndex:6];
        dispatch(enc,8,256);
        project_add(l,enc,residual,WOut,Mix,2048/4,offset);
        normalize(l,enc,residual,WPostNorm,offset);
        bind(enc,l->gateUp,@[l->w[WGate],l->w[WUp],l->s[Norm],l->s[Hidden]]);
        dispatch(enc,3584/8,256);
        project_add(l,enc,residual,WDown,Hidden,3584/4,offset);
    }
}

void attention_reset(void *handle) {
    AttentionLayer *l = (__bridge AttentionLayer *)handle;
    l->position = 0;
}
void attention_close(void *handle) { CFBridgingRelease(handle); }

unsigned attention_remaining(void *handle) {
    AttentionLayer *l = (__bridge AttentionLayer *)handle;
    return l->capacity - l->position;
}
void attention_advance(void *handle, unsigned rows) {
    ((__bridge AttentionLayer *)handle)->position += rows;
}
