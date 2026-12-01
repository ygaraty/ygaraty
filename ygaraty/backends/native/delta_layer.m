#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#import "layer_encoding.h"

enum { WNorm, WQKV, WZ, WA, WB, WConv, WDecay, WDt, WScale, WOut,
       WPostNorm, WGate, WUp, WDown, WeightCount };
enum { Norm, QKV, Z, Alpha, Beta, History, Memory, Mix, Hidden, ScratchCount };
static const size_t floats[] = {1024,6144,2048,16,16,3*6144,16*128*128,2048,3584};
static const size_t weightBytes[] = {4096,6144*1024*2,2048*1024*2,16*1024*2,16*1024*2,
    6144*4*4,64,64,128*4,1024*2048*2,4096,3584*1024*2,3584*1024*2,1024*3584*2};

@interface DeltaLayer : NSObject {
@public
    id<MTLDevice> device;
    id<MTLComputePipelineState> norm, projections, conv, recurrence, project, gateUp;
    id<MTLBuffer> w[WeightCount], s[ScratchCount];
}
@end
@implementation DeltaLayer
@end

void *delta_open(const char *source, char *error, size_t capacity) {
    @autoreleasepool {
        DeltaLayer *l = [DeltaLayer new];
        l->device = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [l->device newLibraryWithSource:@(source) options:nil error:&err];
        if (!lib) {
            snprintf(error,capacity,"%s",err.localizedDescription.UTF8String ?: "Metal unavailable");
            return NULL;
        }
        NSArray *names = @[@"normalize",@"delta_projections_1024",@"causal_conv",
                           @"gated_recurrence",@"project_add",@"gate_up_1024_3584"];
        __strong id<MTLComputePipelineState> *pipelines[] = {
            &l->norm,&l->projections,&l->conv,&l->recurrence,&l->project,&l->gateUp};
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
        for (unsigned i=0; i<ScratchCount; ++i) {
            l->s[i]=[l->device newBufferWithLength:floats[i]*4 options:MTLResourceStorageModeShared];
            if (!l->s[i]) { snprintf(error,capacity,"Metal buffer allocation failed"); return NULL; }
        }
        memset(l->s[History].contents,0,floats[History]*4);
        memset(l->s[Memory].contents,0,floats[Memory]*4);
        return (__bridge_retained void *)l;
    }
}

bool delta_weight(void *handle, unsigned index, const void *bytes, size_t size) {
    @autoreleasepool {
        DeltaLayer *l = (__bridge DeltaLayer *)handle;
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
static void normalize(DeltaLayer *l,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> residual,unsigned scale,size_t offset) {
    bind(enc,l->norm,@[residual,l->w[scale],l->s[Norm]]);
    [enc setBufferOffset:offset atIndex:0];
    dispatch(enc,1,MIN(1024,l->norm.maxTotalThreadsPerThreadgroup)/32*32);
}
static void project_add(DeltaLayer *l,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> residual,unsigned weight,
                        unsigned input,uint32_t stride,size_t offset) {
    bind(enc,l->project,@[l->w[weight],l->s[input],residual]);
    [enc setBufferOffset:offset atIndex:2];
    [enc setBytes:&stride length:4 atIndex:3];
    dispatch(enc,128,256);
}

void delta_encode(void *handle,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> residual,unsigned rows) {
    DeltaLayer *l = (__bridge DeltaLayer *)handle;
    for (unsigned i=0;i<rows;i++) {
        size_t offset=i*4096;
        normalize(l,enc,residual,WNorm,offset);
        bind(enc,l->projections,@[l->w[WQKV],l->w[WZ],l->w[WA],l->w[WB],l->s[QKV],
                                  l->s[Z],l->s[Alpha],l->s[Beta],l->s[Norm]]);
        dispatch(enc,258,256);
        bind(enc,l->conv,@[l->s[QKV],l->w[WConv],l->s[History]]);
        dispatch(enc,24,256);
        bind(enc,l->recurrence,@[l->s[QKV],l->s[Z],l->s[Alpha],l->s[Beta],l->w[WDecay],
                                 l->w[WDt],l->w[WScale],l->s[Memory],l->s[Mix]]);
        dispatch(enc,16,128);
        project_add(l,enc,residual,WOut,Mix,2048/4,offset);
        normalize(l,enc,residual,WPostNorm,offset);
        bind(enc,l->gateUp,@[l->w[WGate],l->w[WUp],l->s[Norm],l->s[Hidden]]);
        dispatch(enc,3584/8,256);
        project_add(l,enc,residual,WDown,Hidden,3584/4,offset);
    }
}

void delta_reset(void *handle) {
    DeltaLayer *l = (__bridge DeltaLayer *)handle;
    memset(l->s[History].contents,0,floats[History]*4);
    memset(l->s[Memory].contents,0,floats[Memory]*4);
}
void delta_close(void *handle) { CFBridgingRelease(handle); }
