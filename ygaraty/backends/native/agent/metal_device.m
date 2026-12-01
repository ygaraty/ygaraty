#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Admission uses the device's dense matmul and binary16 conversion before model loading.
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> matmul, convert;
bool metal_device_open(char *name, size_t size) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
          "kernel void dense(device const float*w,device const float*x,device float*y,"
          "constant uint2& dims,uint i [[thread_position_in_grid]]) {"
          "uint r=i%dims.x,t=i/dims.x; float sum=0; for(uint k=0;k<dims.y;k++)"
          "sum=fma(w[r*dims.y+k],x[t*dims.y+k],sum); y[i]=sum; }"
          "kernel void wire(device const float*x,device half*h,device float*y,"
          "uint i [[thread_position_in_grid]]) { half v=half(x[i]); h[i]=v; y[i]=float(v); }";
        NSError *error=nil;
        id<MTLLibrary> lib=[device newLibraryWithSource:source options:nil error:&error];
        if (lib) {
            matmul=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dense"] error:&error];
            convert=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wire"] error:&error];
        }
        if (!queue || !matmul || !convert) {
            fprintf(stderr,"%s\n",error.localizedDescription.UTF8String ?: "Metal unavailable");
            return false;
        }
        snprintf(name,size,"%s",device.name.UTF8String);
        return true;
    }
}
void metal_limits(uint64_t *caps) {
    caps[0]=caps[1]=device.maxBufferLength;
    caps[2]=31;
    caps[3]=device.maxThreadgroupMemoryLength;
    caps[4]=device.maxThreadsPerThreadgroup.width;
}
uint64_t metal_allocated(void) { return device.currentAllocatedSize; }
bool metal_test(const float *weights, const float *x, uint32_t rows, uint32_t cols,
                uint32_t tokens, void *bits, float *result) {
    @autoreleasepool {
        size_t n=(size_t)rows*tokens;
        id<MTLBuffer> input=[device newBufferWithBytes:x length:(size_t)cols*tokens*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out=[device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> other=weights ? [device newBufferWithBytes:weights length:(size_t)rows*cols*4 options:MTLResourceStorageModeShared]
                                    : [device newBufferWithLength:n*2 options:MTLResourceStorageModeShared];
        if (!input || !out || !other) return false;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:weights ? matmul : convert];
        [enc setBuffer:weights ? other : input offset:0 atIndex:0];
        [enc setBuffer:weights ? input : other offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        uint32_t dims[]={rows,cols};
        if (weights) [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,64),1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(result,out.contents,n*4);
        if (bits) memcpy(bits,other.contents,n*2);
        return true;
    }
}
