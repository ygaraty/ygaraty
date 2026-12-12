#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>

static void check(bool ok, NSString *message) {
    if (!ok) { fprintf(stderr, "%s\n", message.UTF8String); exit(1); }
}
static id<MTLBuffer> readBuffer(id<MTLDevice> device, NSString *path, NSUInteger length) {
    NSData *data = [NSData dataWithContentsOfFile:path];
    check(data.length == length, path);
    return [device newBufferWithBytes:data.bytes length:length options:MTLResourceStorageModeShared];
}
int main() { @autoreleasepool {
    const unsigned tokens = 512, hidden = 4096, channels = 12288;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    NSString *source = [NSString stringWithContentsOfFile:@"bench.metal" encoding:NSUTF8StringEncoding error:&error];
    check(source != nil, error.localizedDescription);
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    check(library != nil, error.localizedDescription);
    NSArray *names = @[@"gemv_Q4_K", @"tensor_gate"];
    NSMutableArray *pipes = [NSMutableArray array];
    for (NSString *name in names) {
        id fn = [library newFunctionWithName:name];
        check(fn != nil, name);
        id pipe = [device newComputePipelineStateWithFunction:fn error:&error];
        check(pipe != nil, error.localizedDescription);
        [pipes addObject:pipe];
    }
    unsigned rowBytes = hidden / 256 * 144;
    id w = readBuffer(device, @"weights.bin", channels * rowBytes);
    id x = readBuffer(device, @"input.bin", tokens * hidden * sizeof(float));
    NSUInteger bytes = tokens * channels * sizeof(float);
    id<MTLBuffer> y = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    for (int round = 0; round < 12; ++round) {
        for (int j = 0; j < 2; ++j) { @autoreleasepool {
            unsigned variant = (round + j) % 2;
            memset(y.contents, 0xff, bytes);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipes[variant]];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            if (variant == 0) {
                unsigned params[] = {channels,hidden,rowBytes,4,0,channels,0,0};
                [enc setBytes:params length:sizeof(params) atIndex:3];
                for (unsigned t = 0; t < tokens; t += 4) {
                    [enc setBufferOffset:t * hidden * sizeof(float) atIndex:1];
                    [enc setBufferOffset:t * channels * sizeof(float) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(channels / 4,4,1)
                        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(channels / 32,tokens / 32,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription);
            printf("%d %u %.8f\n", round, variant, 1000 * (cb.GPUEndTime - cb.GPUStartTime));
            if (round == 11) {
                NSData *out = [NSData dataWithBytesNoCopy:y.contents length:bytes freeWhenDone:NO];
                check([out writeToFile:[names[variant] stringByAppendingString:@".bin"] atomically:YES], @"saving output");
            }
        }}
    }
} return 0; }
