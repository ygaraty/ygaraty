#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "../gpu_runtime.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

@interface YGTrainContext : NSObject
@property (nonatomic, assign) YGGpuDevice *gpu;
@property (nonatomic, assign) YGGpuBuffer *arenaBuf;
@property (nonatomic, assign) YGGpuBuffer *targetsBuf;
@property (nonatomic, assign) YGGpuBuffer *faultBuf;
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> psoPoint;
@property (nonatomic, strong) id<MTLComputePipelineState> psoRowFast;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMatmulF32;
@property (nonatomic, strong) id<MTLComputePipelineState> psoMatmulF16;
@property (nonatomic, strong) id<MTLComputePipelineState> psoConv;
@property (nonatomic, strong) id<MTLComputePipelineState> psoCastF16;
@property (nonatomic, strong) id<MTLBuffer> arena;
@property (nonatomic, strong) id<MTLBuffer> f16Scratch;
@property (nonatomic, strong) id<MTLBuffer> targets;
@property (nonatomic, strong) id<MTLBuffer> fault;
@property (nonatomic, assign) size_t arenaCapacity;
@property (nonatomic, assign) size_t f16ScratchCapacity;
@property (nonatomic, assign) size_t targetsCapacity;
@end

@implementation YGTrainContext
@end

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "metal_training: missing function %s\n", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "metal_training: PSO error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

void *yg_train_ctx_create(const char *metal_path) {
    @autoreleasepool {
        YGGpuDevice *gpu = yg_gpu_open();
        if (!gpu) return NULL;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)yg_gpu_native_device(gpu);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)yg_gpu_native_queue(gpu);
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "metal_training: failed to read %s: %s\n",
                    metal_path, [[err localizedDescription] UTF8String]);
            yg_gpu_close(gpu);
            return NULL;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "metal_training: compile error: %s\n",
                    [[err localizedDescription] UTF8String]);
            yg_gpu_close(gpu);
            return NULL;
        }
        YGTrainContext *ctx = [[YGTrainContext alloc] init];
        ctx.gpu = gpu;
        ctx.device = dev;
        ctx.queue = queue;
        ctx.psoPoint = make_pso(dev, lib, @"point_f32");
        ctx.psoRowFast = make_pso(dev, lib, @"row_fast_f32");
        ctx.psoMatmulF32 = make_pso(dev, lib, @"matmul_simd_f32");
        ctx.psoMatmulF16 = make_pso(dev, lib, @"matmul_simd_f16_accum_f32");
        ctx.psoConv = make_pso(dev, lib, @"conv_f32");
        ctx.psoCastF16 = make_pso(dev, lib, @"cast_f32_to_f16");
        ctx.faultBuf = yg_gpu_alloc(gpu, sizeof(uint32_t), YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE);
        if (ctx.faultBuf) {
            ctx.fault = (__bridge id<MTLBuffer>)yg_gpu_native_buffer(ctx.faultBuf);
        }
        if (!ctx.psoPoint || !ctx.psoRowFast || !ctx.psoMatmulF32 || !ctx.psoMatmulF16 || !ctx.psoConv || !ctx.psoCastF16 || !ctx.fault) {
            if (ctx.faultBuf) yg_gpu_free(gpu, ctx.faultBuf);
            yg_gpu_close(gpu);
            return NULL;
        }
        return (__bridge_retained void *)ctx;
    }
}

void yg_train_ctx_destroy(void *raw_ctx) {
    if (!raw_ctx) return;
    @autoreleasepool {
        YGTrainContext *ctx = (__bridge_transfer YGTrainContext *)raw_ctx;
        if (ctx.gpu) {
            if (ctx.arenaBuf) yg_gpu_free(ctx.gpu, ctx.arenaBuf);
            if (ctx.targetsBuf) yg_gpu_free(ctx.gpu, ctx.targetsBuf);
            if (ctx.faultBuf) yg_gpu_free(ctx.gpu, ctx.faultBuf);
            yg_gpu_close(ctx.gpu);
            ctx.gpu = NULL;
        }
    }
}

const char *yg_train_device_name(void *raw_ctx) {
    YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
    return [[ctx.device name] UTF8String];
}

YGGpuDevice *yg_train_gpu_device(void *raw_ctx) {
    YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
    return ctx ? ctx.gpu : NULL;
}

int yg_train_device_info(void *raw_ctx, YGGpuDeviceInfo *out) {
    YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
    if (!ctx || !ctx.gpu || !out) return -1;
    yg_gpu_info(ctx.gpu, out);
    return 0;
}

int yg_train_upload_arena(void *raw_ctx, size_t offset, size_t count) {
    YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
    if (!ctx || !ctx.gpu || !ctx.arenaBuf || count == 0) return 0;
    return yg_gpu_upload(ctx.gpu, ctx.arenaBuf, offset * sizeof(float), NULL, count * sizeof(float));
}

int yg_train_download_arena(void *raw_ctx, size_t offset, size_t count) {
    YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
    if (!ctx || !ctx.gpu || !ctx.arenaBuf || count == 0) return 0;
    return yg_gpu_download(ctx.gpu, ctx.arenaBuf, offset * sizeof(float), NULL, count * sizeof(float));
}

float *yg_train_ensure_arena(void *raw_ctx, size_t num_floats) {
    @autoreleasepool {
        YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
        size_t bytes = num_floats * sizeof(float);
        if (bytes < 4096) bytes = 4096;
        if (!ctx.arenaBuf || ctx.arenaCapacity < bytes) {
            if (ctx.arenaBuf) yg_gpu_free(ctx.gpu, ctx.arenaBuf);
            ctx.arenaBuf = yg_gpu_alloc(ctx.gpu, bytes, YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE);
            if (!ctx.arenaBuf) return NULL;
            ctx.arena = (__bridge id<MTLBuffer>)yg_gpu_native_buffer(ctx.arenaBuf);
            ctx.arenaCapacity = yg_gpu_size(ctx.arenaBuf);
        }
        return (float *)yg_gpu_host_ptr(ctx.arenaBuf);
    }
}

uint32_t *yg_train_ensure_targets(void *raw_ctx, size_t num_u32) {
    @autoreleasepool {
        YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
        size_t bytes = num_u32 * sizeof(uint32_t);
        if (bytes < 256) bytes = 256;
        if (!ctx.targetsBuf || ctx.targetsCapacity < bytes) {
            if (ctx.targetsBuf) yg_gpu_free(ctx.gpu, ctx.targetsBuf);
            ctx.targetsBuf = yg_gpu_alloc(ctx.gpu, bytes, YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE);
            if (!ctx.targetsBuf) return NULL;
            ctx.targets = (__bridge id<MTLBuffer>)yg_gpu_native_buffer(ctx.targetsBuf);
            ctx.targetsCapacity = yg_gpu_size(ctx.targetsBuf);
        }
        return (uint32_t *)yg_gpu_host_ptr(ctx.targetsBuf);
    }
}

int yg_train_execute_ops(void *raw_ctx, const YGTrainOp *ops, uint32_t num_ops) {
    @autoreleasepool {
        YGTrainContext *ctx = (__bridge YGTrainContext *)raw_ctx;
        if (!ctx || !ctx.arena || !ctx.targets) return -1;

        uint32_t *fault_ptr = (uint32_t *)[ctx.fault contents];
        *fault_ptr = 0;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = nil;

        #define ENSURE_ENC() do { \
            if (!enc) { \
                enc = [cmd computeCommandEncoder]; \
                [enc setBuffer:ctx.arena offset:0 atIndex:0]; \
                [enc setBuffer:ctx.fault offset:0 atIndex:2]; \
                [enc setBuffer:ctx.targets offset:0 atIndex:3]; \
            } \
        } while (0)

        for (uint32_t i = 0; i < num_ops; i++) {
            const YGTrainOp *op = &ops[i];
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
                ENSURE_ENC();
                if (fast_groups > 0u) {
                    [enc setComputePipelineState:ctx.psoRowFast];
                    [enc setBytes:&op->u.point length:sizeof(YGPointDims) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(fast_groups, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.psoPoint];
                    [enc setBytes:&op->u.point length:sizeof(YGPointDims) atIndex:1];
                    MTLSize grid = MTLSizeMake(total, 1, 1);
                    MTLSize tg = MTLSizeMake(total < 64 ? total : 64, 1, 1);
                    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                }
            } else if (op->kind == 1 || op->kind == 2) {
                const YGPointDims *d = &op->u.point;
                // Use Apple MPSMatrixMultiplication for large contiguous GEMMs:
                // kind==1: FP32 (~1.0 TFLOP/s on M1)
                // kind==2: FP16 inputs + FP32 output/accum (~1.8-2.2+ TFLOP/s on M1!)
                BOOL contiguous = (d->m >= 64 && d->n >= 64 && d->k >= 64 &&
                                   d->a.rows == d->m && d->a.cols == d->k &&
                                   d->b.rows == d->k && d->b.cols == d->n &&
                                   d->dest.rows == d->m && d->dest.cols == d->n);
                if (contiguous && op->kind == 1) {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    MPSMatrixDescriptor *descA = [MPSMatrixDescriptor
                        matrixDescriptorWithRows:d->m columns:d->k
                                        rowBytes:(size_t)d->a.stride * sizeof(float)
                                        dataType:MPSDataTypeFloat32];
                    MPSMatrixDescriptor *descB = [MPSMatrixDescriptor
                        matrixDescriptorWithRows:d->k columns:d->n
                                        rowBytes:(size_t)d->b.stride * sizeof(float)
                                        dataType:MPSDataTypeFloat32];
                    MPSMatrixDescriptor *descC = [MPSMatrixDescriptor
                        matrixDescriptorWithRows:d->m columns:d->n
                                        rowBytes:(size_t)d->dest.stride * sizeof(float)
                                        dataType:MPSDataTypeFloat32];
                    MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:ctx.arena
                                                                 offset:(size_t)d->a.offset * sizeof(float)
                                                             descriptor:descA];
                    MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:ctx.arena
                                                                 offset:(size_t)d->b.offset * sizeof(float)
                                                             descriptor:descB];
                    MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:ctx.arena
                                                                 offset:(size_t)d->dest.offset * sizeof(float)
                                                             descriptor:descC];
                    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:ctx.device
                         transposeLeft:NO transposeRight:NO
                            resultRows:d->m resultColumns:d->n interiorColumns:d->k
                                 alpha:1.0 beta:0.0];
                    [mm encodeToCommandBuffer:cmd leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                } else if (contiguous && op->kind == 2 && d->a.stride == d->k && d->b.stride == d->n) {
                    uint32_t elemsA = d->m * d->k;
                    uint32_t elemsB = d->k * d->n;
                    uint32_t offB_h = (elemsA + 15u) & ~15u;
                    size_t needBytes = (size_t)(offB_h + elemsB) * sizeof(uint16_t);
                    if (!ctx.f16Scratch || ctx.f16ScratchCapacity < needBytes) {
                        size_t alloc = needBytes < 4096 ? 4096 : needBytes;
                        ctx.f16Scratch = [ctx.device newBufferWithLength:alloc
                                                                 options:MTLResourceStorageModePrivate];
                        ctx.f16ScratchCapacity = alloc;
                    }
                    // Cast A and B to FP16 on GPU in the same command buffer
                    ENSURE_ENC();
                    [enc setComputePipelineState:ctx.psoCastF16];
                    [enc setBuffer:ctx.arena offset:0 atIndex:0];
                    [enc setBuffer:ctx.f16Scratch offset:0 atIndex:1];
                    uint32_t cfgA[3] = {d->a.offset, 0u, elemsA};
                    [enc setBytes:cfgA length:sizeof(cfgA) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(elemsA, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(elemsA < 256 ? elemsA : 256, 1, 1)];
                    uint32_t cfgB[3] = {d->b.offset, offB_h, elemsB};
                    [enc setBytes:cfgB length:sizeof(cfgB) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(elemsB, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(elemsB < 256 ? elemsB : 256, 1, 1)];
                    [enc endEncoding]; enc = nil;

                    MPSMatrixDescriptor *descA = [MPSMatrixDescriptor
                        matrixDescriptorWithRows:d->m columns:d->k
                                        rowBytes:(size_t)d->k * sizeof(uint16_t)
                                        dataType:MPSDataTypeFloat16];
                    MPSMatrixDescriptor *descB = [MPSMatrixDescriptor
                        matrixDescriptorWithRows:d->k columns:d->n
                                        rowBytes:(size_t)d->n * sizeof(uint16_t)
                                        dataType:MPSDataTypeFloat16];
                    MPSMatrixDescriptor *descC = [MPSMatrixDescriptor
                        matrixDescriptorWithRows:d->m columns:d->n
                                        rowBytes:(size_t)d->dest.stride * sizeof(float)
                                        dataType:MPSDataTypeFloat32];
                    MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:ctx.f16Scratch
                                                                 offset:0
                                                             descriptor:descA];
                    MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:ctx.f16Scratch
                                                                 offset:(size_t)offB_h * sizeof(uint16_t)
                                                             descriptor:descB];
                    MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:ctx.arena
                                                                 offset:(size_t)d->dest.offset * sizeof(float)
                                                             descriptor:descC];
                    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:ctx.device
                         transposeLeft:NO transposeRight:NO
                            resultRows:d->m resultColumns:d->n interiorColumns:d->k
                                 alpha:1.0 beta:0.0];
                    [mm encodeToCommandBuffer:cmd leftMatrix:matA rightMatrix:matB resultMatrix:matC];
                } else {
                    ENSURE_ENC();
                    [enc setComputePipelineState:(op->kind == 2 ? ctx.psoMatmulF16 : ctx.psoMatmulF32)];
                    [enc setBytes:d length:sizeof(YGPointDims) atIndex:1];
                    uint32_t gx = (d->n + 31u) / 32u;
                    uint32_t gy = (d->m + 31u) / 32u;
                    MTLSize groups = MTLSizeMake(gx, gy, 1);
                    MTLSize tg = MTLSizeMake(128, 1, 1);
                    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
                }
            } else if (op->kind == 3) {
                uint32_t total = op->u.conv.total;
                if (total == 0) continue;
                ENSURE_ENC();
                [enc setComputePipelineState:ctx.psoConv];
                [enc setBytes:&op->u.conv length:sizeof(YGConvDims) atIndex:1];
                MTLSize grid = MTLSizeMake(total, 1, 1);
                MTLSize tg = MTLSizeMake(total < 64 ? total : 64, 1, 1);
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            }
        }
        #undef ENSURE_ENC

        if (enc) [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -2;
        }
        return (*fault_ptr == 0) ? 0 : -3;
    }
}
