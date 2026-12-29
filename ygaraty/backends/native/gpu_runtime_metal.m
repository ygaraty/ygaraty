#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "gpu_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct YGGpuDevice {
    CFTypeRef deviceRef;
    CFTypeRef queueRef;
    YGGpuDeviceInfo info;
};

struct YGGpuBuffer {
    CFTypeRef bufferRef;
    size_t size;
};

YGGpuDevice *yg_gpu_open(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return NULL;
        YGGpuDevice *out = (YGGpuDevice *)calloc(1, sizeof(YGGpuDevice));
        if (!out) return NULL;
        out->deviceRef = CFBridgingRetain(dev);
        out->queueRef = CFBridgingRetain(queue);
        out->info.backend = YG_BACKEND_METAL;
        snprintf(out->info.device_name, sizeof(out->info.device_name), "%s",
                 dev.name.UTF8String ? dev.name.UTF8String : "Apple Metal GPU");
        out->info.max_buffer_bytes = (uint64_t)dev.maxBufferLength;
        out->info.max_storage_binding_bytes = (uint64_t)dev.maxBufferLength;
        out->info.max_storage_buffers_per_stage = 30u;
        out->info.max_shared_memory_bytes = (uint32_t)dev.maxThreadgroupMemoryLength;
        out->info.max_workgroup_invocations = (uint32_t)dev.maxThreadsPerThreadgroup.width;
        out->info.supports_fp16 = 1u;
        out->info.supports_bf16 = 0u;
        return out;
    }
}

void yg_gpu_close(YGGpuDevice *dev) {
    if (!dev) return;
    @autoreleasepool {
        if (dev->queueRef) CFBridgingRelease(dev->queueRef);
        if (dev->deviceRef) CFBridgingRelease(dev->deviceRef);
        free(dev);
    }
}

void yg_gpu_info(YGGpuDevice *dev, YGGpuDeviceInfo *out) {
    if (!dev || !out) return;
    *out = dev->info;
}

YGGpuBuffer *yg_gpu_alloc(YGGpuDevice *dev, size_t bytes, uint32_t usage) {
    if (!dev) return NULL;
    (void)usage;
    @autoreleasepool {
        size_t alloc_bytes = bytes < 16 ? 16 : bytes;
        id<MTLDevice> mtlDev = (__bridge id<MTLDevice>)dev->deviceRef;
        id<MTLBuffer> buf = [mtlDev newBufferWithLength:alloc_bytes
                                                options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        YGGpuBuffer *out = (YGGpuBuffer *)calloc(1, sizeof(YGGpuBuffer));
        if (!out) return NULL;
        out->bufferRef = CFBridgingRetain(buf);
        out->size = alloc_bytes;
        return out;
    }
}

void yg_gpu_free(YGGpuDevice *dev, YGGpuBuffer *buf) {
    (void)dev;
    if (!buf) return;
    @autoreleasepool {
        if (buf->bufferRef) CFBridgingRelease(buf->bufferRef);
        free(buf);
    }
}

size_t yg_gpu_size(const YGGpuBuffer *buf) {
    return buf ? buf->size : 0;
}

void *yg_gpu_host_ptr(YGGpuBuffer *buf) {
    if (!buf || !buf->bufferRef) return NULL;
    id<MTLBuffer> mtlBuf = (__bridge id<MTLBuffer>)buf->bufferRef;
    return [mtlBuf contents];
}

int yg_gpu_upload(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                  const void *src, size_t bytes) {
    (void)dev;
    if (!buf || !buf->bufferRef) return -1;
    if (bytes == 0) return 0;
    if (offset + bytes > buf->size) return -2;
    void *dst = yg_gpu_host_ptr(buf);
    if (!dst) return -3;
    if (src && (const uint8_t *)src != (const uint8_t *)dst + offset) {
        memcpy((uint8_t *)dst + offset, src, bytes);
    }
    return 0;
}

int yg_gpu_download(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                    void *dst, size_t bytes) {
    (void)dev;
    if (!buf || !buf->bufferRef) return -1;
    if (bytes == 0) return 0;
    if (offset + bytes > buf->size) return -2;
    void *src = yg_gpu_host_ptr(buf);
    if (!src) return -3;
    if (dst && (uint8_t *)dst != (uint8_t *)src + offset) {
        memcpy(dst, (const uint8_t *)src + offset, bytes);
    }
    return 0;
}

int yg_gpu_sync(YGGpuDevice *dev) {
    if (!dev || !dev->queueRef) return -1;
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)dev->queueRef;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}

void *yg_gpu_native_device(YGGpuDevice *dev) {
    return dev ? (void *)dev->deviceRef : NULL;
}

void *yg_gpu_native_queue(YGGpuDevice *dev) {
    return dev ? (void *)dev->queueRef : NULL;
}

void *yg_gpu_native_buffer(YGGpuBuffer *buf) {
    return buf ? (void *)buf->bufferRef : NULL;
}
