// Unified AMD ROCm/HIP implementation of Ygaraty's yg_gpu_* C ABI.
#include <hip/hip_runtime.h>
#include "gpu_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct YGGpuDevice {
    int device_id;
    hipStream_t stream;
    YGGpuDeviceInfo info;
};

struct YGGpuBuffer {
    void *host_ptr;
    void *dev_ptr;
    size_t size;
};

extern "C" {

YGGpuDevice *yg_gpu_open(void) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return NULL;
    YGGpuDevice *dev = (YGGpuDevice *)calloc(1, sizeof(YGGpuDevice));
    if (!dev) return NULL;
    dev->device_id = 0;
    if (hipSetDevice(dev->device_id) != hipSuccess) {
        free(dev);
        return NULL;
    }
    if (hipStreamCreate(&dev->stream) != hipSuccess) {
        free(dev);
        return NULL;
    }
    hipDeviceProp_t prop;
    memset(&prop, 0, sizeof(prop));
    hipGetDeviceProperties(&prop, dev->device_id);
    dev->info.backend = YG_BACKEND_HIP;
    snprintf(dev->info.device_name, sizeof(dev->info.device_name), "%s",
             prop.name[0] ? prop.name : "AMD ROCm GPU");
    dev->info.max_buffer_bytes = (uint64_t)prop.totalGlobalMem;
    dev->info.max_storage_binding_bytes = (uint64_t)prop.totalGlobalMem;
    dev->info.max_storage_buffers_per_stage = 32u;
    dev->info.max_shared_memory_bytes = (uint32_t)prop.sharedMemPerBlock;
    dev->info.max_workgroup_invocations = (uint32_t)prop.maxThreadsPerBlock;
    dev->info.supports_fp16 = 1u;
    dev->info.supports_bf16 = 1u;
    return dev;
}

void yg_gpu_close(YGGpuDevice *dev) {
    if (!dev) return;
    if (dev->stream) hipStreamDestroy(dev->stream);
    free(dev);
}

void yg_gpu_info(YGGpuDevice *dev, YGGpuDeviceInfo *out) {
    if (!dev || !out) return;
    *out = dev->info;
}

YGGpuBuffer *yg_gpu_alloc(YGGpuDevice *dev, size_t bytes, uint32_t usage) {
    if (!dev) return NULL;
    size_t alloc_bytes = bytes < 1024 ? 1024 : bytes;
    YGGpuBuffer *buf = (YGGpuBuffer *)calloc(1, sizeof(YGGpuBuffer));
    if (!buf) return NULL;
    if ((usage & YG_BUF_HOST_VISIBLE) || !(usage & YG_BUF_DEVICE_LOCAL)) {
        if (hipHostMalloc(&buf->host_ptr, alloc_bytes, 0) != hipSuccess) {
            free(buf);
            return NULL;
        }
    }
    if (hipMalloc(&buf->dev_ptr, alloc_bytes) != hipSuccess) {
        if (buf->host_ptr) hipHostFree(buf->host_ptr);
        free(buf);
        return NULL;
    }
    buf->size = alloc_bytes;
    return buf;
}

void yg_gpu_free(YGGpuDevice *dev, YGGpuBuffer *buf) {
    (void)dev;
    if (!buf) return;
    if (buf->dev_ptr) hipFree(buf->dev_ptr);
    if (buf->host_ptr) hipHostFree(buf->host_ptr);
    free(buf);
}

size_t yg_gpu_size(const YGGpuBuffer *buf) {
    return buf ? buf->size : 0;
}

void *yg_gpu_host_ptr(YGGpuBuffer *buf) {
    return buf ? buf->host_ptr : NULL;
}

int yg_gpu_upload(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                  const void *src, size_t bytes) {
    if (!dev || !buf || !buf->dev_ptr) return -1;
    if (bytes == 0) return 0;
    if (offset + bytes > buf->size) return -2;
    const void *host_src = src ? src : (buf->host_ptr ? (const uint8_t *)buf->host_ptr + offset : NULL);
    if (!host_src) return -3;
    if (buf->host_ptr && host_src != (const uint8_t *)buf->host_ptr + offset) {
        memcpy((uint8_t *)buf->host_ptr + offset, host_src, bytes);
        host_src = (const uint8_t *)buf->host_ptr + offset;
    }
    return hipMemcpyAsync(
        (uint8_t *)buf->dev_ptr + offset,
        host_src,
        bytes,
        hipMemcpyHostToDevice,
        dev->stream
    ) == hipSuccess ? 0 : -4;
}

int yg_gpu_download(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                    void *dst, size_t bytes) {
    if (!dev || !buf || !buf->dev_ptr) return -1;
    if (bytes == 0) return 0;
    if (offset + bytes > buf->size) return -2;
    void *host_dst = dst ? dst : (buf->host_ptr ? (uint8_t *)buf->host_ptr + offset : NULL);
    if (!host_dst) return -3;
    if (hipMemcpy(
            host_dst,
            (const uint8_t *)buf->dev_ptr + offset,
            bytes,
            hipMemcpyDeviceToHost
        ) != hipSuccess) {
        return -4;
    }
    if (buf->host_ptr && host_dst != (uint8_t *)buf->host_ptr + offset) {
        memcpy((uint8_t *)buf->host_ptr + offset, host_dst, bytes);
    }
    return 0;
}

int yg_gpu_sync(YGGpuDevice *dev) {
    if (!dev) return -1;
    return hipStreamSynchronize(dev->stream) == hipSuccess ? 0 : -1;
}

void *yg_gpu_native_device(YGGpuDevice *dev) {
    return dev ? (void *)&dev->device_id : NULL;
}

void *yg_gpu_native_queue(YGGpuDevice *dev) {
    return dev ? (void *)dev->stream : NULL;
}

void *yg_gpu_native_buffer(YGGpuBuffer *buf) {
    return buf ? buf->dev_ptr : NULL;
}

} // extern "C"
