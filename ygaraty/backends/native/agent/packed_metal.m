#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../gpu_runtime.h"
#include "../stage_commands.h"
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>

enum { Slots = 30 };
@interface Pipe : NSObject {
@public
    id<MTLComputePipelineState> state;
    MTLSize threads;
    uint32_t scratch[31], scratchCount, sizes[Slots], sizeCount;
}
@end
@implementation Pipe
@end
@interface Group : NSObject {
@public
    Pipe *pipe;
    id<MTLBuffer> buffers[Slots];
    NSUInteger offsets[Slots];
    uint32_t lengths[Slots], count;
}
@end
@implementation Group
@end
@interface Context : NSObject {
@public
    YGGpuDevice *gpu;
    YGGpuDeviceInfo info;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> last;
    NSMutableArray *buffers, *pipes, *groups, *freeBuffers;
    NSMutableDictionary<NSString *, id<MTLLibrary>> *libraries;
    id<MTLBinaryArchive> archive;
    id<MTLResidencySet> residency;
    NSURL *archiveURL;
    BOOL archiveDirty, residencyDirty, splitCmds;
    atomic_bool failed;
}
@end
@implementation Context
@end
static Context *ctx(Stage *s) { return (__bridge Context *)(void *)s; }
static void commit(Context *c, id<MTLCommandBuffer> cmd) {
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError) {
            fprintf(stderr,"Metal command failed: %s\n",done.error.localizedDescription.UTF8String);
            atomic_store(&c->failed,true);
        }
    }];
    [cmd commit]; c->last=cmd;
}
Stage *yg_open(void) {
    @autoreleasepool {
        YGGpuDevice *gpu = yg_gpu_open();
        if (!gpu) return NULL;
        Context *c=[Context new];
        c->gpu = gpu;
        yg_gpu_info(gpu, &c->info);
        c->device=(__bridge id<MTLDevice>)yg_gpu_native_device(gpu);
        c->queue=(__bridge id<MTLCommandQueue>)yg_gpu_native_queue(gpu);
        if (!c->queue) { yg_gpu_close(gpu); return NULL; }
        c->buffers=[NSMutableArray arrayWithObject:NSNull.null];
        c->pipes=[NSMutableArray arrayWithObject:NSNull.null];
        c->groups=[NSMutableArray arrayWithObject:NSNull.null];
        c->freeBuffers=[NSMutableArray array];
        c->libraries=[NSMutableDictionary dictionary];
        const char *xdg=getenv("XDG_CACHE_HOME");
        NSString *base=xdg ? @(xdg) : [NSHomeDirectory() stringByAppendingPathComponent:@".cache"];
        NSString *dir=[base stringByAppendingPathComponent:@"ygaraty/native"];
        [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
        NSString *safeName=[[c->device.name componentsSeparatedByCharactersInSet:
                             [[NSCharacterSet alphanumericCharacterSet] invertedSet]] componentsJoinedByString:@"_"];
        c->archiveURL=[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:
                                              [NSString stringWithFormat:@"metal-pipelines-%@.bin",safeName]]];
        MTLBinaryArchiveDescriptor *ad=[MTLBinaryArchiveDescriptor new];
        if ([[NSFileManager defaultManager] fileExistsAtPath:c->archiveURL.path]) ad.url=c->archiveURL;
        NSError *aerr=nil;
        c->archive=[c->device newBinaryArchiveWithDescriptor:ad error:&aerr];
        if (!c->archive && ad.url) {
            ad.url=nil;
            c->archive=[c->device newBinaryArchiveWithDescriptor:ad error:nil];
        }
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rd=[MTLResidencySetDescriptor new];
            rd.initialCapacity=512;
            c->residency=[c->device newResidencySetWithDescriptor:rd error:nil];
            if (c->residency) [c->queue addResidencySet:c->residency];
        }
        return (Stage *)CFBridgingRetain(c);
    }
}
void yg_close(Stage *s) {
    if (s) {
        yg_wait(s);
        Context *c = ctx(s);
        YGGpuDevice *gpu = c->gpu;
        c->gpu = NULL;
        CFBridgingRelease(s);
        yg_gpu_close(gpu);
    }
}
void yg_name(Stage *s,char out[256]) { snprintf(out,256,"%s",ctx(s)->info.device_name); }
void yg_limits(Stage *s,uint64_t out[6]) {
    const YGGpuDeviceInfo *info = &ctx(s)->info;
    out[0]=info->max_buffer_bytes; out[1]=info->max_storage_binding_bytes;
    out[2]=info->max_storage_buffers_per_stage; out[3]=info->max_shared_memory_bytes;
    out[4]=info->max_workgroup_invocations; out[5]=0;
}
static id<MTLBuffer> buffer(Context *c,uint32_t index) {
    if (!index || index>=c->buffers.count || c->buffers[index]==NSNull.null) return nil;
    return c->buffers[index];
}
uint32_t yg_buffer(Stage *s,uint32_t size,uint32_t usage) {
    @autoreleasepool {
        (void)usage;
        Context *c=ctx(s);
        id<MTLBuffer> b=[c->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) return 0;
        c->residencyDirty=YES;
        NSNumber *slot=c->freeBuffers.lastObject;
        if (slot) { uint32_t i=slot.unsignedIntValue; [c->freeBuffers removeLastObject]; c->buffers[i]=b; return i; }
        [c->buffers addObject:b]; return (uint32_t)c->buffers.count-1;
    }
}
void yg_release_buffer(Stage *s,uint32_t i) {
    @autoreleasepool {
        Context *c=ctx(s);
        id<MTLBuffer> b=buffer(c,i);
        if (b) {
            if (@available(macOS 15.0, *)) {
                if (c->residency) { [c->residency removeAllocation:b]; c->residencyDirty=YES; }
            }
            c->buffers[i]=NSNull.null; [c->freeBuffers addObject:@(i)];
        }
    }
}
int yg_wait(Stage *s) {
    Context *c=ctx(s); [c->last waitUntilCompleted];
    return !atomic_load(&c->failed) && (!c->last || c->last.status==MTLCommandBufferStatusCompleted);
}
int yg_map(Stage *s,uint32_t i,void *out,uint32_t bytes) {
    // The C replay and contributor loops have no enclosing Objective-C pool.
    @autoreleasepool {
        id<MTLBuffer> b=buffer(ctx(s),i);
        if (!b || bytes>b.length || !yg_wait(s)) return 0;
        memcpy(out,b.contents,bytes); return 1;
    }
}
int yg_write(Stage *s,uint32_t i,uint32_t off,const void *data,uint32_t bytes) {
    @autoreleasepool {
        Context *c=ctx(s); id<MTLBuffer> b=buffer(c,i);
        if (!b || (uint64_t)off+bytes>b.length || atomic_load(&c->failed)) return 0;
        if (!c->last || c->last.status==MTLCommandBufferStatusCompleted) {
            memcpy((char *)b.contents+off,data,bytes); return 1;
        }
        // Order changes to the shared uniform pool after all earlier consumers.
        id<MTLBuffer> upload=[c->device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd=[c->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
        if (!upload || !blit) return 0;
        [blit copyFromBuffer:upload sourceOffset:0 toBuffer:b destinationOffset:off size:bytes];
        [blit endEncoding]; commit(c,cmd); return 1;
    }
}
void metal_flush_archive(Stage *s) {
    @autoreleasepool {
        Context *c=ctx(s);
        if (@available(macOS 15.0, *)) {
            if (c->residency && c->residencyDirty) {
                uint64_t total=0;
                for (id obj in c->buffers) {
                    if (obj!=NSNull.null) total+=((id<MTLBuffer>)obj).length;
                }
                uint64_t maxWS=c->device.recommendedMaxWorkingSetSize;
                uint64_t fullCap=(maxWS*92ULL)/100ULL;
                [c->queue removeResidencySet:c->residency];
                MTLResidencySetDescriptor *rd=[MTLResidencySetDescriptor new];
                rd.initialCapacity=512;
                c->residency=[c->device newResidencySetWithDescriptor:rd error:nil];
                if (c->residency) {
                    [c->queue addResidencySet:c->residency];
                    if (maxWS==0 || total<=fullCap) {
                        c->splitCmds=NO;
                        for (id obj in c->buffers) {
                            if (obj!=NSNull.null) [c->residency addAllocation:(id<MTLBuffer>)obj];
                        }
                    } else {
                        // Near-ceiling model (e.g. 17.5 GiB on 24 GiB Mac where GUI apps hold
                        // ~1.6 GiB of IOGPU wired budget): wire ~75% uniformly across layers in
                        // MTLResidencySet (avoiding first-token IOMMU page-fault stalls), mlock
                        // the remaining ~25% in physical DRAM, and split command buffers 4 ways.
                        c->splitCmds=YES;
                        uint64_t subCap=(maxWS*75ULL)/100ULL, wired=0, idx=0;
                        for (id obj in c->buffers) {
                            if (obj==NSNull.null) continue;
                            id<MTLBuffer> b=(id<MTLBuffer>)obj;
                            idx++;
                            if ((idx%4)!=0 && wired+b.length<=subCap) {
                                [c->residency addAllocation:b];
                                wired+=b.length;
                            } else if (b.contents && b.length>0) {
                                (void)mlock(b.contents, b.length);
                            }
                        }
                    }
                    [c->residency commit];
                    [c->residency requestResidency];
                }
                c->residencyDirty=NO;
            }
        }
        if (!c->archive || !c->archiveDirty || !c->archiveURL) return;
        NSString *tmpPath=[NSString stringWithFormat:@"%@.%d.tmp",c->archiveURL.path,getpid()];
        NSURL *tmpURL=[NSURL fileURLWithPath:tmpPath];
        if ([c->archive serializeToURL:tmpURL error:nil]) {
            [[NSFileManager defaultManager] replaceItemAtURL:c->archiveURL withItemAtURL:tmpURL
                                              backupItemName:nil options:0 resultingItemURL:nil error:nil];
        } else {
            [[NSFileManager defaultManager] removeItemAtURL:tmpURL error:nil];
        }
        c->archiveDirty=NO;
    }
}
uint32_t metal_pipeline(Stage *s,const char *src,const char *name,const uint32_t *threads,
                        const uint32_t *scratch,uint32_t nw,const uint32_t *sizes,uint32_t nz) {
    @autoreleasepool {
        if (nw>31 || nz>Slots) return 0;
        Context *c=ctx(s); Pipe *p=[Pipe new]; NSError *err=nil;
        NSString *srcKey=@(src);
        id<MTLLibrary> lib=c->libraries[srcKey];
        if (!lib) {
            MTLCompileOptions *opts=[MTLCompileOptions new];
            opts.mathMode=MTLMathModeFast;
            lib=[c->device newLibraryWithSource:srcKey options:opts error:&err];
            if (lib) c->libraries[srcKey]=lib;
        }
        id<MTLFunction> fn=lib ? [lib newFunctionWithName:@(name)] : nil;
        if (fn) {
            MTLComputePipelineDescriptor *pd=[MTLComputePipelineDescriptor new];
            pd.computeFunction=fn;
            if (c->archive) pd.binaryArchives=@[c->archive];
            p->state=[c->device newComputePipelineStateWithDescriptor:pd
                                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                           reflection:nil error:nil];
            if (!p->state) {
                pd.binaryArchives=nil;
                p->state=[c->device newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
                                                               reflection:nil error:&err];
                if (p->state && c->archive) {
                    if ([c->archive addComputePipelineFunctionsWithDescriptor:pd error:nil])
                        c->archiveDirty=YES;
                }
            }
        }
        if (!p->state) { fprintf(stderr,"Metal pipeline %s: %s\n",name,err.localizedDescription.UTF8String ?: "missing function"); return 0; }
        if (!(threads[0] && threads[1] && threads[2]) ||
            (uint64_t)threads[0]*threads[1]*threads[2]>p->state.maxTotalThreadsPerThreadgroup) return 0;
        p->threads=MTLSizeMake(threads[0],threads[1],threads[2]); p->scratchCount=nw; p->sizeCount=nz;
        if (nw) memcpy(p->scratch,scratch,nw*4);
        if (nz) memcpy(p->sizes,sizes,nz*4);
        [c->pipes addObject:p]; return (uint32_t)c->pipes.count-1;
    }
}
uint32_t yg_bind(Stage *s,uint32_t pipeline,const uint32_t *triples,uint32_t count) {
    @autoreleasepool {
        Context *c=ctx(s); Group *g=[Group new];
        if (!pipeline || pipeline>=c->pipes.count || count>Slots) return 0;
        g->pipe=c->pipes[pipeline]; g->count=count;
        for (unsigned i=0;i<count;i++) {
            const uint32_t *t=triples+3*i; id<MTLBuffer> b=buffer(c,t[0]);
            if (!b || (uint64_t)t[1]+t[2]>b.length) return 0;
            g->buffers[i]=b; g->offsets[i]=t[1]; g->lengths[i]=t[2];
        }
        for (unsigned i=0;i<g->pipe->sizeCount;i++) if (g->pipe->sizes[i]>=count) return 0;
        [c->groups addObject:g]; return (uint32_t)c->groups.count-1;
    }
}
int yg_execute(Stage *s,const uint32_t *commands,uint32_t count,int timed,double *ms) {
    @autoreleasepool {
        Context *c=ctx(s);
        if (atomic_load(&c->failed)) return 0;
        id<MTLCommandBuffer> cmd=[c->queue commandBuffer];
        id<MTLCommandBuffer> prevCmds[4]={nil,nil,nil,nil};
        unsigned nPrev=0;
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc=nil;
        id<MTLBlitCommandEncoder> blit=nil;
        uint32_t push_buf[16] = {0};
        uint32_t push_words = 0;
        unsigned nextSplit = (c->splitCmds && count>160) ? (count/4) : UINT_MAX;
        for (unsigned i=0;i<count;i++) {
            if (nPrev<3 && push_words==0 && i>=nextSplit) {
                if (enc) { [enc endEncoding]; enc=nil; }
                if (blit) { [blit endEncoding]; blit=nil; }
                commit(c,cmd); prevCmds[nPrev++]=cmd;
                cmd=[c->queue commandBuffer];
                if (!cmd) return 0;
                nextSplit=((nPrev+1)*count)/4;
            }
            const uint32_t *w=commands+6*i;
            if (w[0]==YG_CMD_PUSH_4) {
                uint32_t off = w[1];
                if (off + 4 > 16) return 0;
                memcpy(push_buf + off, w + 2, 16);
                if (off + 4 > push_words) push_words = off + 4;
            } else if (w[0]==YG_CMD_DISPATCH || w[0]==YG_CMD_DISPATCH_INDIRECT) {
                if (!w[1] || w[1]>=c->groups.count) return 0;
                if (blit) { [blit endEncoding]; blit=nil; }
                Group *g=c->groups[w[1]]; Pipe *p=g->pipe;
                if (!enc) enc=[cmd computeCommandEncoder];
                if (!enc) return 0;
                [enc setComputePipelineState:p->state];
                [enc setBuffers:g->buffers offsets:g->offsets withRange:NSMakeRange(0,g->count)];
                uint32_t lengths[Slots];
                for (unsigned j=0;j<p->sizeCount;j++) lengths[j]=g->lengths[p->sizes[j]];
                if (p->sizeCount) [enc setBytes:lengths length:p->sizeCount*4 atIndex:Slots];
                if (push_words) {
                    uint32_t push_slot = (g->count < Slots) ? g->count : (Slots - 1);
                    [enc setBytes:push_buf length:push_words*4 atIndex:push_slot];
                    push_words = 0;
                }
                for (unsigned j=0;j<p->scratchCount;j++) [enc setThreadgroupMemoryLength:(p->scratch[j]+15u)&~15u atIndex:j];
                if (w[0]==YG_CMD_DISPATCH) {
                    [enc dispatchThreadgroups:MTLSizeMake(w[2],w[3],w[4]) threadsPerThreadgroup:p->threads];
                } else {
                    id<MTLBuffer> args=buffer(c,w[2]);
                    if (!args || (uint64_t)w[3]+12>args.length) return 0;
                    [enc dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:w[3] threadsPerThreadgroup:p->threads];
                }
            } else {
                if (enc) { [enc endEncoding]; enc=nil; }
                id<MTLBuffer> from=buffer(c,w[1]);
                if (!blit) blit=[cmd blitCommandEncoder];
                if (!from || !blit) return 0;
                if (w[0]==1) {
                    id<MTLBuffer> dst=buffer(c,w[2]);
                    if (!dst || (uint64_t)w[3]+w[5]>from.length || (uint64_t)w[4]+w[5]>dst.length) return 0;
                    [blit copyFromBuffer:from sourceOffset:w[3] toBuffer:dst destinationOffset:w[4] size:w[5]];
                } else if (w[0]==2 && (uint64_t)w[2]+w[3]<=from.length) {
                    [blit fillBuffer:from range:NSMakeRange(w[2],w[3]) value:0];
                } else return 0;
            }
        }
        if (enc) [enc endEncoding];
        if (blit) [blit endEncoding];
        commit(c,cmd);
        if (timed) {
            if (!yg_wait(s)) return 0;
            double dt=(cmd.GPUEndTime-cmd.GPUStartTime)*1000.0;
            for (unsigned k=0;k<nPrev;k++) dt+=(prevCmds[k].GPUEndTime-prevCmds[k].GPUStartTime)*1000.0;
            *ms=dt;
        }
        return 1;
    }
}
int yg_execute_profiled(Stage *s,const uint32_t *commands,uint32_t count,
                        double *out_ms,uint32_t max_dispatches,uint32_t *out_dispatches) {
    @autoreleasepool {
        Context *c=ctx(s);
        if (atomic_load(&c->failed)) return 0;
        uint32_t push_buf[16] = {0};
        uint32_t push_words = 0;
        uint32_t recorded = 0;
        id<MTLCommandBuffer> batch[32];
        uint32_t batch_idx[32];
        unsigned nBatch = 0;
        for (unsigned i=0;i<count;i++) {
            const uint32_t *w=commands+6*i;
            if (w[0]==YG_CMD_PUSH_4) {
                uint32_t off = w[1];
                if (off + 4 > 16) return 0;
                memcpy(push_buf + off, w + 2, 16);
                if (off + 4 > push_words) push_words = off + 4;
                continue;
            }
            id<MTLCommandBuffer> cmd=[c->queue commandBuffer];
            if (!cmd) return 0;
            if (w[0]==YG_CMD_DISPATCH || w[0]==YG_CMD_DISPATCH_INDIRECT) {
                if (!w[1] || w[1]>=c->groups.count) return 0;
                Group *g=c->groups[w[1]]; Pipe *p=g->pipe;
                id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
                if (!enc) return 0;
                [enc setComputePipelineState:p->state];
                [enc setBuffers:g->buffers offsets:g->offsets withRange:NSMakeRange(0,g->count)];
                uint32_t lengths[Slots];
                for (unsigned j=0;j<p->sizeCount;j++) lengths[j]=g->lengths[p->sizes[j]];
                if (p->sizeCount) [enc setBytes:lengths length:p->sizeCount*4 atIndex:Slots];
                if (push_words) {
                    uint32_t push_slot = (g->count < Slots) ? g->count : (Slots - 1);
                    [enc setBytes:push_buf length:push_words*4 atIndex:push_slot];
                    push_words = 0;
                }
                for (unsigned j=0;j<p->scratchCount;j++) [enc setThreadgroupMemoryLength:(p->scratch[j]+15u)&~15u atIndex:j];
                if (w[0]==YG_CMD_DISPATCH) {
                    [enc dispatchThreadgroups:MTLSizeMake(w[2],w[3],w[4]) threadsPerThreadgroup:p->threads];
                } else {
                    id<MTLBuffer> args=buffer(c,w[2]);
                    if (!args || (uint64_t)w[3]+12>args.length) return 0;
                    [enc dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:w[3] threadsPerThreadgroup:p->threads];
                }
                [enc endEncoding];
            } else {
                id<MTLBuffer> from=buffer(c,w[1]);
                id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
                if (!from || !blit) return 0;
                if (w[0]==1) {
                    id<MTLBuffer> dst=buffer(c,w[2]);
                    if (!dst || (uint64_t)w[3]+w[5]>from.length || (uint64_t)w[4]+w[5]>dst.length) return 0;
                    [blit copyFromBuffer:from sourceOffset:w[3] toBuffer:dst destinationOffset:w[4] size:w[5]];
                } else if (w[0]==2 && (uint64_t)w[2]+w[3]<=from.length) {
                    [blit fillBuffer:from range:NSMakeRange(w[2],w[3]) value:0];
                } else return 0;
                [blit endEncoding];
            }
            commit(c, cmd);
            batch[nBatch] = cmd;
            batch_idx[nBatch] = recorded++;
            nBatch++;
            if (nBatch == 32) {
                [batch[nBatch - 1] waitUntilCompleted];
                if (atomic_load(&c->failed)) return 0;
                for (unsigned k=0;k<nBatch;k++) {
                    if (out_ms && batch_idx[k] < max_dispatches) {
                        out_ms[batch_idx[k]] = (batch[k].GPUEndTime - batch[k].GPUStartTime) * 1000.0;
                    }
                    batch[k] = nil;
                }
                nBatch = 0;
            }
        }
        if (nBatch > 0) {
            [batch[nBatch - 1] waitUntilCompleted];
            if (atomic_load(&c->failed)) return 0;
            for (unsigned k=0;k<nBatch;k++) {
                if (out_ms && batch_idx[k] < max_dispatches) {
                    out_ms[batch_idx[k]] = (batch[k].GPUEndTime - batch[k].GPUStartTime) * 1000.0;
                }
                batch[k] = nil;
            }
        }
        if (out_dispatches) *out_dispatches = recorded;
        return 1;
    }
}
