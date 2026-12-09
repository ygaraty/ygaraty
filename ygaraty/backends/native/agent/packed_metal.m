#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../stage_commands.h"
#include <stdatomic.h>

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
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> last;
    NSMutableArray *buffers, *pipes, *groups, *freeBuffers;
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
        Context *c=[Context new];
        c->device=MTLCreateSystemDefaultDevice(); c->queue=[c->device newCommandQueue];
        if (!c->queue) return NULL;
        c->buffers=[NSMutableArray arrayWithObject:NSNull.null];
        c->pipes=[NSMutableArray arrayWithObject:NSNull.null];
        c->groups=[NSMutableArray arrayWithObject:NSNull.null];
        c->freeBuffers=[NSMutableArray array];
        return (Stage *)CFBridgingRetain(c);
    }
}
void yg_close(Stage *s) { if (s) { yg_wait(s); CFBridgingRelease(s); } }
void yg_name(Stage *s,char out[256]) { snprintf(out,256,"%s",ctx(s)->device.name.UTF8String); }
void yg_limits(Stage *s,uint64_t out[6]) {
    id<MTLDevice> d=ctx(s)->device;
    out[0]=out[1]=d.maxBufferLength; out[2]=Slots; out[3]=d.maxThreadgroupMemoryLength;
    out[4]=d.maxThreadsPerThreadgroup.width; out[5]=0;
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
        NSNumber *slot=c->freeBuffers.lastObject;
        if (slot) { uint32_t i=slot.unsignedIntValue; [c->freeBuffers removeLastObject]; c->buffers[i]=b; return i; }
        [c->buffers addObject:b]; return (uint32_t)c->buffers.count-1;
    }
}
void yg_release_buffer(Stage *s,uint32_t i) {
    @autoreleasepool {
        Context *c=ctx(s);
        if (buffer(c,i)) { c->buffers[i]=NSNull.null; [c->freeBuffers addObject:@(i)]; }
    }
}
int yg_wait(Stage *s) {
    Context *c=ctx(s); [c->last waitUntilCompleted];
    return !atomic_load(&c->failed) && (!c->last || c->last.status==MTLCommandBufferStatusCompleted);
}
int yg_map(Stage *s,uint32_t i,void *out,uint32_t bytes) {
    id<MTLBuffer> b=buffer(ctx(s),i);
    if (!b || bytes>b.length || !yg_wait(s)) return 0;
    memcpy(out,b.contents,bytes); return 1;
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
uint32_t metal_pipeline(Stage *s,const char *src,const char *name,const uint32_t *threads,
                        const uint32_t *scratch,uint32_t nw,const uint32_t *sizes,uint32_t nz) {
    @autoreleasepool {
        if (nw>31 || nz>Slots) return 0;
        Context *c=ctx(s); Pipe *p=[Pipe new]; NSError *err=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        opts.mathMode=MTLMathModeSafe;
        id<MTLLibrary> lib=[c->device newLibraryWithSource:@(src) options:opts error:&err];
        id<MTLFunction> fn=[lib newFunctionWithName:@(name)];
        p->state=fn ? [c->device newComputePipelineStateWithFunction:fn error:&err] : nil;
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
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc=nil;
        uint32_t push_buf[16] = {0};
        uint32_t push_words = 0;
        for (unsigned i=0;i<count;i++) {
            const uint32_t *w=commands+6*i;
            if (w[0]==YG_CMD_PUSH_4) {
                uint32_t off = w[1];
                if (off + 4 > 16) return 0;
                memcpy(push_buf + off, w + 2, 16);
                if (off + 4 > push_words) push_words = off + 4;
            } else if (w[0]==YG_CMD_DISPATCH || w[0]==YG_CMD_DISPATCH_INDIRECT) {
                if (!w[1] || w[1]>=c->groups.count) return 0;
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
                [enc endEncoding]; enc=nil;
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
        }
        [enc endEncoding]; commit(c,cmd);
        if (timed) { if (!yg_wait(s)) return 0; *ms=(cmd.GPUEndTime-cmd.GPUStartTime)*1000; }
        return 1;
    }
}
