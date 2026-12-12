// This build links only Metal for GPU operations.
#include "../stage_commands.h"
static Stage *gpu;
static const char backend_name[] = "direct Metal";
uint32_t metal_pipeline(Stage *, const char *, const char *, const uint32_t *, const uint32_t *,
                        uint32_t, const uint32_t *, uint32_t);
void metal_flush_archive(Stage *);
static void validate_target(void) {
    const char *target = str(need(image,"target"));
    check(!strcmp(target, "metal-packed-9b") || !strcmp(target, "metal-packed-s5") || !strcmp(target, "metal-ir-v2"),
          "expected compiled packed Metal image");
}
static uint32_t *words(J *);
static uint32_t compile_shader(J *s) {
    J *t=need(s,"threads"), *w=need(s,"scratch"), *z=need(s,"sizes");
    check(count(t)==3 && count(w)<=31 && count(z)<=30,"invalid Metal pipeline metadata");
    uint32_t *threads=words(t), *scratch=words(w), *sizes=words(z);
    J *source = field(s, "source");
    if (!source) source = need(need(image, "metalSources"), str(need(s, "sourceFile")));
    uint32_t id=metal_pipeline(gpu,str(source),str(need(s,"entry")),threads,
                               scratch,(uint32_t)count(w),sizes,(uint32_t)count(z));
    free(threads); free(scratch); free(sizes);
    return id;
}
#include "packed_stage.inc"
static void probe(void) {
    const char *src="#include <metal_stdlib>\nkernel void probe(device uint *x [[buffer(0)]]) { *x=42u; }";
    uint32_t threads[]={1,1,1}, b=yg_buffer(gpu,4,140);
    uint32_t p=metal_pipeline(gpu,src,"probe",threads,NULL,0,NULL,0);
    uint32_t entry[]={b,0,4}, group=yg_bind(gpu,p,entry,1), cmd[]={0,group,1,1,1,0}, out=0;
    double unused;
    check(group && yg_execute(gpu,cmd,1,0,&unused) && yg_map(gpu,b,&out,4) && out==42,"Metal compute probe");
    printf("Standalone C direct Metal on %s: compute=%u\n",adapter_name,out);
}
