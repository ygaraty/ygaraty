// Direct Metal backend for the complete, single-slot Qwen3.5-0.8B stage.
#include <stdbool.h>
bool metal_device_open(char *, size_t);
void metal_limits(uint64_t *);
uint64_t metal_allocated(void);
bool metal_test(const float *, const float *, uint32_t, uint32_t, uint32_t, void *, float *);
void *model_stage_open(const char *, unsigned, unsigned, char *, size_t);
bool model_stage_upload(void *, int, const void *, size_t);
bool model_stage_run(void *, void *const *, const void *, unsigned, bool, float *, double *);
bool model_stage_token(void *, void *const *, const void *, unsigned, bool, uint32_t *, double *);
void model_stage_close(void *);
void *attention_open(const char *, unsigned, char *, size_t);
void *delta_open(const char *, char *, size_t);
bool attention_weight(void *, unsigned, const void *, size_t);
bool delta_weight(void *, unsigned, const void *, size_t);
void attention_reset(void *), delta_reset(void *), attention_close(void *), delta_close(void *);

enum { layers = 24, vocab = 248320 };
static const int async_feedback = 0;
static const char feedback_counter[] = "host_steps";
static bool gpu_argmax;
static const char *feedback_detail(void) { return gpu_argmax ? ", argmax=gpu" : ", argmax=host"; }
static const char backend_name[] = "direct Metal";
static void *model, *blocks[layers];
static float logits[vocab];
static uint32_t greedy;
static void open_device(void) { check(metal_device_open(adapter_name,sizeof(adapter_name)), "Metal probe failed"); }
static void device_limits(uint64_t caps[6]) { metal_limits(caps); }
static void close_device(void) { }
static uint32_t chunk_limit(void) { return number(image,"max_tokens"); }
static void prepare_backend(void) {
    const char *mode=getenv("YGARATY_METAL_ARGMAX");
    check(!mode || !strcmp(mode,"host") || !strcmp(mode,"gpu"), "expected host or gpu argmax");
    const bool supported=json_object_get_boolean(field(image,"gpu_argmax"));
    gpu_argmax=mode ? !strcmp(mode,"gpu") : supported;
    check(!gpu_argmax || supported,"prepare a new Metal image for GPU argmax");
    check(!strcmp(str(need(image,"target")), "metal-qwen35-08b") && !field(image,"range") &&
          number(image,"vocab")==vocab && chunk_limit()>0 && chunk_limit()<=64 &&
          number(image,"capacity")>0 && number(image,"capacity")<=4096, "unsupported direct Metal image");
}
static void probe(void) {
    float w=6, x=7, y=0;
    check(metal_test(&w,&x,1,1,1,NULL,&y) && y==42,"Metal compute probe");
    printf("Standalone C direct Metal on %s: compute=%.0f\n",adapter_name,y);
}
static void selftest(void) {
    J *tests=need(image,"cases");
    for (size_t i=0;i<count(tests);i++) {
        J *t=item(tests,i), *shape=need(t,"shape");
        uint32_t rows=num(item(shape,0)), cols=num(item(shape,1)), tokens=number(t,"tokens");
        check(rows && rows<=4096 && cols && cols<=4096 && tokens && tokens<=64 &&
              !strcmp(str(need(t,"kind")),"F32") && number(t,"row_bytes")==cols*4,"unsupported admission geometry");
        size_t wb=(size_t)rows*cols*4, xb=(size_t)tokens*cols*4, n=(size_t)rows*tokens;
        Reply w=fetch(str(need(t,"file")),wb), x=fetch(str(need(t,"x")),xb);
        check(w.n==wb && x.n==xb,"admission tensor length");
        float *out=array(n,sizeof(float));
        check(metal_test((float *)w.data,(float *)x.data,rows,cols,tokens,NULL,out),"Metal admission matmul");
        char key[32];
        snprintf(key,sizeof(key),"y%zu",i);
        blob(key,out,n*4);
        free(out); release(&x); release(&w);
    }
    Reply r=fetch(str(need(image,"f16")),1u<<20);
    check(r.n && r.n%4==0,"invalid half fixture");
    size_t n=r.n/4;
    _Float16 *half=array(n,2);
    float *back=array(n,4);
    check(metal_test(NULL,(float *)r.data,1,1,(uint32_t)n,half,back),"Metal half conversion");
    blob("bits",half,n*2); blob("back",back,n*4);
    for (size_t i=0;i<n;i++) { half[i]=(_Float16)((float *)r.data)[i]; back[i]=(float)half[i]; }
    blob("wire",half,n*2); blob("unwire",back,n*4);
    free(back); free(half); release(&r);
}
static void load_stage(void) {
    char error[2048]={0};
    uint32_t cap=number(image,"capacity");
    J *uploads=need(image,"uploads"), *files=need(image,"files");
    uint64_t weights=0;
    for (size_t i=0;i<count(uploads);i++) {
        J *u=item(uploads,i);
        weights+=number(need(files,str(item(u,0))),"length")/(json_object_get_boolean(item(u,3)) ? 2 : 1);
    }
    check(weights<=budget,"stage weights exceed memory budget");
    model=model_stage_open(str(need(image,"model")),0,layers,error,sizeof(error));
    check(model!=NULL,error);
    for (unsigned i=0;i<layers;i++) {
        blocks[i]=i%4==3 ? attention_open(str(need(image,"attention")),cap,error,sizeof(error))
                         : delta_open(str(need(image,"delta")),error,sizeof(error));
        check(blocks[i]!=NULL,error);
        check(metal_allocated()<=budget,"stage allocations exceed budget");
    }
    for (size_t i=0;i<count(uploads);i++) {
        if (stopping) exit(0);
        heartbeat();
        J *u=item(uploads,i);
        const char *name=str(item(u,0));
        J *spec=need(files,name);
        size_t bytes=number(spec,"length");
        Reply r=fetch(name,bytes);
        check(r.n==bytes,"tensor length");
        digest(&r,str(need(spec,"sha256")));
        downloaded+=bytes;
        if (json_object_get_boolean(item(u,3))) {
            check(bytes%4==0,"unaligned F32 matrix");
            for (size_t j=0;j<bytes/4;j++) {
                uint32_t word;
                memcpy(&word,r.data+j*4,4);
                check(!(word&65535) && isfinite(((float *)r.data)[j]),"matrix is not exactly BF16");
                uint16_t high=(uint16_t)(word>>16);
                memcpy(r.data+j*2,&high,2);
            }
            bytes/=2;
        }
        unsigned layer=num(item(u,1)), slot=num(item(u,2));
        check(layer<=layers+1,"invalid upload destination");
        bool ok=layer>=layers ? model_stage_upload(model,layer==layers ? (int)slot : -1,r.data,bytes)
               : layer%4==3 ? attention_weight(blocks[layer],slot,r.data,bytes)
                            : delta_weight(blocks[layer],slot,r.data,bytes);
        check(ok,"Metal weight upload");
        release(&r);
        allocated=metal_allocated();
        check(allocated<=budget,"Metal allocations exceed budget");
    }
}
static void reset_state(void) {
    for (unsigned i=0;i<layers;i++) {
        if (i%4==3) attention_reset(blocks[i]); else delta_reset(blocks[i]);
    }
    position=0;
}
static void submit_step(const uint32_t *ids, uint32_t n, int emit) {
    uint32_t cap=number(image,"capacity");
    check(n && n<=chunk_limit() && position<=cap && n<=cap-position,"context exhausted");
    if (!ids) { check(n==1,"invalid token feedback"); ids=&greedy; }
    for (uint32_t i=0;i<n;i++) check(ids[i]<vocab,"invalid input token");
    double ms;
    if (gpu_argmax) {
        check(model_stage_token(model,blocks,ids,n,emit,&greedy,&ms),"Metal greedy inference failed");
        check(!emit || greedy<vocab,"invalid GPU token");
        position+=n;
        return;
    }
    check(model_stage_run(model,blocks,ids,n,emit,logits,&ms),"Metal inference failed");
    if (emit) {
        greedy=0;
        for (unsigned i=1;i<vocab;i++) if (logits[i]>logits[greedy]) greedy=i;
    }
    position+=n;
}
static uint32_t read_token(void) { return greedy; }
static void *hidden_output(uint32_t n) { (void)n; die("whole-model Metal stage"); return NULL; }
static void hidden_step(const void *p,uint32_t b,uint32_t n,int emit) { (void)p;(void)b;(void)n;(void)emit;die("whole-model Metal stage"); }
static void close_stage(void) {
    for (unsigned i=0;i<layers;i++) {
        if (i%4==3) attention_close(blocks[i]); else delta_close(blocks[i]);
    }
    model_stage_close(model);
}
