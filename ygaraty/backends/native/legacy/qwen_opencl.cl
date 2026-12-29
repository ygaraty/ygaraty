// In-order queue. Weights are BF16; accumulation is FP32 and KV storage is FP16.
inline float bf(ushort w) { return as_float(((uint)w)<<16); }
inline float sigmoid(float x) { return 1.0f/(1.0f+exp(-x)); }
inline float reduce_sum(float v, local float *s) {
    uint i=get_local_id(0);
    s[i]=v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint n=get_local_size(0)/2;n;n/=2) {
        if(i<n) s[i]+=s[i+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sum=s[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return sum;
}

kernel void project(global const ushort *w, global const float *x, global float *out,
                    uint cols, uint xoff, uint outoff, uint residual) {
    uint row=get_group_id(0), lane=get_local_id(0);
    float4 acc=0;
    for(uint i=lane;i<cols/4;i+=64) {
        ushort4 raw=vload4(i,w+row*cols);
        acc+=as_float4(convert_uint4(raw)<<16)*vload4(i,x+xoff);
    }
    local float scratch[64];
    float sum=reduce_sum((acc.x+acc.y)+(acc.z+acc.w),scratch);
    if(!lane) out[outoff+row]=residual ? out[outoff+row]+sum : sum;
}

kernel void normalize(global const float *x, global const float *scale, global float *out,uint off) {
    uint lane=get_local_id(0); float sum=0;
    for(uint i=lane;i<1024;i+=128) sum+=x[off+i]*x[off+i];
    local float scratch[128];
    float factor=rsqrt(reduce_sum(sum,scratch)/1024+1e-6f);
    for(uint i=lane;i<1024;i+=128) out[i]=x[off+i]*factor*scale[i];
}
kernel void swiglu(global float *gate, global const float *up) {
    uint i=get_global_id(0); float v=gate[i]; gate[i]=v*sigmoid(v)*up[i];
}
kernel void convolution(global float *qkv,global const float *w,global float *h) {
    uint i=get_global_id(0);
    float now=qkv[i], sum=now*w[4*i+3];
    for(uint j=0;j<3;j++) sum+=h[6144*j+i]*w[4*i+j];
    h[i]=h[6144+i]; h[6144+i]=h[12288+i]; h[12288+i]=now;
    qkv[i]=sum*sigmoid(sum);
}
kernel void recurrence(global const float *qkv,global const float *z,global const float *alpha,
                       global const float *beta,global const float *a,global const float *bias,
                       global const float *scale,global float *memory,global float *mix) {
    uint head=get_group_id(0), col=get_local_id(0), idx=head*128+col;
    local float q[128],k[128],scratch[128];
    float qv=qkv[idx],kv=qkv[2048+idx];
    q[col]=qv*rsqrt(reduce_sum(qv*qv,scratch)+1e-6f)*rsqrt(128.0f);
    k[col]=kv*rsqrt(reduce_sum(kv*kv,scratch)+1e-6f);
    barrier(CLK_LOCAL_MEM_FENCE);
    float dt=alpha[head]+bias[head];
    float decay=exp(a[head]*(fmax(dt,0.0f)+log1p(exp(-fabs(dt)))));
    global float *column=memory+head*128*128+col;
    float pred=0;
    for(uint i=0;i<128;i++) pred+=column[i*128]*decay*k[i];
    float corr=sigmoid(beta[head])*(qkv[4096+idx]-pred), out=0;
    for(uint i=0;i<128;i++) {
        float v=column[i*128]*decay+k[i]*corr;
        column[i*128]=v; out+=v*q[i];
    }
    float rms=rsqrt(reduce_sum(out*out,scratch)/128+1e-6f);
    mix[idx]=out*rms*scale[col]*z[idx]*sigmoid(z[idx]);
}
kernel void append_kv(global float *query,global const float *key,global const float *val,
                      global const float *qs,global const float *ks,global half *keys,
                      global half *values,uint pos) {
    uint h=get_group_id(0), i=get_local_id(0);
    uint base=h<8 ? h*512 : (h-8)*256;
    float x=h<8 ? query[base+i] : key[base+i];
    local float scratch[256],vec[256];
    x*=rsqrt(reduce_sum(x*x,scratch)/256+1e-6f)*(h<8 ? qs[i] : ks[i]);
    vec[i]=x;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(i<64) {
        float angle=pos*pow(1e7f,-(float)(i%32)/32);
        x=x*cos(angle)+(i<32?-1:1)*vec[i^32]*sin(angle);
    }
    if(h<8) query[base+i]=x;
    else {
        vstore_half_rte(x,pos*512+base+i,keys);
        vstore_half_rte(val[base+i],pos*512+base+i,values);
    }
}
kernel void scores(global const float *query,global const half *keys,global float *score,uint n) {
    uint t=get_group_id(0)%n,h=get_group_id(0)/n,lane=get_local_id(0),base=t*512+(h/4)*256;
    float sum=0;
    for(uint i=lane;i<256;i+=64) sum+=query[h*512+i]*vload_half(base+i,keys);
    local float scratch[64]; sum=reduce_sum(sum,scratch)/16;
    if(!lane) score[h*n+t]=sum;
}
kernel void attend(global const float *query,global const half *values,global float *score,
                   global float *mix,uint n) {
    uint i=get_local_id(0),h=get_group_id(0);
    global float *s=score+h*n;
    local float scratch[256];
    float peak=-INFINITY;
    for(uint t=i;t<n;t+=256) peak=fmax(peak,s[t]);
    scratch[i]=peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint j=128;j;j/=2) {
        if(i<j) scratch[i]=fmax(scratch[i],scratch[i+j]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    peak=scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float mass=0;
    for(uint t=i;t<n;t+=256) {float v=exp(s[t]-peak);s[t]=v;mass+=v;}
    mass=reduce_sum(mass,scratch);
    barrier(CLK_GLOBAL_MEM_FENCE);
    float sum=0;
    for(uint t=0;t<n;t++) sum+=s[t]*vload_half(t*512+(h/4)*256+i,values);
    mix[h*256+i]=sum/mass*sigmoid(query[h*512+256+i]);
}
kernel void embed(global const ushort *table,global const uint *ids,global float *rows,
                  uint first,uint count) {
    uint i=get_global_id(0),token=ids[i/1024];
    if(token>=first && token-first<count) rows[i]=bf(table[(token-first)*1024+i%1024]);
}
