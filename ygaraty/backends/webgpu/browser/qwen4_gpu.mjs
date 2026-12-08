// Experimental Qwen4 text-only token stage. QSA is exact only within its budget.
// Shared Ygaraty packed kernels execute projections, DeltaNet and attention.
// PLE lookup is a host callback: the n-gram table must never be uploaded whole.
import { gateStride, qwenGeometry } from "./qwen35_gpu.mjs";
import { isPackedKind, wgslMemo } from "./webgpu_kernels.mjs";
import { ExpertCache } from "./qwen4_cache.mjs";
import { Q8_KV_ROW_BYTES, encodeDenseAttentionQ8, encodeKvStoreQ8, encodeQsaPoolUpdate, encodeQsaSparseAttention, } from "./qwen4_qsa.mjs";
const PREFIX_COPY = `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < arrayLength(&src)) { dst[id.x] = src[id.x]; }
}`;
// Each group of 256 GGUF values takes 68 words before and after packing.
// Adjacent GPU lanes read contiguous int8 words and share one fp16 scale pair.
function packRecurrentQ8(bytes) {
    if (bytes.length % 272)
        throw Error("Incomplete recurrent Q8 group");
    const source = new Uint32Array(bytes.byteOffset % 4 ? bytes.slice().buffer : bytes.buffer, bytes.byteOffset % 4 ? 0 : bytes.byteOffset, bytes.length / 4);
    const packed = new Uint32Array(source.length);
    for (let base = 0; base < source.length; base += 68) {
        for (let pair = 0; pair < 4; pair++) {
            const start = base + 17 * pair, lane = base + 8 * pair;
            packed[base + 64 + pair] = (source[start] & 65535) | (source[start + 8] & 0xffff0000);
            for (let k = 0; k < 8; k++) {
                packed[lane + k] = (source[start + k] >>> 16) | (source[start + k + 1] << 16);
                packed[lane + 32 + k] = source[start + 9 + k];
            }
        }
    }
    return packed;
}
const recurrentQ8Shader = wgslMemo((tokens, cols, conv, value) => {
    const tile = Math.min(tokens, 4);
    const lanes = Array.from({ length: tile }, (_, t) => t);
    return /* wgsl */ `
@group(0) @binding(0) var<storage,read> weights:array<u32>;
@group(0) @binding(1) var<storage,read> input:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> qkv:array<f32>;
@group(0) @binding(3) var<storage,read_write> z:array<f32>;
var<workgroup> partial:array<vec4<f32>,${128 * tile}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_index) id:u32) {
  let baseToken=wg.y*${tile}u;
  let row=wg.x*4u+id/32u; let lane=id%32u; let pair=lane/8u;
  ${lanes.map(t => `var acc${t}=vec4<f32>(0.0);`).join("\n")}
  for(var group=0u;group<${cols / 256}u;group++){
    let base=(row*${cols / 256}u+group)*68u;
    let scales=unpack2x16float(weights[base+64u+pair]);
    let lo=scales.x*vec4<f32>(unpack4xI8(weights[base+lane]));
    let hi=scales.y*vec4<f32>(unpack4xI8(weights[base+32u+lane]));
    let col=group*64u+pair*16u+lane%8u;
    ${lanes.map(t => `acc${t}+=lo*input[(baseToken+${t}u)*${cols / 4}u+col]+hi*input[(baseToken+${t}u)*${cols / 4}u+col+8u];`).join("\n")}
  }
  ${lanes.map(t => `partial[id+${t * 128}u]=acc${t};`).join("\n")}
  workgroupBarrier();
  for(var stride=16u;stride>0u;stride>>=1u){
    if(lane<stride){
      ${lanes.map(t => `partial[id+${t * 128}u]+=partial[id+${t * 128}u+stride];`).join("\n")}
    }
    workgroupBarrier();
  }
  if(lane==0u){
    ${lanes.map(t => `let v${t}=dot(partial[id+${t * 128}u],vec4<f32>(1.0));
    if(baseToken+${t}u<${tokens}u){
      if(row<${conv}u){qkv[(baseToken+${t}u)*${conv}u+row]=v${t};}
      else{z[(baseToken+${t}u)*${value}u+(row-${conv}u)]=v${t};}}`).join("\n")}
  }
}`;
});
const ELEMENT = /* wgsl */ `
struct P { n:u32, width:u32, streams:u32, mode:u32, scale:f32, pad:vec3<f32> };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
fn sig(x:f32)->f32{return 1.0/(1.0+exp(-x));}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=p.n){return;}
 if(p.mode==0u){let x=a[i]*p.scale;y[i]=x*sig(x);}
 if(p.mode==1u){var sum=0.0;for(var h=0u;h<p.streams;h++){let j=h*p.width+i;sum+=a[j]*sig(b[j]);}y[i]=sum/f32(p.streams);}
 if(p.mode==2u){y[i]+=a[i%p.width]*(2.0*sig(b[i/p.width]*p.scale));}
 if(p.mode==3u){y[i]=a[i]*sig(b[i]);}
 if(p.mode==4u){y[i]+=a[i]*p.scale;}
 if(p.mode==5u){y[i]=a[i%p.width];}
 if(p.mode==6u){y[i]+=a[i]*sig(b[0]);}
 if(p.mode==8u){let stream=i/p.width; let t=stream/p.streams;
   y[i]+=a[t*p.width+i%p.width]*(2.0*sig(b[t*64u+stream%p.streams]*p.scale));}
 if(p.mode==7u){y[i]+=a[i]*sig(b[i/p.width]);}
}`;
// Four rows per workgroup, with the same 64-lane dot and reduction order as
// the generic F32 projection. GGUF BF16 occupies two bytes per coefficient.
const MIXER_DOT = /* wgsl */ `
struct Shape { hidden:u32, rank:u32 };
@group(0) @binding(0) var<storage,read> weights:array<u32>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(4) var<uniform> shape:Shape;
var<workgroup> partial:array<f32,256>;
fn dotRow(row:u32, cols:u32, lane:u32, band:u32) {
  var acc=0.0;
  for(var col=lane; col<cols; col+=64u){
    let idx=row*cols+col;
    let packed=weights[idx>>1u];
    let bits=select(packed<<16u,packed & 0xffff0000u,(idx & 1u)!=0u);
    acc+=bitcast<f32>(bits)*x[col];
  }
  let slot=band*64u+lane;
  partial[slot]=acc;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride>>=1u){
    if(lane<stride){partial[slot]+=partial[slot+stride];}
    workgroupBarrier();
  }
}
fn sigmoid(v:f32)->f32 {return 1.0/(1.0+exp(-v));}
`;
const MIXER_DOWN = MIXER_DOT + /* wgsl */ `
@group(0) @binding(3) var<storage,read_write> injection:array<f32>;
@compute @workgroup_size(64,4)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_id) li:vec3<u32>){
  let row=wg.x*4u+li.y;
  dotRow(row,shape.hidden*4u,li.x,li.y);
  if(li.x==0u){
    let v=partial[li.y*64u];
    if(row<shape.rank){let z=v*0.25;output[row]=z*sigmoid(z);}
    else {injection[row-shape.rank]=v;}
  }
}`;
const MIXER_UP = MIXER_DOT + /* wgsl */ `
@group(0) @binding(3) var<storage,read> normalized:array<f32>;
@compute @workgroup_size(64,4)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_id) li:vec3<u32>){
  dotRow(li.y*shape.hidden+wg.x,shape.rank,li.x,li.y);
  if(li.x==0u && li.y==0u){
    var sum=0.0;
    for(var h=0u;h<4u;h++){
      sum+=normalized[h*shape.hidden+wg.x]*sigmoid(partial[h*64u]);
    }
    output[wg.x]=sum/4.0;
  }
}`;
// Four independent token accumulators share each BF16 weight load. Lane
// assignment and the reduction tree match the scalar mixer exactly.
const MIXER_FOUR_DOT = /* wgsl */ `
struct Shape { hidden:u32, rank:u32 };
@group(0) @binding(0) var<storage,read> weights:array<u32>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(4) var<uniform> shape:Shape;
var<workgroup> partial:array<vec4<f32>,256>;
fn dotFour(row:u32, cols:u32, lane:u32, band:u32, first:u32) {
  var acc=vec4<f32>(0.0);
  for(var col=lane; col<cols; col+=64u){
    let idx=row*cols+col;
    let packed=weights[idx>>1u];
    let bits=select(packed<<16u,packed & 0xffff0000u,(idx & 1u)!=0u);
    let inputs=vec4<f32>(x[first*cols+col],x[(first+1u)*cols+col],x[(first+2u)*cols+col],x[(first+3u)*cols+col]);
    acc+=bitcast<f32>(bits)*inputs;
  }
  let slot=band*64u+lane;
  partial[slot]=acc;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride>>=1u){
    if(lane<stride){partial[slot]+=partial[slot+stride];}
    workgroupBarrier();
  }
}
fn sigmoid(v:f32)->f32 {return 1.0/(1.0+exp(-v));}
`;
const MIXER_FOUR_DOWN = MIXER_FOUR_DOT + /* wgsl */ `
@group(0) @binding(3) var<storage,read_write> injection:array<f32>;
@compute @workgroup_size(64,4)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_id) li:vec3<u32>){
  let row=wg.x*4u+li.y;
  dotFour(row,shape.hidden*4u,li.x,li.y,wg.y*4u);
  if(li.x<4u){
    let t=wg.y*4u+li.x; let v=partial[li.y*64u][li.x];
    if(row<shape.rank){let z=v*0.25;output[t*shape.rank+row]=z*sigmoid(z);}
    else {injection[t*64u+row-shape.rank]=v;}
  }
}`;
const MIXER_FOUR_UP = MIXER_FOUR_DOT + /* wgsl */ `
@group(0) @binding(3) var<storage,read> normalized:array<f32>;
@compute @workgroup_size(64,4)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_id) li:vec3<u32>){
  dotFour(li.y*shape.hidden+wg.x,shape.rank,li.x,li.y,wg.y*4u);
  if(li.x<4u && li.y==0u){
    let t=wg.y*4u+li.x; var sum=0.0;
    for(var h=0u;h<4u;h++){
      sum+=normalized[(t*4u+h)*shape.hidden+wg.x]*sigmoid(partial[h*64u][li.x]);
    }
    output[t*shape.hidden+wg.x]=sum/4.0;
  }
}`;
// ggml's CPU Q4_K expert dot product rounds each 256 input values to Q8_K.
const EXPERT_Q8_INPUT = /* wgsl */ `
@group(0) @binding(0) var<storage,read> input: array<f32>;
@group(0) @binding(1) var<storage,read_write> output: array<f32>;
var<workgroup> peaks: array<f32,256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let value = input[id.x];
  peaks[lane] = abs(value);
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { peaks[lane] = max(peaks[lane], peaks[lane + stride]); }
    workgroupBarrier();
  }
  let peak = peaks[0];
  if (peak == 0.0) {
    output[id.x] = 0.0;
  } else {
    let scale = 127.0 / peak;
    output[id.x] = round(value * scale) * (1.0 / scale);
  }
}`;
const PLE_GATE = /* wgsl */ `
struct P{width:u32,streams:u32,p0:u32,p1:u32};
@group(0) @binding(0) var<storage,read> k:array<f32>;
@group(0) @binding(1) var<storage,read> q:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
@group(0) @binding(4) var<uniform> p:P;
var<workgroup> sum:array<f32,256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) li:vec3<u32>){
 let h=wg.x;var s=0.0;for(var i=li.x;i<p.width;i+=256u){s+=k[h*p.width+i]*q[h*p.width+i];}
 sum[li.x]=s;workgroupBarrier();for(var n=128u;n>0u;n/=2u){if(li.x<n){sum[li.x]+=sum[li.x+n];}workgroupBarrier();}
 let score=sum[0]/sqrt(f32(p.width));let gate=1.0/(1.0+exp(-sign(score)*sqrt(max(abs(score),1e-6))));
 for(var i=li.x;i<p.width;i+=256u){y[h*p.width+i]=v[i]*gate;}
}`;
const PLE_CONV = /* wgsl */ `
struct P{n:u32,kernel:u32,dilation:u32,p0:u32};
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<f32>;
@group(0) @binding(2) var<storage,read_write> history:array<f32>;
@group(0) @binding(3) var<storage,read_write> residual:array<f32>;
@group(0) @binding(4) var<storage,read> gated:array<f32>;
@group(0) @binding(5) var<uniform> p:P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=p.n){return;}let hist=(p.kernel-1u)*p.dilation;var sum=x[i]*w[i*p.kernel+p.kernel-1u];
 for(var j=0u;j+1u<p.kernel;j++){sum+=history[j*p.dilation*p.n+i]*w[i*p.kernel+j];}
 residual[i]+=gated[i]+sum/(1.0+exp(-sum));
 for(var j=0u;j+1u<hist;j++){history[j*p.n+i]=history[(j+1u)*p.n+i];}history[(hist-1u)*p.n+i]=x[i];
}`;
/** A layer partition with shared weights and independent per-chat recurrent and attention state. */
export class Qwen4TokenStage {
    moeBatchSize;
    gpu;
    c;
    g;
    first;
    last;
    x;
    position = 0;
    onLayer;
    manifest;
    read;
    ple;
    matrices = new Map();
    vectors = new Map();
    buffers = new Map();
    states = new Map();
    verifyLinearSnaps = new Map();
    onAttnInput;
    verifyPleSnaps = [];
    verifyStartPos = 0;
    verifyCount = 0;
    verifyRows = [];
    activeChat = 0;
    chats = new Map();
    selectChat(id) {
        if (!Number.isInteger(id) || id < 0 || id >= 4)
            throw Error("Invalid chat slot");
        if (id === this.activeChat)
            return;
        this.chats.set(this.activeChat, { position: this.position, states: this.states,
            history: this.buffers.get("ple_history") });
        const next = this.chats.get(id);
        this.chats.delete(id);
        this.position = next?.position ?? 0;
        this.states = next?.states ?? new Map();
        if (next?.history)
            this.buffers.set("ple_history", next.history);
        else
            this.buffers.delete("ple_history");
        this.activeChat = id;
    }
    // A fork runs on an empty destination slot, while the coordinator holds
    // the source at exactly this token boundary on every stage.
    async forkChat(source, position) {
        const donor = this.chats.get(source);
        if (!donor || donor.position !== position || position <= 0 ||
            this.position !== 0 || this.states.size || this.buffers.has("ple_history"))
            throw Error("Invalid prefix fork");
        const copy = (from, kv = false) => {
            const to = this.gpu.buffer(from.size);
            // Each KV head has its own full context stride (Q8_0: 272 bytes per position).
            const bytes = kv ? position * Q8_KV_ROW_BYTES : from.size;
            for (let h = 0; h < (kv ? this.c.kv_heads : 1); h++) {
                const offset = h * this.c.context * Q8_KV_ROW_BYTES;
                this.gpu.dispatch("prefix_copy", PREFIX_COPY, [
                    { buffer: from, offset, size: bytes }, { buffer: to, offset, size: bytes },
                ], [Math.ceil(bytes / 1024), 1, 1]);
            }
            return to;
        };
        for (const [layer, state] of donor.states) {
            this.begin();
            const buffers = [];
            this.states.set(layer, buffers);
            for (let j = 0; j < state.length; j++) {
                buffers.push(copy(state[j], !this.c.recurrent[layer] && j < 2));
            }
            await this.finish();
        }
        if (donor.history) {
            this.begin();
            this.buffers.set("ple_history", copy(donor.history));
            await this.finish();
        }
        this.position = position;
    }
    expertCache;
    checked(values) {
        if (this.gpu.lost || this.gpu.errors?.length || !values.every(Number.isFinite)) {
            throw Error("Qwen4 GPU execution failed; discard this stage");
        }
        return values;
    }
    constructor(gpu, manifest, read, ple, first = 0, last = manifest.config.layers, expertCacheBytes = 0, moeBatchSize = 1) {
        this.moeBatchSize = moeBatchSize;
        this.gpu = gpu;
        this.manifest = manifest;
        this.read = read;
        this.ple = ple;
        this.c = manifest.config;
        this.first = first;
        this.last = last;
        this.expertCache = new ExpertCache(expertCacheBytes, (b) => gpu.release(b));
        const c = this.c;
        if (![1, 2, 4, 8].includes(moeBatchSize) ||
            c.head_dim !== 256 || c.rope_dims !== 64 || c.dh !== 128 ||
            c.kernel !== 4 || c.ple_kernel !== 4 ||
            c.eps !== 1e-6 && Math.abs(c.eps - 1e-6) > 1e-12 || c.hidden % 64 ||
            c.hc < 2 || c.context > 131072 ||
            !Number.isSafeInteger(first) || !Number.isSafeInteger(last) ||
            c.context < 1 || c.kh < 1 || c.kv_heads < 1 || c.top_k < 1 ||
            c.top_k > c.experts || c.vh % c.kh || c.heads % c.kv_heads ||
            c.recurrent.length !== c.layers ||
            !(0 <= first && first < last && last <= c.layers))
            throw Error("Unsupported Qwen4 GPU geometry");
        this.g = qwenGeometry({
            layers: c.layers,
            attention_heads: c.heads,
            attention_kv_heads: c.kv_heads,
            linear_k_heads: c.kh,
            linear_v_heads: c.vh,
        });
        this.x = this.buffer("residual", c.hidden * c.hc);
    }
    buffer(key, n) {
        let b = this.buffers.get(key);
        if (!b) {
            b = this.gpu.buffer(n * 4);
            this.buffers.set(key, b);
        }
        if (b.size < n * 4)
            throw Error("Scratch too small");
        return b;
    }
    prefillBuffer(name, count, width) {
        const capacity = count <= 4 ? 4 : count <= 8 ? 8 : count <= 16 ? 16 : 32;
        return this.buffer("prefill" + capacity + "_" + name, capacity * width);
    }
    info(name) {
        const t = this.manifest.tensors[name];
        if (!t)
            throw Error(`Missing ${name}`);
        return t;
    }
    async vector(name) {
        let b = this.vectors.get(name);
        if (b)
            return b;
        const t = this.info(name);
        const raw = await this.read(name, 0, t.nbytes);
        const values = this.float(raw, t.kind);
        b = this.gpu.upload(values);
        this.vectors.set(name, b);
        return b;
    }
    float(raw, kind) {
        if (kind === "F32")
            return new Float32Array(raw.slice().buffer);
        if (kind === "BF16") {
            const a = new Uint16Array(raw.slice().buffer), b = new Uint32Array(a.length);
            for (let i = 0; i < a.length; i++)
                b[i] = a[i] << 16;
            return new Float32Array(b.buffer);
        }
        throw Error(`Expected F32/BF16 vector, got ${kind}`);
    }
    async matrix(name, expert, first = 0, count) {
        const key = `${name}:${expert ?? ""}:${first}:${count ?? ""}`;
        if (expert === undefined && this.matrices.has(key)) {
            return this.matrices.get(key);
        }
        if (expert !== undefined) {
            const cached = this.expertCache.get(key);
            if (cached)
                return cached;
        }
        if (name === "per_layer_token_embd.weight") {
            throw Error("PLE table must stay on the host");
        }
        const t = this.info(name), cols = t.shape.at(-1), total = t.shape.at(-2);
        const rows = count ?? total;
        if (first < 0 || rows < 1 || first + rows > total ||
            expert !== undefined &&
                (!Number.isInteger(expert) || expert < 0 || expert >= t.shape[0]))
            throw Error("Tensor slice out of range");
        let raw = await this.read(name, ((expert ?? 0) * total + first) * t.row_bytes, rows * t.row_bytes), kind = t.kind, rowBytes = t.row_bytes;
        if (kind === "BF16") {
            raw = new Uint8Array(this.float(raw, kind).buffer);
            kind = "F32";
            rowBytes = cols * 4;
        }
        if (!isPackedKind(kind))
            throw Error(`Unsupported packed kind ${kind}`);
        const matrix = {
            kind: kind,
            rows,
            cols,
            rowBytes,
            buffer: this.gpu.upload(raw),
        };
        if (expert === undefined)
            this.matrices.set(key, matrix);
        else
            this.expertCache.stage(key, matrix);
        return matrix;
    }
    joiningRouterBatch = false;
    fusedDepth = 0;
    fusedOpen = false;
    begin() {
        if (this.fusedDepth > 0) {
            if (!this.fusedOpen) {
                this.gpu.begin();
                this.fusedOpen = true;
            }
            return;
        }
        if (!this.joiningRouterBatch)
            this.gpu.begin();
    }
    async finish() {
        if (this.fusedDepth > 0)
            return;
        if (this.joiningRouterBatch)
            return;
        await this.gpu.end();
        if (this.gpu.errors.length || this.gpu.lost) {
            throw Error(this.gpu.errors.join("; ") || this.gpu.lost);
        }
        this.expertCache.submitted();
    }
    async flushFused() {
        if (!this.fusedOpen)
            return;
        this.fusedOpen = false;
        await this.gpu.end();
        if (this.gpu.errors.length || this.gpu.lost) {
            throw Error(this.gpu.errors.join("; ") || this.gpu.lost);
        }
        this.expertCache.submitted();
    }
    element(mode, a, b, y, n, width = 1, scale = 1) {
        const u = this.gpu.uniform([
            ["u", n],
            ["u", width],
            ["u", this.c.hc],
            ["u", mode],
            ["f", scale],
            ["f", 0],
            ["f", 0],
            ["f", 0],
            ["f", 0],
            ["f", 0],
            ["f", 0],
            ["f", 0],
        ]);
        this.gpu.dispatch("qwen4_element", ELEMENT, [a, b, y, u], [
            Math.ceil(n / 256),
            1,
            1,
        ]);
    }
    groupedNorm(x, w, y) {
        const c = this.c;
        for (let i = 0; i < c.hc; i++) {
            this.gpu.norm(x, { buffer: w, offset: i * c.hidden * 4, size: c.hidden * 4 }, y, 1, {
                size: c.hidden,
                inOffset: i * c.hidden,
                outOffset: i * c.hidden,
                eps: c.eps,
            });
        }
    }
    async packedMixerWeight(name) {
        const key = "packed:" + name;
        let weight = this.vectors.get(key);
        if (!weight) {
            weight = this.gpu.upload(await this.read(name, 0, this.info(name).nbytes));
            this.vectors.set(key, weight);
        }
        return weight;
    }
    async mix(prefix, head = false, residual = this.x, inj = this.buffer("inject", this.c.hc)) {
        const c = this.c, gpu = this.gpu, n = c.hidden * c.hc, norm = await this.vector(prefix + "_norm.weight");
        const merged = prefix + "_down_inject.weight";
        const downName = merged in this.manifest.tensors
            ? merged
            : prefix + "_down.weight";
        const upName = prefix + "_up.weight", upInfo = this.info(upName), downInfo = this.info(downName);
        const rank = upInfo.shape[1];
        const normalized = this.buffer("hc_normalized", n), h = this.buffer("mixed", c.hidden);
        const normalize = () => gpu.norm(residual, norm, normalized, 1, {
            size: c.hidden,
            groups: c.hc,
            weightGroupStride: c.hidden,
            eps: c.eps,
        });
        if (c.hc === 4 && c.hidden <= 65535 && downInfo.shape[0] / 4 <= 65535 &&
            rank > 0 && rank % 4 === 0 &&
            (head || downName === merged) &&
            downInfo.kind === "BF16" && upInfo.kind === "BF16" &&
            upInfo.shape.length === 2 && downInfo.shape.length === 2 &&
            upInfo.shape[0] === n && downInfo.shape[1] === n &&
            downInfo.shape[0] === rank + (downName === merged ? c.hc : 0) &&
            downInfo.row_bytes === n * 2 && upInfo.row_bytes === rank * 2 &&
            downInfo.nbytes === downInfo.shape[0] * downInfo.row_bytes &&
            upInfo.nbytes === n * upInfo.row_bytes) {
            const downWeight = await this.packedMixerWeight(downName);
            const upWeight = await this.packedMixerWeight(upName);
            const activated = this.buffer("hc_low_active", rank);
            this.begin();
            normalize();
            const shape = gpu.uniform([["u", c.hidden], ["u", rank]]);
            gpu.dispatch("hc_bf16_down", MIXER_DOWN, [
                downWeight,
                normalized,
                activated,
                inj,
                shape,
            ], [downInfo.shape[0] / 4, 1, 1]);
            gpu.dispatch("hc_bf16_up", MIXER_UP, [
                upWeight,
                activated,
                h,
                normalized,
                shape,
            ], [c.hidden, 1, 1]);
            await this.finish();
            return { h, inject: inj };
        }
        let down, inject;
        if (merged in this.manifest.tensors) {
            const rows = this.info(merged).shape[0] - c.hc;
            down = await this.matrix(merged, undefined, 0, rows);
            inject = await this.matrix(merged, undefined, rows, c.hc);
        }
        else {
            down = await this.matrix(prefix + "_down.weight");
            if (!head)
                inject = await this.matrix(prefix + "_inject.weight");
        }
        const up = await this.matrix(upName);
        const low = this.buffer("hc_low", down.rows), activated = this.buffer("hc_low_active", down.rows), gate = this.buffer("hc_gate", n);
        this.begin();
        normalize();
        gpu.matmul(down, normalized, low, 1);
        this.element(0, low, low, activated, down.rows, 1, 1 / c.hc);
        gpu.matmul(up, activated, gate, 1);
        this.element(1, normalized, gate, h, c.hidden, c.hidden);
        if (inject)
            gpu.matmul(inject, normalized, inj, 1);
        await this.finish();
        return { h, inject: inj };
    }
    async updatePle(token, position = this.position, residual = this.x) {
        const c = this.c, p = `blk.${c.ple_layers[0]}.`, gpu = this.gpu, n = c.hidden * c.hc;
        const emb = await this.ple(token, position);
        if (emb.length !== c.hidden)
            throw Error("PLE embedding width mismatch");
        const input = this.buffer("ple_emb", c.hidden);
        gpu.device.queue.writeBuffer(input, 0, emb);
        const key = await this.matrix(p + "ple_key.weight"), value = await this.matrix(p + "ple_value.weight");
        const nk = await this.vector(p + "ple_norm_key.weight"), nq = await this.vector(p + "ple_norm_query.weight"), nc = await this.vector(p + "ple_norm_conv.weight"), conv = await this.vector(p + "ple_conv1d.weight");
        const k = this.buffer("ple_key", n), kn = this.buffer("ple_kn", n), q = this.buffer("ple_q", n), v = this.buffer("ple_value", c.hidden), gated = this.buffer("ple_gated", n), normal = this.buffer("ple_normal", n), history = this.buffer("ple_history", 9 * n);
        this.begin();
        gpu.matmul(key, input, k, 1);
        gpu.matmul(value, input, v, 1);
        this.groupedNorm(k, nk, kn);
        this.groupedNorm(residual, nq, q);
        gpu.dispatch("qwen4_ple_gate", PLE_GATE, [
            kn,
            q,
            v,
            gated,
            gpu.uniform([["u", c.hidden], ["u", c.hc], ["u", 0], ["u", 0]]),
        ], [c.hc, 1, 1]);
        this.groupedNorm(gated, nc, normal);
        gpu.dispatch("qwen4_ple_conv", PLE_CONV, [
            normal,
            conv,
            history,
            residual,
            gated,
            gpu.uniform([["u", n], ["u", 4], ["u", 3], ["u", 0]]),
        ], [Math.ceil(n / 256), 1, 1]);
        await this.finish();
    }
    packedRecurrentInputs = false;
    recurrentWeights = new Map();
    async recurrentProjections(i) {
        const cached = this.recurrentWeights.get(i);
        if (cached)
            return cached;
        const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${i}.`;
        const fused = p + "attn_qkv_gate.weight", ba = p + "ssm_beta_alpha.weight";
        const q = this.manifest.tensors[fused], b = this.manifest.tensors[ba];
        const maxWeightBytes = Math.min(gpu.device.limits.maxStorageBufferBindingSize, gpu.device.limits.maxBufferSize);
        let projections;
        if (this.packedRecurrentInputs && c.hidden % 256 === 0 &&
            q?.kind === "Q8_0" && q.shape.length === 2 && q.shape[0] === g.conv + g.value &&
            q.shape[1] === c.hidden && q.row_bytes === c.hidden / 32 * 34 &&
            q.nbytes === q.shape[0] * q.row_bytes && q.nbytes <= maxWeightBytes && b?.kind === "BF16" &&
            b.shape.length === 2 && b.shape[0] === 2 * c.vh && b.shape[1] === c.hidden &&
            b.nbytes === 4 * c.hidden * c.vh && 2 * b.nbytes <= maxWeightBytes && b.row_bytes === 2 * c.hidden) {
            const packed = gpu.upload(packRecurrentQ8(await this.read(fused, 0, q.nbytes)));
            this.vectors.set("recurrent:" + fused, packed);
            // The GGUF stores beta before alpha. DeltaNet consumes alpha before beta.
            const values = this.float(await this.read(ba, 0, b.nbytes), b.kind);
            const half = c.vh * c.hidden, ordered = new Float32Array(values.length);
            ordered.set(values.subarray(half));
            ordered.set(values.subarray(0, half), half);
            const buffer = gpu.upload(ordered);
            this.vectors.set("recurrent:" + ba, buffer);
            const controls = { kind: "F32", cols: c.hidden, rows: 2 * c.vh,
                rowBytes: 4 * c.hidden, buffer };
            projections = {
                qkv(input, raw, gate, tokens) {
                    gpu.dispatch("recurrent_q8_" + tokens, recurrentQ8Shader(tokens, c.hidden, g.conv, g.value), [packed, input, raw, gate], [(g.conv + g.value) / 4, Math.ceil(tokens / 4), 1]);
                },
                controls(input, output, tokens) {
                    gpu.matmul(controls, input, output, tokens, { yStride: gateStride(c.vh) });
                },
            };
        }
        else {
            const qkv = await this.matrix(fused in this.manifest.tensors ? fused : p + "attn_qkv.weight", undefined, 0, g.conv);
            const z = await this.matrix(fused in this.manifest.tensors ? fused : p + "attn_gate.weight", undefined, fused in this.manifest.tensors ? g.conv : 0, g.value);
            const beta = await this.matrix(ba in this.manifest.tensors ? ba : p + "ssm_beta.weight", undefined, 0, c.vh);
            const alpha = await this.matrix(ba in this.manifest.tensors ? ba : p + "ssm_alpha.weight", undefined, ba in this.manifest.tensors ? c.vh : 0, c.vh);
            projections = {
                qkv(input, raw, gate, tokens) {
                    gpu.matmul(qkv, input, raw, tokens);
                    gpu.matmul(z, input, gate, tokens);
                },
                controls(input, output, tokens) {
                    gpu.matmul(alpha, input, output, tokens, { yStride: gateStride(c.vh) });
                    gpu.matmul(beta, input, output, tokens, { yStride: gateStride(c.vh), yOffset: c.vh });
                },
            };
        }
        this.recurrentWeights.set(i, projections);
        return projections;
    }
    async ensureLinearState(i) {
        const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${i}.`;
        let states = this.states.get(i);
        if (!states) {
            const a = this.float(await this.read(p + "ssm_a", 0, this.info(p + "ssm_a").nbytes), this.info(p + "ssm_a").kind), dt = this.float(await this.read(p + "ssm_dt.bias", 0, this.info(p + "ssm_dt.bias").nbytes), this.info(p + "ssm_dt.bias").kind);
            const head = new Float32Array(c.vh * 2);
            head.set(a);
            head.set(dt, c.vh);
            states = [
                gpu.buffer(g.conv * 3 * 4),
                gpu.buffer(c.vh * 128 * 128 * 4),
                gpu.upload(head),
            ];
            this.states.set(i, states);
        }
        return states;
    }
    async linear(i, h, count = 1, activate, captureSnaps = false) {
        const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${i}.`;
        const projections = await this.recurrentProjections(i);
        const conv = await this.vector(p + "ssm_conv1d.weight"), norm = await this.vector(p + "ssm_norm.weight"), out = await this.matrix(p + "ssm_out.weight");
        const chatStates = [];
        if (activate) {
            for (let j = 0; j < count; j++) {
                activate(j);
                chatStates.push(await this.ensureLinearState(i));
            }
        }
        else {
            chatStates.push(await this.ensureLinearState(i));
        }
        let snaps;
        if (captureSnaps && !activate && count >= 2) {
            snaps = this.verifyLinearSnaps.get(i);
            if (!snaps) {
                snaps = [];
                this.verifyLinearSnaps.set(i, snaps);
            }
            while (snaps.length < count - 1) {
                snaps.push([
                    gpu.buffer(g.conv * 3 * 4),
                    gpu.buffer(c.vh * 128 * 128 * 4),
                ]);
            }
        }
        const scratch = (name, width) => count === 1
            ? this.buffer(name, width)
            : this.prefillBuffer(name, count, width);
        const raw = scratch("qkv", g.conv), convolved = scratch("qkv_conv", g.conv), zg = scratch("z", g.value), ab = scratch("ab", gateStride(c.vh)), delta = scratch("delta", g.value), normalized = scratch("delta_norm", g.value), gated = scratch("delta_gated", g.value), output = scratch("block_output", c.hidden);
        this.begin();
        projections.qkv(h, raw, zg, count);
        projections.controls(h, ab, count);
        if (activate) {
            const abStride = gateStride(c.vh);
            for (let j = 0; j < count; j++) {
                const st = chatStates[j];
                const rawSlice = { buffer: raw, offset: j * g.conv * 4, size: g.conv * 4 };
                const convSlice = { buffer: convolved, offset: j * g.conv * 4, size: g.conv * 4 };
                const abSlice = { buffer: ab, offset: j * abStride * 4, size: abStride * 4 };
                const deltaSlice = { buffer: delta, offset: j * g.value * 4, size: g.value * 4 };
                gpu.conv(rawSlice, conv, st[0], convSlice, 1, g);
                gpu.delta(convSlice, abSlice, st[2], st[1], deltaSlice, 1, g);
            }
        }
        else if (snaps) {
            const states = chatStates[0];
            const abStride = gateStride(c.vh);
            const convBytes = g.conv * 3 * 4, sBytes = c.vh * 128 * 128 * 4;
            for (let j = 0; j < count; j++) {
                const rawSlice = { buffer: raw, offset: j * g.conv * 4, size: g.conv * 4 };
                const convSlice = { buffer: convolved, offset: j * g.conv * 4, size: g.conv * 4 };
                const abSlice = { buffer: ab, offset: j * abStride * 4, size: abStride * 4 };
                const deltaSlice = { buffer: delta, offset: j * g.value * 4, size: g.value * 4 };
                gpu.conv(rawSlice, conv, states[0], convSlice, 1, g);
                gpu.delta(convSlice, abSlice, states[2], states[1], deltaSlice, 1, g);
                if (j + 1 < count) {
                    gpu.dispatch("prefix_copy", PREFIX_COPY, [states[0], snaps[j][0]], [Math.ceil(convBytes / 1024), 1, 1]);
                    gpu.dispatch("prefix_copy", PREFIX_COPY, [states[1], snaps[j][1]], [Math.ceil(sBytes / 1024), 1, 1]);
                }
            }
        }
        else {
            const states = chatStates[0];
            gpu.conv(raw, conv, states[0], convolved, count, g);
            gpu.delta(convolved, ab, states[2], states[1], delta, count, g);
        }
        gpu.norm(delta, norm, normalized, count, {
            size: 128,
            groups: c.vh,
            eps: c.eps,
        });
        this.element(3, normalized, zg, gated, count * g.value);
        gpu.matmul(out, gated, output, count);
        await this.finish();
        return output;
    }
    ensureAttentionState(i) {
        const c = this.c, g = this.g, gpu = this.gpu;
        let state = this.states.get(i);
        if (!state) {
            const f = Float32Array.from({ length: 32 }, (_, j) => c.rope_theta ** (-2 * j / 64));
            state = [
                gpu.buffer(c.context * c.kv_heads * Q8_KV_ROW_BYTES),
                gpu.buffer(c.context * c.kv_heads * Q8_KV_ROW_BYTES),
                gpu.upload(f),
            ];
            if (c.context > 2048) {
                state.push(gpu.buffer(4 * 128 * 4), gpu.buffer(Math.ceil(c.context / 4) * 128 * 4));
            }
            this.states.set(i, state);
        }
        return state;
    }
    async attention(i, h, position = this.position, count = 1, activate) {
        const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${i}.`;
        const q = await this.matrix(p + "attn_q.weight"), k = await this.matrix(p + "attn_k.weight"), v = await this.matrix(p + "attn_v.weight"), o = await this.matrix(p + "attn_output.weight");
        const qn = await this.vector(p + "attn_q_norm.weight"), kn = await this.vector(p + "attn_k_norm.weight");
        const useQsa = c.context > 2048 && (p + "indexer.k_proj.weight") in this.manifest.tensors;
        const idxKProj = useQsa ? await this.matrix(p + "indexer.k_proj.weight") : undefined;
        const idxKNorm = useQsa ? await this.vector(p + "indexer.k_norm.weight") : undefined;
        const chatStates = [];
        const chatPositions = [];
        if (activate) {
            for (let j = 0; j < count; j++) {
                activate(j);
                chatStates.push(this.ensureAttentionState(i));
                chatPositions.push(this.position);
            }
        }
        else {
            chatStates.push(this.ensureAttentionState(i));
            chatPositions.push(position);
        }
        const needsSparse = useQsa && (activate
            ? chatPositions.some((pos) => pos >= 2048)
            : position + count > 2048);
        const idxQProj = needsSparse ? await this.matrix(p + "indexer.q_proj.weight") : undefined;
        const idxQNorm = needsSparse ? await this.vector(p + "indexer.q_norm.weight") : undefined;
        const scratch = (name, width) => count === 1
            ? this.buffer(name, width)
            : this.prefillBuffer(name, count, width);
        const qg = scratch("attn_qg", 2 * g.attention), query = scratch("attn_query", g.attention), key = scratch("attn_key", g.kv), keyNorm = scratch("attn_keynorm", g.kv), value = scratch("attn_value", g.kv), attn = scratch("attn", g.attention), out = scratch("block_output", c.hidden), denseSplits = Math.ceil(Math.min(c.context, 2048) / 512), part = scratch("attn_part", denseSplits * g.attention), ml = scratch("attn_ml", denseSplits * c.heads * 2);
        const idxKRaw = useQsa ? scratch("qsa_k_raw", 128) : undefined;
        const idxQRaw = needsSparse ? scratch("qsa_q_raw", 512) : undefined;
        const idxQ = needsSparse ? scratch("qsa_q", 512) : undefined;
        const idxScores = needsSparse ? this.buffer("qsa_scores", Math.ceil(c.context / 4)) : undefined;
        const idxSel = needsSparse ? this.buffer("qsa_sel", 512) : undefined;
        this.begin();
        gpu.matmul(q, h, qg, count);
        gpu.matmul(k, h, key, count);
        gpu.matmul(v, h, value, count);
        if (useQsa && idxKProj && idxKRaw) {
            gpu.matmul(idxKProj, h, idxKRaw, count);
        }
        if (needsSparse && idxQProj && idxQNorm && idxQRaw && idxQ) {
            gpu.matmul(idxQProj, h, idxQRaw, count);
            gpu.norm(idxQRaw, idxQNorm, idxQ, count, { size: 128, groups: 4, eps: c.eps });
        }
        gpu.norm(qg, qn, query, count, {
            size: 256,
            groups: c.heads,
            inGroup: 512,
            inStride: 2 * g.attention,
            eps: c.eps,
        });
        gpu.norm(key, kn, keyNorm, count, {
            size: 256,
            groups: c.kv_heads,
            eps: c.eps,
        });
        if (activate) {
            for (let j = 0; j < count; j++) {
                const st = chatStates[j], pos = chatPositions[j];
                const qSlice = { buffer: query, offset: j * g.attention * 4, size: g.attention * 4 };
                const knSlice = { buffer: keyNorm, offset: j * g.kv * 4, size: g.kv * 4 };
                const vSlice = { buffer: value, offset: j * g.kv * 4, size: g.kv * 4 };
                const qgSlice = { buffer: qg, offset: j * 2 * g.attention * 4, size: 2 * g.attention * 4 };
                const aSlice = { buffer: attn, offset: j * g.attention * 4, size: g.attention * 4 };
                gpu.rope(qSlice, st[2], 1, c.heads, g.attention, 256, pos);
                gpu.rope(knSlice, st[2], 1, c.kv_heads, g.kv, 256, pos);
                encodeKvStoreQ8(gpu, knSlice, st[0], 1, pos, c.context, c.kv_heads);
                encodeKvStoreQ8(gpu, vSlice, st[1], 1, pos, c.context, c.kv_heads);
                if (useQsa && idxKRaw && idxKNorm) {
                    encodeQsaPoolUpdate(gpu, { buffer: idxKRaw, offset: j * 128 * 4, size: 128 * 4 }, idxKNorm, st[2], st[3], st[4], 1, pos, c.eps);
                }
                if (pos >= 2048 && idxQ && idxScores && idxSel) {
                    const iqSlice = { buffer: idxQ, offset: j * 512 * 4, size: 512 * 4 };
                    gpu.rope(iqSlice, st[2], 1, 4, 512, 128, pos);
                    encodeQsaSparseAttention(gpu, iqSlice, st[4], idxScores, idxSel, qSlice, st[0], st[1], qgSlice, aSlice, pos, c.context);
                }
                else {
                    encodeDenseAttentionQ8(gpu, qSlice, st[0], st[1], qgSlice, aSlice, 1, pos, c.context);
                }
            }
        }
        else {
            const state = chatStates[0];
            gpu.rope(query, state[2], count, c.heads, g.attention, 256, position);
            gpu.rope(keyNorm, state[2], count, c.kv_heads, g.kv, 256, position);
            encodeKvStoreQ8(gpu, keyNorm, state[0], count, position, c.context, c.kv_heads);
            encodeKvStoreQ8(gpu, value, state[1], count, position, c.context, c.kv_heads);
            if (useQsa && idxKRaw && idxKNorm) {
                encodeQsaPoolUpdate(gpu, idxKRaw, idxKNorm, state[2], state[3], state[4], count, position, c.eps);
            }
            if (!needsSparse) {
                encodeDenseAttentionQ8(gpu, query, state[0], state[1], qg, attn, count, position, c.context);
            }
            else if (idxQ && idxScores && idxSel) {
                gpu.rope(idxQ, state[2], count, 4, 512, 128, position);
                for (let j = 0; j < count; j++) {
                    const pos = position + j;
                    const qSlice = { buffer: query, offset: j * g.attention * 4, size: g.attention * 4 };
                    const qgSlice = { buffer: qg, offset: j * 2 * g.attention * 4, size: 2 * g.attention * 4 };
                    const aSlice = { buffer: attn, offset: j * g.attention * 4, size: g.attention * 4 };
                    if (pos >= 2048) {
                        const iqSlice = { buffer: idxQ, offset: j * 512 * 4, size: 512 * 4 };
                        encodeQsaSparseAttention(gpu, iqSlice, state[4], idxScores, idxSel, qSlice, state[0], state[1], qgSlice, aSlice, pos, c.context);
                    }
                    else {
                        encodeDenseAttentionQ8(gpu, qSlice, state[0], state[1], qgSlice, aSlice, 1, pos, c.context);
                    }
                }
            }
        }
        gpu.matmul(o, attn, out, count);
        await this.finish();
        return out;
    }
    // Experimental hook for benchmarking a single fully resident MoE layer.
    // Match llama.cpp CPU Q4_K expert arithmetic when comparing mixed Metal/CPU placement.
    referenceExpertInputs = false;
    expertOperand(matrix, input, scratch) {
        if (!this.referenceExpertInputs || matrix.kind !== "Q4_K")
            return input;
        const output = this.buffer(scratch, matrix.cols);
        this.gpu.dispatch("expert_q8_input", EXPERT_Q8_INPUT, [input, output], [
            matrix.cols / 256,
            1,
            1,
        ]);
        return output;
    }
    nativeHandoff;
    cpuExperts;
    cpuExpertBatch;
    residentExperts;
    gpuMoe;
    route(values) {
        const c = this.c;
        const ids = Array.from({ length: c.experts }, (_, i) => i).sort((a, b) => values[b] - values[a] || a - b).slice(0, c.top_k);
        const weights = ids.map((i) => Math.exp(values[i] - values[ids[0]])), sum = weights.reduce((a, b) => a + b, 0);
        return { ids, weights, sum };
    }
    async moe(i, h) {
        const c = this.c, gpu = this.gpu, p = `blk.${i}.`, router = await this.matrix(p + "ffn_gate_inp.weight"), scores = this.buffer("route_scores", c.experts);
        const out = this.buffer("moe_output", c.hidden);
        if (this.gpuMoe?.hasLayer(i)) {
            const sGate = await this.matrix(p + "ffn_gate_shexp.weight"), sUp = await this.matrix(p + "ffn_up_shexp.weight"), sDown = await this.matrix(p + "ffn_down_shexp.weight"), sgRaw = await this.vector(p + "ffn_gate_inp_shexp.weight"), sg = { kind: "F32", rows: 1, cols: c.hidden, rowBytes: c.hidden * 4, buffer: sgRaw };
            const a = this.buffer("shared_gate", sGate.rows), b = this.buffer("shared_up", sUp.rows), result = this.buffer("shared_output", c.hidden), gs = this.buffer("shared_scale", 1);
            this.begin();
            gpu.matmul(router, h, scores, 1);
            this.gpuMoe.encode(i, h, scores, out, 1);
            gpu.matmul(sGate, h, a, 1);
            gpu.matmul(sUp, h, b, 1);
            gpu.matmul(sg, h, gs, 1);
            gpu.siluMul(a, b, sGate.rows);
            gpu.matmul(sDown, b, result, 1);
            this.element(6, result, gs, out, c.hidden);
            await this.finish();
            return out;
        }
        this.begin();
        gpu.matmul(router, h, scores, 1);
        this.joiningRouterBatch = false;
        await this.flushFused();
        const handoff = this.cpuExperts && this.residentExperts?.layer !== i
            ? this.nativeHandoff
            : undefined;
        if (!handoff?.batchRouter && this.fusedDepth === 0)
            await this.finish();
        let shared;
        if (this.residentExperts?.layer === i) {
            await this.residentExperts.run(h, scores, out);
        }
        else {
            const tail = this.cpuExperts
                ? { buffer: h, bytes: c.hidden * 4 }
                : undefined;
            const readback = handoff && tail
                ? await handoff.read(scores, c.experts * 4, tail, handoff.overlap
                    ? async () => {
                        shared = await this.sharedExpert(p, h);
                    }
                    : undefined)
                : await gpu.read(scores, c.experts * 4, tail);
            const values = readback.subarray(0, c.experts);
            const { ids, weights, sum } = this.route(values);
            if (this.cpuExperts) {
                const input = readback.subarray(c.experts);
                const result = this.cpuExperts(i, input, Int32Array.from(ids), Float32Array.from(weights, (w) => w / sum));
                gpu.device.queue.writeBuffer(out, 0, result);
            }
            else {
                const wasFused = this.fusedDepth > 0;
                if (wasFused) {
                    await this.flushFused();
                    this.fusedDepth--;
                }
                try {
                    await this.gpuExperts(p, h, out, ids, weights, sum);
                }
                finally {
                    if (wasFused)
                        this.fusedDepth++;
                }
            }
        }
        if (shared) {
            // The routed upload has been queued. Keep its combination and residual
            // in the following attention batch until another host boundary.
            this.begin();
            this.joiningRouterBatch = handoff?.batchResidual === true;
            this.element(6, shared.result, shared.scale, out, c.hidden);
            await this.finish();
        }
        else {
            await this.sharedExpert(p, h, out);
        }
        return out;
    }
    async gpuExperts(p, h, out, ids, weights, sum) {
        const { c, gpu } = this;
        gpu.device.queue.writeBuffer(out, 0, new Float32Array(c.hidden));
        let gateInput = h;
        let upInput = h;
        for (let j = 0; j < ids.length; j++) {
            const e = ids[j], gate = await this.matrix(p + "ffn_gate_exps.weight", e), up = await this.matrix(p + "ffn_up_exps.weight", e), down = await this.matrix(p + "ffn_down_exps.weight", e), a = this.buffer("expert_gate", gate.rows), b = this.buffer("expert_up", up.rows), result = this.buffer("expert_output", c.hidden);
            if (j % this.moeBatchSize === 0)
                this.begin();
            if (j === 0) {
                gateInput = this.expertOperand(gate, h, "expert_q8_gate");
                upInput = up.kind === gate.kind
                    ? gateInput
                    : this.expertOperand(up, h, "expert_q8_up");
            }
            gpu.matmul(gate, gateInput, a, 1);
            gpu.matmul(up, upInput, b, 1);
            gpu.siluMul(a, b, gate.rows);
            gpu.matmul(down, this.expertOperand(down, b, "expert_q8_down"), result, 1);
            this.element(4, result, result, out, c.hidden, 1, weights[j] / sum);
            this.expertCache.admit();
            if ((j + 1) % this.moeBatchSize === 0 || j + 1 === ids.length) {
                await this.finish();
            }
        }
    }
    async sharedExpert(p, h, out, count = 1) {
        const gpu = this.gpu, c = this.c;
        const gate = await this.matrix(p + "ffn_gate_shexp.weight"), up = await this.matrix(p + "ffn_up_shexp.weight"), down = await this.matrix(p + "ffn_down_shexp.weight");
        const sgTensor = this.info(p + "ffn_gate_inp_shexp.weight");
        const sgRaw = await this.vector(p + "ffn_gate_inp_shexp.weight");
        const sg = {
            kind: "F32",
            rows: 1,
            cols: c.hidden,
            rowBytes: c.hidden * 4,
            buffer: sgRaw,
        };
        if (sgTensor.shape.reduce((a, b) => a * b, 1) !== c.hidden) {
            throw Error("Invalid shared gate");
        }
        const scratch = (name, width) => count === 1
            ? this.buffer(name, width) : this.prefillBuffer(name, count, width);
        const a = scratch("shared_gate", gate.rows), b = scratch("shared_up", up.rows), result = scratch("shared_output", c.hidden), gs = scratch("shared_scale", 1);
        this.begin();
        gpu.matmul(gate, h, a, count);
        gpu.matmul(up, h, b, count);
        gpu.matmul(sg, h, gs, count);
        gpu.siluMul(a, b, count * gate.rows);
        gpu.matmul(down, b, result, count);
        if (out)
            this.element(count === 1 ? 6 : 7, result, gs, out, count * c.hidden, c.hidden);
        await this.finish();
        return { result, scale: gs };
    }
    async loadInput(token, residual, hidden) {
        const c = this.c, gpu = this.gpu;
        if (!Number.isSafeInteger(token) || token < 0 ||
            token >= this.info("token_embd.weight").shape[0] ||
            this.position >= c.context)
            throw Error("Invalid token or context capacity");
        if (this.first === 0) {
            const t = this.info("token_embd.weight");
            if (token >= t.shape[0])
                throw Error("Token outside vocabulary");
            const row = await this.matrix("token_embd.weight", undefined, token, 1), id = gpu.upload(new Uint32Array([0])), embedding = this.buffer("embedding", c.hidden);
            this.begin();
            gpu.gather([{ ...row, first: 0 }], id, embedding, 1);
            this.element(5, embedding, embedding, residual, c.hidden * c.hc, c.hidden);
            await this.finish();
            gpu.release(id);
        }
        else {
            if (!hidden || hidden.length !== c.hidden * c.hc ||
                !hidden.every(Number.isFinite))
                throw Error("Expected four residual streams");
            if ("buffer" in residual)
                gpu.device.queue.writeBuffer(residual.buffer, residual.offset ?? 0, hidden);
            else
                gpu.device.queue.writeBuffer(residual, 0, hidden);
        }
    }
    async mixPrefill(prefix, rows, hidden, packedRows) {
        const { c, gpu } = this, width = c.hc * c.hidden;
        const down = this.manifest.tensors[prefix + "_down_inject.weight"];
        const up = this.info(prefix + "_up.weight");
        const rank = up.shape[1];
        if (rows.length % 4 === 0 && c.hc === 4 && c.hidden <= 65535 &&
            rank > 0 && rank % 4 === 0 && (rank + 4) / 4 <= 65535 &&
            up.kind === "BF16" && down?.kind === "BF16" &&
            up.shape.length === 2 && up.shape[0] === width &&
            down.shape.length === 2 && down.shape[0] === rank + 4 && down.shape[1] === width &&
            down.row_bytes === width * 2 && up.row_bytes === rank * 2 &&
            down.nbytes === (rank + 4) * down.row_bytes && up.nbytes === width * up.row_bytes) {
            const norm = await this.vector(prefix + "_norm.weight");
            const downWeight = await this.packedMixerWeight(prefix + "_down_inject.weight");
            const upWeight = await this.packedMixerWeight(prefix + "_up.weight");
            const normalized = this.prefillBuffer("mix_norm", rows.length, width);
            const low = this.prefillBuffer("mix_low_" + rank, rows.length, rank);
            // Each token's injection is a separate storage binding, aligned to 256 bytes.
            const injection = this.prefillBuffer("mix_inject", rows.length, 64);
            this.begin();
            const normShape = { size: c.hidden, groups: c.hc, weightGroupStride: c.hidden, eps: c.eps };
            if (packedRows)
                gpu.norm(packedRows, norm, normalized, rows.length, normShape);
            else
                for (let j = 0; j < rows.length; j++) {
                    gpu.norm(rows[j], norm, { buffer: normalized, offset: j * width * 4, size: width * 4 }, 1, normShape);
                }
            const shape = gpu.uniform([["u", c.hidden], ["u", rank]]);
            gpu.dispatch("hc_four_down", MIXER_FOUR_DOWN, [downWeight, normalized, low, injection, shape], [(rank + 4) / 4, rows.length / 4, 1]);
            gpu.dispatch("hc_four_up", MIXER_FOUR_UP, [upWeight, low, hidden, normalized, shape], [c.hidden, rows.length / 4, 1]);
            await this.finish();
            return rows.map((_, j) => ({ buffer: injection, offset: j * 256, size: c.hc * 4 }));
        }
        // Batched mixer for any count >= 2 (e.g., 2-row microbatching / MTP verify):
        // reads norm, down, up, inject weights ONCE in a single GPU submission.
        const count = rows.length;
        const norm = await this.vector(prefix + "_norm.weight");
        const merged = prefix + "_down_inject.weight";
        let downMat, injectMat;
        if (merged in this.manifest.tensors) {
            const dRows = this.info(merged).shape[0] - c.hc;
            downMat = await this.matrix(merged, undefined, 0, dRows);
            injectMat = await this.matrix(merged, undefined, dRows, c.hc);
        }
        else {
            downMat = await this.matrix(prefix + "_down.weight");
            if (prefix + "_inject.weight" in this.manifest.tensors) {
                injectMat = await this.matrix(prefix + "_inject.weight");
            }
        }
        const upMat = await this.matrix(prefix + "_up.weight");
        const normalized = this.prefillBuffer("mix_norm", count, width);
        const low = this.prefillBuffer("mix_low_" + downMat.rows, count, downMat.rows);
        const activated = this.prefillBuffer("mix_act_" + downMat.rows, count, downMat.rows);
        const gate = this.prefillBuffer("mix_gate", count, width);
        const injBuf = this.prefillBuffer("mix_inject", count, 64);
        const normShape = { size: c.hidden, groups: c.hc, weightGroupStride: c.hidden, eps: c.eps };
        this.begin();
        if (packedRows)
            gpu.norm(packedRows, norm, normalized, count, normShape);
        else
            for (let j = 0; j < count; j++) {
                gpu.norm(rows[j], norm, { buffer: normalized, offset: j * width * 4, size: width * 4 }, 1, normShape);
            }
        gpu.matmul(downMat, normalized, low, count);
        this.element(0, low, low, activated, count * downMat.rows, 1, 1 / c.hc);
        gpu.matmul(upMat, activated, gate, count);
        for (let j = 0; j < count; j++) {
            this.element(1, { buffer: normalized, offset: j * width * 4, size: width * 4 }, { buffer: gate, offset: j * width * 4, size: width * 4 }, { buffer: hidden, offset: j * c.hidden * 4, size: c.hidden * 4 }, c.hidden, c.hidden);
        }
        if (injectMat)
            gpu.matmul(injectMat, normalized, injBuf, count, { yStride: 64 });
        await this.finish();
        return rows.map((_, j) => ({ buffer: injBuf, offset: j * 256, size: c.hc * 4 }));
    }
    // First-stage prefill keeps four residual streams per token on device. The
    // recurrent kernels visit the rows in causal order and persist the last state.
    async prefill(tokens) {
        const { c, gpu } = this, count = tokens.length;
        if (this.first !== 0 || (!this.cpuExperts && !this.gpuMoe) || this.residentExperts || this.onLayer ||
            !count || count > 32 || this.position + count > c.context || c.ple_layers.length > 1)
            throw Error("Unsupported prefill batch");
        return (await this.batchRows(tokens));
    }
    async prefillResiduals(tokens, inputs) {
        if (!this.first || this.last !== this.c.layers || (!this.cpuExperts && !this.gpuMoe) ||
            this.onLayer || this.residentExperts || !tokens.length || tokens.length > 32 ||
            tokens.length !== inputs.length || this.position + tokens.length > this.c.context)
            throw Error("Unsupported residual prefill batch");
        await this.batchRows(tokens, undefined, inputs);
    }
    async decodeBatch(tokens, chats, positions, inputs, select) {
        if (chats.length < 2 || chats.length > 4 ||
            chats.length !== tokens.length || chats.length !== positions.length ||
            chats.length !== inputs.length || new Set(chats).size !== chats.length)
            throw Error("Invalid decode batch");
        const activate = (j) => {
            select(chats[j]);
            if (this.position !== positions[j])
                throw Error("Invalid chat position");
        };
        return await this.batchRows(tokens, activate, inputs);
    }
    async verify(tokens, inputs) {
        if (tokens.length < 2 || tokens.length > 8 || this.position + tokens.length > this.c.context) {
            throw Error("Unsupported verify batch");
        }
        return await this.batchRows(tokens, undefined, inputs, true);
    }
    async commitVerify(accepted) {
        const { c, g, gpu } = this;
        if (!Number.isInteger(accepted) || accepted < 1 || accepted > this.verifyCount) {
            throw Error("Invalid accepted count");
        }
        this.position = this.verifyStartPos + accepted;
        if (accepted < this.verifyCount) {
            const idx = accepted - 1;
            const convBytes = g.conv * 3 * 4, sBytes = c.vh * 128 * 128 * 4;
            this.begin();
            for (let i = this.first; i < this.last; i++) {
                if (!c.recurrent[i])
                    continue;
                const states = this.states.get(i), snaps = this.verifyLinearSnaps.get(i);
                if (states && snaps && snaps[idx]) {
                    gpu.dispatch("prefix_copy", PREFIX_COPY, [snaps[idx][0], states[0]], [Math.ceil(convBytes / 1024), 1, 1]);
                    gpu.dispatch("prefix_copy", PREFIX_COPY, [snaps[idx][1], states[1]], [Math.ceil(sBytes / 1024), 1, 1]);
                }
            }
            const pleHist = this.buffers.get("ple_history");
            if (pleHist && this.verifyPleSnaps[idx]) {
                const pleBytes = 9 * c.hidden * c.hc * 4;
                gpu.dispatch("prefix_copy", PREFIX_COPY, [this.verifyPleSnaps[idx], pleHist], [Math.ceil(pleBytes / 1024), 1, 1]);
            }
            await this.finish();
        }
        return this.verifyRows[accepted - 1];
    }
    async batchRows(tokens, activate, inputs, captureSnaps = false) {
        const { c, gpu, cpuExperts } = this, count = tokens.length;
        const width = c.hidden * c.hc;
        const startPos = this.position;
        const packedRows = !activate && count >= 8 && count % 4 === 0
            ? this.prefillBuffer("residual_rows", count, width) : undefined;
        const rows = Array.from(tokens, (_, j) => packedRows
            ? { buffer: packedRows, offset: j * width * 4, size: width * 4 }
            : this.buffer("prefill_x" + j, width));
        const hidden = this.prefillBuffer("inputs", count, c.hidden);
        const row = (buf, j) => ({
            buffer: buf, offset: j * c.hidden * 4, size: c.hidden * 4,
        });
        const addResidual = (values, gates) => {
            const firstGate = gates[0];
            if (packedRows && "buffer" in firstGate) {
                this.element(8, values, firstGate.buffer, packedRows, count * width, c.hidden, 1 / c.hc);
            }
            else {
                for (let j = 0; j < count; j++)
                    this.element(2, row(values, j), gates[j], rows[j], width, c.hidden, 1 / c.hc);
            }
        };
        for (let j = 0; j < count; j++) {
            activate?.(j);
            await this.loadInput(tokens[j], rows[j], inputs?.[j]);
        }
        this.fusedDepth++;
        try {
            for (let i = this.first; i < this.last; i++) {
                const prefix = `blk.${i}.`;
                if (c.ple_layers.includes(i)) {
                    await this.flushFused();
                    const pleBytes = 9 * width * 4;
                    while (captureSnaps && this.verifyPleSnaps.length < count - 1) {
                        this.verifyPleSnaps.push(gpu.buffer(pleBytes));
                    }
                    for (let j = 0; j < count; j++) {
                        activate?.(j);
                        await this.updatePle(tokens[j], this.position + (activate ? 0 : j), rows[j]);
                        if (captureSnaps && j + 1 < count) {
                            const pleHist = this.buffers.get("ple_history");
                            if (pleHist) {
                                this.begin();
                                gpu.dispatch("prefix_copy", PREFIX_COPY, [pleHist, this.verifyPleSnaps[j]], [Math.ceil(pleBytes / 1024), 1, 1]);
                                await this.finish();
                            }
                        }
                        await this.flushFused();
                    }
                }
                let inj = await this.mixPrefill(prefix + "hc_attn", rows, hidden, packedRows);
                if (this.onAttnInput)
                    await this.onAttnInput(i, hidden, count, this.fusedOpen || this.joiningRouterBatch);
                const out = c.recurrent[i]
                    ? await this.linear(i, hidden, count, activate, captureSnaps)
                    : await this.attention(i, hidden, this.position, count, activate);
                this.begin();
                addResidual(out, inj);
                await this.finish();
                inj = await this.mixPrefill(prefix + "hc_ffn", rows, hidden, packedRows);
                const router = await this.matrix(prefix + "ffn_gate_inp.weight");
                const scores = this.prefillBuffer("scores", count, c.experts);
                if (this.gpuMoe?.hasLayer(i) && count <= 32) {
                    const packed = this.prefillBuffer("routed", count, c.hidden);
                    const sGate = await this.matrix(prefix + "ffn_gate_shexp.weight"), sUp = await this.matrix(prefix + "ffn_up_shexp.weight"), sDown = await this.matrix(prefix + "ffn_down_shexp.weight"), sgRaw = await this.vector(prefix + "ffn_gate_inp_shexp.weight"), sg = { kind: "F32", rows: 1, cols: c.hidden, rowBytes: c.hidden * 4, buffer: sgRaw };
                    const a = this.prefillBuffer("shared_gate", count, sGate.rows), b = this.prefillBuffer("shared_up", count, sUp.rows), result = this.prefillBuffer("shared_output", count, c.hidden), gs = this.prefillBuffer("shared_scale", count, 1);
                    this.begin();
                    gpu.matmul(router, hidden, scores, count);
                    this.gpuMoe.encode(i, hidden, scores, packed, count);
                    gpu.matmul(sGate, hidden, a, count);
                    gpu.matmul(sUp, hidden, b, count);
                    gpu.matmul(sg, hidden, gs, count);
                    gpu.siluMul(a, b, count * sGate.rows);
                    gpu.matmul(sDown, b, result, count);
                    this.element(7, result, gs, packed, count * c.hidden, c.hidden);
                    addResidual(packed, inj);
                    await this.finish();
                    continue;
                }
                this.begin();
                gpu.matmul(router, hidden, scores, count);
                await this.flushFused();
                const scoreCount = count * c.experts;
                const data = await gpu.read(scores, scoreCount * 4, cpuExperts
                    ? { buffer: hidden, bytes: count * c.hidden * 4 } : undefined);
                const routed = this.buffer("moe_output", c.hidden);
                const wide = count >= 2 && !!cpuExperts;
                const packed = wide ? this.prefillBuffer("routed", count, c.hidden) : routed;
                // Submit the shared expert before entering ggml. Its weights and input are
                // independent of the selected routes and the CPU output buffer.
                const shared = wide ? await this.sharedExpert(prefix, hidden, undefined, count) : undefined;
                const grouped = wide && this.cpuExpertBatch;
                if (grouped) {
                    const ids = new Int32Array(count * c.top_k), weights = new Float32Array(ids.length);
                    for (let j = 0; j < count; j++) {
                        const route = this.route(data.subarray(j * c.experts, (j + 1) * c.experts));
                        ids.set(route.ids, j * c.top_k);
                        weights.set(route.weights.map(w => w / route.sum), j * c.top_k);
                    }
                    await this.flushFused();
                    gpu.device.queue.writeBuffer(packed, 0, grouped(i, data.subarray(scoreCount), ids, weights));
                }
                for (let j = 0; !grouped && j < count; j++) {
                    const { ids, weights, sum } = this.route(data.subarray(j * c.experts, (j + 1) * c.experts));
                    if (cpuExperts) {
                        const start = scoreCount + j * c.hidden;
                        const result = cpuExperts(i, data.subarray(start, start + c.hidden), Int32Array.from(ids), Float32Array.from(weights, w => w / sum));
                        await this.flushFused();
                        gpu.device.queue.writeBuffer(packed, wide ? j * c.hidden * 4 : 0, result);
                    }
                    else {
                        const input = this.buffer("decode_expert_input", c.hidden);
                        this.begin();
                        this.element(5, row(hidden, j), row(hidden, j), input, c.hidden, c.hidden);
                        await this.flushFused();
                        this.fusedDepth--;
                        try {
                            await this.gpuExperts(prefix, input, routed, ids, weights, sum);
                        }
                        finally {
                            this.fusedDepth++;
                        }
                    }
                    if (wide)
                        continue;
                    await this.sharedExpert(prefix, row(hidden, j), routed);
                    this.begin();
                    this.element(2, routed, inj[j], rows[j], width, c.hidden, 1 / c.hc);
                    await this.finish();
                }
                if (shared) {
                    this.begin();
                    this.element(7, shared.result, shared.scale, packed, count * c.hidden, c.hidden);
                    addResidual(packed, inj);
                    await this.finish();
                }
            }
        }
        finally {
            this.fusedDepth--;
            await this.flushFused();
        }
        if (activate) {
            for (let j = 0; j < count; j++) {
                activate(j);
                this.position++;
            }
            if (this.last === c.layers) {
                return await this.projectBatch(rows);
            }
        }
        else
            this.position += count;
        if (captureSnaps) {
            this.verifyStartPos = startPos;
            this.verifyCount = count;
            this.verifyRows = rows;
            if (this.last === c.layers) {
                return await this.projectBatch(rows);
            }
        }
        if (this.last === c.layers)
            return new Float32Array();
        if (packedRows)
            return this.checked(await gpu.read(packedRows, count * width * 4));
        if (count >= 2) {
            const boundary = this.prefillBuffer("boundary", count, width);
            const bytes = width * 4;
            this.begin();
            for (let j = 0; j < count; j++) {
                gpu.dispatch("prefix_copy", PREFIX_COPY, [rows[j],
                    { buffer: boundary, offset: j * bytes, size: bytes }], [Math.ceil(bytes / 1024), 1, 1]);
            }
            await this.finish();
            return this.checked(await gpu.read(boundary, count * bytes));
        }
        const boundary = new Float32Array(count * width);
        for (const [j, residual] of rows.entries()) {
            if ("buffer" in residual)
                throw Error("Unexpected packed residual readback");
            boundary.set(this.checked(await gpu.read(residual, width * 4)), j * width);
        }
        return boundary;
    }
    async advance(token, hidden) {
        const c = this.c, gpu = this.gpu;
        await this.loadInput(token, this.x, hidden);
        const useFused = !this.cpuExperts && !this.onLayer;
        if (useFused)
            this.fusedDepth++;
        try {
            for (let i = this.first; i < this.last; i++) {
                if (c.ple_layers.includes(i)) {
                    await this.flushFused();
                    await this.updatePle(token);
                    await this.flushFused();
                }
                // Consecutive attention, residual and FFN-mix dispatches consume only
                // earlier GPU outputs. The router read is the first CPU dependency.
                if (this.cpuExperts && this.residentExperts?.layer !== i &&
                    this.nativeHandoff?.batchRouter && this.nativeHandoff.batchAttention) {
                    this.begin();
                    this.joiningRouterBatch = true;
                }
                let mix = await this.mix(`blk.${i}.hc_attn`);
                if (this.onAttnInput)
                    await this.onAttnInput(i, mix.h, 1, this.fusedOpen || this.joiningRouterBatch);
                let out = c.recurrent[i]
                    ? await this.linear(i, mix.h)
                    : await this.attention(i, mix.h);
                this.begin();
                this.element(2, out, mix.inject, this.x, c.hidden * c.hc, c.hidden, 1 / c.hc);
                await this.finish();
                mix = await this.mix(`blk.${i}.hc_ffn`);
                out = await this.moe(i, mix.h);
                this.begin();
                this.element(2, out, mix.inject, this.x, c.hidden * c.hc, c.hidden, 1 / c.hc);
                if (this.joiningRouterBatch && (i + 1 === this.last || this.onLayer || this.residentExperts?.layer === i + 1 ||
                    c.ple_layers.includes(i + 1) || !this.nativeHandoff?.batchAttention))
                    this.joiningRouterBatch = false;
                await this.finish();
                if (this.onLayer) {
                    await this.onLayer(i, this.position, new Float32Array(await gpu.read(this.x, c.hidden * c.hc * 4)));
                }
            }
        }
        finally {
            if (useFused) {
                this.fusedDepth--;
                await this.flushFused();
            }
        }
        this.position++;
    }
    async forward(token, hidden) {
        await this.advance(token, hidden);
        const c = this.c, gpu = this.gpu;
        if (this.last < c.layers) {
            return { buffer: this.x, count: c.hidden * c.hc };
        }
        return await this.project(this.x);
    }
    async embedRow(token) {
        const c = this.c, gpu = this.gpu;
        const t = this.info("token_embd.weight");
        if (!Number.isSafeInteger(token) || token < 0 || token >= t.shape[0]) {
            throw Error(`embedRow token ${token} outside vocabulary`);
        }
        const row = await this.matrix("token_embd.weight", undefined, token, 1), id = gpu.upload(new Uint32Array([0])), embedding = this.buffer("df_embed_row", c.hidden);
        this.begin();
        gpu.gather([{ ...row, first: 0 }], id, embedding, 1);
        await this.finish();
        gpu.release(id);
        return this.checked(await gpu.read(embedding, c.hidden * 4));
    }
    async projectHidden(hidden, logits, count) {
        const gpu = this.gpu;
        const name = "output.weight" in this.manifest.tensors
            ? "output.weight"
            : "token_embd.weight", vocab = this.info(name).shape[0], chunks = [];
        for (let start = 0; start < vocab; start += 2048) {
            const rowsCount = Math.min(2048, vocab - start);
            chunks.push({
                start,
                weight: await this.matrix(name, undefined, start, rowsCount),
            });
        }
        this.begin();
        for (const { start, weight } of chunks) {
            gpu.matmul(weight, hidden, logits, count, { yStride: vocab, rowBase: start });
        }
        await this.finish();
    }
    async projectBatch(rows) {
        const { c, gpu } = this, count = rows.length;
        const hidden = this.prefillBuffer("head_hidden", count, c.hidden);
        await this.mixPrefill("output_hc", rows, hidden);
        const name = "output.weight" in this.manifest.tensors
            ? "output.weight"
            : "token_embd.weight", vocab = this.info(name).shape[0], logits = this.prefillBuffer("logits_batch", count, vocab), selected = this.prefillBuffer("selected_tokens", count, 64), chunks = [];
        for (let start = 0; start < vocab; start += 2048) {
            const rowsCount = Math.min(2048, vocab - start);
            chunks.push({
                start,
                weight: await this.matrix(name, undefined, start, rowsCount),
            });
        }
        this.begin();
        for (const { start, weight } of chunks) {
            gpu.matmul(weight, hidden, logits, count, { yStride: vocab, rowBase: start });
        }
        for (let j = 0; j < count; j++) {
            gpu.argmax({ buffer: logits, offset: j * vocab * 4, size: vocab * 4 }, { buffer: selected, offset: j * 256, size: 4 }, vocab);
        }
        await this.finish();
        const raw = new Uint32Array((await gpu.read(selected, count * 256)).buffer);
        const ids = new Uint32Array(count);
        for (let j = 0; j < count; j++) {
            const top = raw[j * 64];
            if (top >= vocab)
                throw Error("Invalid GPU token selection");
            ids[j] = top;
        }
        return ids;
    }
    async project(residual) {
        const { gpu } = this;
        const mix = await this.mix("output_hc", true, residual), name = "output.weight" in this.manifest.tensors
            ? "output.weight"
            : "token_embd.weight", vocab = this.info(name).shape[0], logits = this.buffer("logits", vocab), chunks = [];
        for (let start = 0; start < vocab; start += 2048) {
            const rows = Math.min(2048, vocab - start);
            chunks.push({
                start,
                weight: await this.matrix(name, undefined, start, rows),
            });
        }
        // Keep every head chunk on the GPU until the complete vocabulary is ready.
        // Reading each 2,048-row chunk separately creates 122 host/GPU barriers.
        this.begin();
        for (const { start, weight } of chunks) {
            gpu.matmul(weight, mix.h, logits, 1, { yStride: vocab, rowBase: start });
        }
        await this.finish();
        return { buffer: logits, count: vocab };
    }
    async run(token, hidden) {
        const output = await this.forward(token, hidden);
        return this.checked(new Float32Array(await this.gpu.read(output.buffer, output.count * 4)));
    }
    async runToken(token, hidden) {
        if (this.last !== this.c.layers) {
            throw Error("Token selection requires the final stage");
        }
        const output = await this.forward(token, hidden);
        return await this.selectToken(output);
    }
    async selectToken(output) {
        const selected = this.buffer("selected_token", 1);
        this.begin();
        this.gpu.argmax(output.buffer, selected, output.count);
        await this.finish();
        const top = new Uint32Array((await this.gpu.read(selected, 4)).buffer)[0];
        if (top >= output.count)
            throw Error("Invalid GPU token selection");
        return top;
    }
    reset() {
        // Keep immutable weights and the expert cache; discard every recurrent,
        // attention and PLE history buffer before starting a new conversation.
        for (const state of this.states.values()) {
            for (const buffer of state)
                this.gpu.release(buffer);
        }
        this.states.clear();
        const history = this.buffers.get("ple_history");
        if (history) {
            this.gpu.release(history);
            this.buffers.delete("ple_history");
        }
        this.position = 0;
    }
    destroy() {
        for (const chat of this.chats.values()) {
            if (chat.history)
                this.gpu.release(chat.history);
            for (const states of chat.states.values())
                for (const b of states)
                    this.gpu.release(b);
        }
        this.chats.clear();
        for (const b of this.buffers.values())
            this.gpu.release(b);
        for (const w of this.matrices.values())
            this.gpu.release(w.buffer);
        for (const b of this.vectors.values())
            this.gpu.release(b);
        for (const s of this.states.values()) {
            for (const b of s)
                this.gpu.release(b);
        }
        this.expertCache.clear();
        this.buffers.clear();
        this.matrices.clear();
        this.vectors.clear();
        this.recurrentWeights.clear();
        this.states.clear();
    }
}
