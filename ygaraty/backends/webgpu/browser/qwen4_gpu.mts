// Experimental Qwen4 text-only token stage. QSA is exact only within its budget.
// Shared Ygaraty packed kernels execute projections, DeltaNet and attention.
// PLE lookup is a host callback: the n-gram table must never be uploaded whole.
import { gateStride, Gpu, qwenGeometry } from "./qwen35_gpu.mjs";
import type { QwenGeometry } from "./qwen35_gpu.mjs";
import type {
  BufferBinding,
  PackedKind,
  PackedMatrix,
} from "./webgpu_kernels.mjs";
import { isPackedKind } from "./webgpu_kernels.mjs";
import { ExpertCache } from "./qwen4_cache.mjs";

export interface Qwen4Config {
  layers: number;
  hidden: number;
  hc: number;
  eps: number;
  heads: number;
  kv_heads: number;
  head_dim: number;
  rope_dims: number;
  rope_theta: number;
  kh: number;
  vh: number;
  dh: number;
  kernel: number;
  experts: number;
  top_k: number;
  context: number;
  recurrent: boolean[];
  ple_layers: number[];
  ple_kernel: number;
}
export interface Qwen4Tensor {
  kind: string;
  shape: number[];
  offset: number;
  nbytes: number;
  shard: number;
  row_bytes: number;
}
export interface Qwen4Manifest {
  config: Qwen4Config;
  tensors: Record<string, Qwen4Tensor>;
}
export type Qwen4Read = (
  name: string,
  offset: number,
  bytes: number,
) => Promise<Uint8Array<ArrayBuffer>>;
export type Qwen4Ple = (
  token: number,
  position: number,
) => Promise<Float32Array<ArrayBuffer>>;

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

/** A correctness-first stage: one token per invocation, one conversation.
 * Expert matrices stream per layer; dense weights and recurrent/KV state stay
 * resident. No scheduler integration or production admission is implied.
 */
export class Qwen4TokenStage {
  readonly gpu: Gpu;
  readonly c: Qwen4Config;
  readonly g: QwenGeometry;
  readonly first: number;
  readonly last: number;
  readonly x: GPUBuffer;
  position = 0;
  onLayer?: (
    layer: number,
    position: number,
    hidden: Float32Array<ArrayBuffer>,
  ) => Promise<void>;
  private manifest: Qwen4Manifest;
  private read: Qwen4Read;
  private ple: Qwen4Ple;
  private matrices = new Map<string, PackedMatrix>();
  private vectors = new Map<string, GPUBuffer>();
  private buffers = new Map<string, GPUBuffer>();
  private states = new Map<number, GPUBuffer[]>();
  readonly expertCache: ExpertCache;
  private checked(values: Float32Array<ArrayBuffer>) {
    if (
      this.gpu.lost || this.gpu.errors?.length || !values.every(Number.isFinite)
    ) {
      throw Error("Qwen4 GPU execution failed; discard this stage");
    }
    return values;
  }
  constructor(
    gpu: Gpu,
    manifest: Qwen4Manifest,
    read: Qwen4Read,
    ple: Qwen4Ple,
    first = 0,
    last = manifest.config.layers,
    expertCacheBytes = 0,
  ) {
    this.gpu = gpu;
    this.manifest = manifest;
    this.read = read;
    this.ple = ple;
    this.c = manifest.config;
    this.first = first;
    this.last = last;
    this.expertCache = new ExpertCache(expertCacheBytes, (b) => gpu.release(b));
    const c = this.c;
    if (
      c.head_dim !== 256 || c.rope_dims !== 64 || c.dh !== 128 ||
      c.kernel !== 4 || c.ple_kernel !== 4 ||
      c.eps !== 1e-6 && Math.abs(c.eps - 1e-6) > 1e-12 || c.hidden % 64 ||
      c.hc < 2 || c.context > 2048 ||
      !Number.isSafeInteger(first) || !Number.isSafeInteger(last) ||
      c.context < 1 || c.kh < 1 || c.kv_heads < 1 || c.top_k < 1 ||
      c.top_k > c.experts || c.vh % c.kh || c.heads % c.kv_heads ||
      c.recurrent.length !== c.layers ||
      !(0 <= first && first < last && last <= c.layers)
    ) throw Error("Unsupported Qwen4 GPU geometry");
    this.g = qwenGeometry({
      layers: c.layers,
      attention_heads: c.heads,
      attention_kv_heads: c.kv_heads,
      linear_k_heads: c.kh,
      linear_v_heads: c.vh,
    });
    this.x = this.buffer("residual", c.hidden * c.hc);
  }
  private buffer(key: string, n: number) {
    let b = this.buffers.get(key);
    if (!b) {
      b = this.gpu.buffer(n * 4);
      this.buffers.set(key, b);
    }
    if (b.size < n * 4) throw Error("Scratch too small");
    return b;
  }
  private info(name: string) {
    const t = this.manifest.tensors[name];
    if (!t) throw Error(`Missing ${name}`);
    return t;
  }
  private async vector(name: string) {
    let b = this.vectors.get(name);
    if (b) return b;
    const t = this.info(name);
    const raw = await this.read(name, 0, t.nbytes);
    const values = this.float(raw, t.kind);
    b = this.gpu.upload(values);
    this.vectors.set(name, b);
    return b;
  }
  private float(
    raw: Uint8Array<ArrayBuffer>,
    kind: string,
  ): Float32Array<ArrayBuffer> {
    if (kind === "F32") return new Float32Array(raw.slice().buffer);
    if (kind === "BF16") {
      const a = new Uint16Array(raw.slice().buffer),
        b = new Uint32Array(a.length);
      for (let i = 0; i < a.length; i++) b[i] = a[i] << 16;
      return new Float32Array(b.buffer);
    }
    throw Error(`Expected F32/BF16 vector, got ${kind}`);
  }
  private async matrix(
    name: string,
    expert?: number,
    first = 0,
    count?: number,
  ): Promise<PackedMatrix> {
    const key = `${name}:${expert ?? ""}:${first}:${count ?? ""}`;
    if (expert === undefined && this.matrices.has(key)) {
      return this.matrices.get(key)!;
    }
    if (expert !== undefined) {
      const cached = this.expertCache.get(key);
      if (cached) return cached;
    }
    if (name === "per_layer_token_embd.weight") {
      throw Error("PLE table must stay on the host");
    }
    const t = this.info(name), cols = t.shape.at(-1)!, total = t.shape.at(-2)!;
    const rows = count ?? total;
    if (
      first < 0 || rows < 1 || first + rows > total ||
      expert !== undefined &&
        (!Number.isInteger(expert) || expert < 0 || expert >= t.shape[0])
    ) throw Error("Tensor slice out of range");
    let raw = await this.read(
        name,
        ((expert ?? 0) * total + first) * t.row_bytes,
        rows * t.row_bytes,
      ),
      kind = t.kind,
      rowBytes = t.row_bytes;
    if (kind === "BF16") {
      raw = new Uint8Array(this.float(raw, kind).buffer);
      kind = "F32";
      rowBytes = cols * 4;
    }
    if (!isPackedKind(kind)) throw Error(`Unsupported packed kind ${kind}`);
    const matrix = {
      kind: kind as PackedKind,
      rows,
      cols,
      rowBytes,
      buffer: this.gpu.upload(raw),
    };
    if (expert === undefined) this.matrices.set(key, matrix);
    else this.expertCache.stage(key, matrix);
    return matrix;
  }
  private async finish() {
    await this.gpu.end();
    if (this.gpu.errors.length || this.gpu.lost) {
      throw Error(this.gpu.errors.join("; ") || this.gpu.lost);
    }
    this.expertCache.submitted();
  }
  private element(
    mode: number,
    a: BufferBinding,
    b: BufferBinding,
    y: BufferBinding,
    n: number,
    width = 1,
    scale = 1,
  ) {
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
  private groupedNorm(x: GPUBuffer, w: GPUBuffer, y: GPUBuffer) {
    const c = this.c;
    for (let i = 0; i < c.hc; i++) {
      this.gpu.norm(
        x,
        { buffer: w, offset: i * c.hidden * 4, size: c.hidden * 4 },
        y,
        1,
        {
          size: c.hidden,
          inOffset: i * c.hidden,
          outOffset: i * c.hidden,
          eps: c.eps,
        },
      );
    }
  }
  private async mix(
    prefix: string,
    head = false,
  ): Promise<{ h: GPUBuffer; inject: GPUBuffer }> {
    const c = this.c,
      gpu = this.gpu,
      n = c.hidden * c.hc,
      norm = await this.vector(prefix + "_norm.weight");
    const merged = prefix + "_down_inject.weight";
    let down: PackedMatrix, inject: PackedMatrix | undefined;
    if (merged in this.manifest.tensors) {
      const rows = this.info(merged).shape[0] - c.hc;
      down = await this.matrix(merged, undefined, 0, rows);
      inject = await this.matrix(merged, undefined, rows, c.hc);
    } else {
      down = await this.matrix(prefix + "_down.weight");
      if (!head) inject = await this.matrix(prefix + "_inject.weight");
    }
    const up = await this.matrix(prefix + "_up.weight");
    const normalized = this.buffer("hc_normalized", n),
      low = this.buffer("hc_low", down.rows),
      activated = this.buffer("hc_low_active", down.rows),
      gate = this.buffer("hc_gate", n),
      h = this.buffer("mixed", c.hidden),
      inj = this.buffer("inject", c.hc);
    gpu.begin();
    this.groupedNorm(this.x, norm, normalized);
    gpu.matmul(down, normalized, low, 1);
    this.element(0, low, low, activated, down.rows, 1, 1 / c.hc);
    gpu.matmul(up, activated, gate, 1);
    this.element(1, normalized, gate, h, c.hidden, c.hidden);
    if (inject) gpu.matmul(inject, normalized, inj, 1);
    await this.finish();
    return { h, inject: inj };
  }
  private async updatePle(token: number) {
    const c = this.c,
      p = `blk.${c.ple_layers[0]}.`,
      gpu = this.gpu,
      n = c.hidden * c.hc;
    const emb = await this.ple(token, this.position);
    if (emb.length !== c.hidden) throw Error("PLE embedding width mismatch");
    const input = this.buffer("ple_emb", c.hidden);
    gpu.device.queue.writeBuffer(input, 0, emb);
    const key = await this.matrix(p + "ple_key.weight"),
      value = await this.matrix(p + "ple_value.weight");
    const nk = await this.vector(p + "ple_norm_key.weight"),
      nq = await this.vector(p + "ple_norm_query.weight"),
      nc = await this.vector(p + "ple_norm_conv.weight"),
      conv = await this.vector(p + "ple_conv1d.weight");
    const k = this.buffer("ple_key", n),
      kn = this.buffer("ple_kn", n),
      q = this.buffer("ple_q", n),
      v = this.buffer("ple_value", c.hidden),
      gated = this.buffer("ple_gated", n),
      normal = this.buffer("ple_normal", n),
      history = this.buffer("ple_history", 9 * n);
    gpu.begin();
    gpu.matmul(key, input, k, 1);
    gpu.matmul(value, input, v, 1);
    this.groupedNorm(k, nk, kn);
    this.groupedNorm(this.x, nq, q);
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
      this.x,
      gated,
      gpu.uniform([["u", n], ["u", 4], ["u", 3], ["u", 0]]),
    ], [Math.ceil(n / 256), 1, 1]);
    await this.finish();
  }
  private async linear(i: number, h: GPUBuffer): Promise<GPUBuffer> {
    const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${i}.`;
    const fused = p + "attn_qkv_gate.weight", ba = p + "ssm_beta_alpha.weight";
    const qkv = await this.matrix(
      fused in this.manifest.tensors ? fused : p + "attn_qkv.weight",
      undefined,
      0,
      g.conv,
    );
    const z = await this.matrix(
      fused in this.manifest.tensors ? fused : p + "attn_gate.weight",
      undefined,
      fused in this.manifest.tensors ? g.conv : 0,
      g.value,
    );
    const beta = await this.matrix(
      ba in this.manifest.tensors ? ba : p + "ssm_beta.weight",
      undefined,
      0,
      c.vh,
    );
    const alpha = await this.matrix(
      ba in this.manifest.tensors ? ba : p + "ssm_alpha.weight",
      undefined,
      ba in this.manifest.tensors ? c.vh : 0,
      c.vh,
    );
    const conv = await this.vector(p + "ssm_conv1d.weight"),
      norm = await this.vector(p + "ssm_norm.weight"),
      out = await this.matrix(p + "ssm_out.weight");
    let states = this.states.get(i);
    if (!states) {
      const a = this.float(
          await this.read(p + "ssm_a", 0, this.info(p + "ssm_a").nbytes),
          this.info(p + "ssm_a").kind,
        ),
        dt = this.float(
          await this.read(
            p + "ssm_dt.bias",
            0,
            this.info(p + "ssm_dt.bias").nbytes,
          ),
          this.info(p + "ssm_dt.bias").kind,
        );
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
    const raw = this.buffer("qkv", g.conv),
      convolved = this.buffer("qkv_conv", g.conv),
      zg = this.buffer("z", g.value),
      ab = this.buffer("ab", gateStride(c.vh)),
      delta = this.buffer("delta", g.value),
      normalized = this.buffer("delta_norm", g.value),
      gated = this.buffer("delta_gated", g.value),
      output = this.buffer("block_output", c.hidden);
    gpu.begin();
    gpu.matmul(qkv, h, raw, 1);
    gpu.matmul(z, h, zg, 1);
    gpu.matmul(alpha, h, ab, 1);
    gpu.matmul(beta, h, ab, 1, { yOffset: c.vh });
    gpu.conv(raw, conv, states[0], convolved, 1, g);
    gpu.delta(convolved, ab, states[2], states[1], delta, 1, g);
    gpu.norm(delta, norm, normalized, 1, {
      size: 128,
      groups: c.vh,
      eps: c.eps,
    });
    this.element(3, normalized, zg, gated, g.value);
    gpu.matmul(out, gated, output, 1);
    await this.finish();
    return output;
  }
  private async attention(i: number, h: GPUBuffer): Promise<GPUBuffer> {
    const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${i}.`;
    const q = await this.matrix(p + "attn_q.weight"),
      k = await this.matrix(p + "attn_k.weight"),
      v = await this.matrix(p + "attn_v.weight"),
      o = await this.matrix(p + "attn_output.weight");
    const qn = await this.vector(p + "attn_q_norm.weight"),
      kn = await this.vector(p + "attn_k_norm.weight");
    let state = this.states.get(i);
    if (!state) {
      const f = Float32Array.from(
        { length: 32 },
        (_, j) => c.rope_theta ** (-2 * j / 64),
      );
      state = [
        gpu.buffer(c.context * g.kv * 4),
        gpu.buffer(c.context * g.kv * 4),
        gpu.upload(f),
      ];
      this.states.set(i, state);
    }
    const qg = this.buffer("attn_qg", 2 * g.attention),
      query = this.buffer("attn_query", g.attention),
      key = this.buffer("attn_key", g.kv),
      keyNorm = this.buffer("attn_keynorm", g.kv),
      value = this.buffer("attn_value", g.kv),
      attn = this.buffer("attn", g.attention),
      out = this.buffer("block_output", c.hidden),
      part = this.buffer("attn_part", Math.ceil(c.context / 512) * g.attention),
      ml = this.buffer("attn_ml", Math.ceil(c.context / 512) * c.heads * 2);
    gpu.begin();
    gpu.matmul(q, h, qg, 1);
    gpu.matmul(k, h, key, 1);
    gpu.matmul(v, h, value, 1);
    gpu.norm(qg, qn, query, 1, {
      size: 256,
      groups: c.heads,
      inGroup: 512,
      eps: c.eps,
    });
    gpu.norm(key, kn, keyNorm, 1, {
      size: 256,
      groups: c.kv_heads,
      eps: c.eps,
    });
    gpu.rope(query, state[2], 1, c.heads, g.attention, 256, this.position);
    gpu.rope(keyNorm, state[2], 1, c.kv_heads, g.kv, 256, this.position);
    gpu.store(keyNorm, state[0], 1, this.position, c.context, "f32", g);
    gpu.store(value, state[1], 1, this.position, c.context, "f32", g);
    gpu.attention(
      query,
      state[0],
      state[1],
      qg,
      attn,
      1,
      this.position,
      c.context,
      "f32",
      part,
      ml,
      g,
    );
    gpu.matmul(o, attn, out, 1);
    await this.finish();
    return out;
  }
  private async moe(i: number, h: GPUBuffer): Promise<GPUBuffer> {
    const c = this.c,
      gpu = this.gpu,
      p = `blk.${i}.`,
      router = await this.matrix(p + "ffn_gate_inp.weight"),
      scores = this.buffer("route_scores", c.experts);
    gpu.begin();
    gpu.matmul(router, h, scores, 1);
    await this.finish();
    const values = new Float32Array(await gpu.read(scores, c.experts * 4));
    const ids = Array.from({ length: c.experts }, (_, i) => i).sort((a, b) =>
      values[b] - values[a] || a - b
    ).slice(0, c.top_k);
    const weights = ids.map((i) => Math.exp(values[i] - values[ids[0]])),
      sum = weights.reduce((a, b) => a + b, 0);
    const out = this.buffer("moe_output", c.hidden);
    gpu.device.queue.writeBuffer(out, 0, new Float32Array(c.hidden));
    for (let j = 0; j < ids.length; j++) {
      const e = ids[j],
        gate = await this.matrix(p + "ffn_gate_exps.weight", e),
        up = await this.matrix(p + "ffn_up_exps.weight", e),
        down = await this.matrix(p + "ffn_down_exps.weight", e),
        a = this.buffer("expert_gate", gate.rows),
        b = this.buffer("expert_up", up.rows),
        result = this.buffer("expert_output", c.hidden);
      gpu.begin();
      gpu.matmul(gate, h, a, 1);
      gpu.matmul(up, h, b, 1);
      gpu.siluMul(a, b, gate.rows);
      gpu.matmul(down, b, result, 1);
      this.element(4, result, result, out, c.hidden, 1, weights[j] / sum);
      await this.finish();
    }
    const gate = await this.matrix(p + "ffn_gate_shexp.weight"),
      up = await this.matrix(p + "ffn_up_shexp.weight"),
      down = await this.matrix(p + "ffn_down_shexp.weight");
    const sgTensor = this.info(p + "ffn_gate_inp_shexp.weight");
    const sgRaw = await this.vector(p + "ffn_gate_inp_shexp.weight");
    const sg: PackedMatrix = {
      kind: "F32",
      rows: 1,
      cols: c.hidden,
      rowBytes: c.hidden * 4,
      buffer: sgRaw,
    };
    if (sgTensor.shape.reduce((a, b) => a * b, 1) !== c.hidden) {
      throw Error("Invalid shared gate");
    }
    const a = this.buffer("shared_gate", gate.rows),
      b = this.buffer("shared_up", up.rows),
      result = this.buffer("shared_output", c.hidden),
      gs = this.buffer("shared_scale", 1);
    gpu.begin();
    gpu.matmul(gate, h, a, 1);
    gpu.matmul(up, h, b, 1);
    gpu.matmul(sg, h, gs, 1);
    gpu.siluMul(a, b, gate.rows);
    gpu.matmul(down, b, result, 1);
    this.element(6, result, gs, out, c.hidden);
    await this.finish();
    return out;
  }
  async run(
    token: number,
    hidden?: Float32Array<ArrayBuffer>,
  ): Promise<Float32Array<ArrayBuffer>> {
    const c = this.c, gpu = this.gpu;
    if (
      !Number.isSafeInteger(token) || token < 0 ||
      token >= this.info("token_embd.weight").shape[0] ||
      this.position >= c.context
    ) throw Error("Invalid token or context capacity");
    if (this.first === 0) {
      const t = this.info("token_embd.weight");
      if (token >= t.shape[0]) throw Error("Token outside vocabulary");
      const row = await this.matrix("token_embd.weight", undefined, token, 1),
        id = gpu.upload(new Uint32Array([0])),
        embedding = this.buffer("embedding", c.hidden);
      gpu.begin();
      gpu.gather([{ ...row, first: 0 }], id, embedding, 1);
      this.element(5, embedding, embedding, this.x, c.hidden * c.hc, c.hidden);
      await this.finish();
      gpu.release(id);
    } else {
      if (
        !hidden || hidden.length !== c.hidden * c.hc ||
        !hidden.every(Number.isFinite)
      ) throw Error("Expected four residual streams");
      gpu.device.queue.writeBuffer(this.x, 0, hidden);
    }
    for (let i = this.first; i < this.last; i++) {
      if (c.ple_layers.includes(i)) await this.updatePle(token);
      let mix = await this.mix(`blk.${i}.hc_attn`);
      let out = c.recurrent[i]
        ? await this.linear(i, mix.h)
        : await this.attention(i, mix.h);
      gpu.begin();
      this.element(
        2,
        out,
        mix.inject,
        this.x,
        c.hidden * c.hc,
        c.hidden,
        1 / c.hc,
      );
      await this.finish();
      mix = await this.mix(`blk.${i}.hc_ffn`);
      out = await this.moe(i, mix.h);
      gpu.begin();
      this.element(
        2,
        out,
        mix.inject,
        this.x,
        c.hidden * c.hc,
        c.hidden,
        1 / c.hc,
      );
      await this.finish();
      if (this.onLayer) {
        await this.onLayer(
          i,
          this.position,
          new Float32Array(await gpu.read(this.x, c.hidden * c.hc * 4)),
        );
      }
    }
    this.position++;
    if (this.last < c.layers) {
      return this.checked(
        new Float32Array(await gpu.read(this.x, c.hidden * c.hc * 4)),
      );
    }
    const mix = await this.mix("output_hc", true),
      name = "output.weight" in this.manifest.tensors
        ? "output.weight"
        : "token_embd.weight",
      vocab = this.info(name).shape[0],
      logits = this.buffer("logits", vocab),
      chunks: { start: number; weight: PackedMatrix }[] = [];
    for (let start = 0; start < vocab; start += 2048) {
      const rows = Math.min(2048, vocab - start);
      chunks.push({
        start,
        weight: await this.matrix(name, undefined, start, rows),
      });
    }
    // Keep every head chunk on the GPU until the complete vocabulary is ready.
    // Reading each 2,048-row chunk separately creates 122 host/GPU barriers.
    gpu.begin();
    for (const { start, weight } of chunks) {
      gpu.matmul(weight, mix.h, logits, 1, { yStride: vocab, rowBase: start });
    }
    await this.finish();
    return this.checked(new Float32Array(await gpu.read(logits, vocab * 4)));
  }
  destroy() {
    for (const b of this.buffers.values()) this.gpu.release(b);
    for (const w of this.matrices.values()) this.gpu.release(w.buffer);
    for (const b of this.vectors.values()) this.gpu.release(b);
    for (const s of this.states.values()) {
      for (const b of s) this.gpu.release(b);
    }
    this.expertCache.clear();
    this.buffers.clear();
    this.matrices.clear();
    this.vectors.clear();
    this.states.clear();
  }
}
