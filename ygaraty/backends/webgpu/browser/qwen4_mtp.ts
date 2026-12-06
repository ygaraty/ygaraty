// Qwen4-35B-A3B Native MTP (Multi-Token Prediction) sidecar head (blk.40).
// Runs on the same C/wgpu Gpu instance as the final Qwen4 stage.
import { Gpu, qwenGeometry } from "./qwen35_gpu.mjs";
import type { QwenGeometry } from "./qwen35_gpu.mjs";
import type { BufferBinding, PackedKind, PackedMatrix } from "./webgpu_kernels.mjs";
import { isPackedKind } from "./webgpu_kernels.mjs";
import { ExpertCache } from "./qwen4_cache.mjs";
import type { Qwen4Tensor } from "./qwen4_gpu.mjs";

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
 if(p.mode==4u){y[i]+=a[i]*p.scale;}
 if(p.mode==6u){y[i]+=a[i]*sig(b[0]);}
}`;

// Build [4, 2*hidden] where row s = [e_norm (hidden), h_norm[s] (hidden)].
const MTP_CONCAT = /* wgsl */ `
struct P { hidden:u32, hc:u32, p0:u32, p1:u32 };
@group(0) @binding(0) var<storage,read> e:array<f32>;
@group(0) @binding(1) var<storage,read> h:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x; let total=p.hc*p.hidden*2u; if(i>=total){return;}
 let s=i/(p.hidden*2u); let c=i%(p.hidden*2u);
 if(c<p.hidden){ y[i]=e[c]; } else { y[i]=h[s*p.hidden+(c-p.hidden)]; }
}`;

export interface MtpManifest {
  path: string;
  config: {
    hidden: number;
    hc: number;
    eps: number;
    heads: number;
    kv_heads: number;
    head_dim: number;
    rope_dims: number;
    rope_theta: number;
    experts: number;
    top_k: number;
    context: number;
    layer: number;
  };
  tensors: Record<string, Qwen4Tensor>;
}

export class Qwen4MtpHead {
  readonly gpu: Gpu;
  readonly c: MtpManifest["config"];
  readonly g: QwenGeometry;
  readonly res: GPUBuffer;
  private manifest: MtpManifest;
  private file: Deno.FsFile;
  private matrices = new Map<string, PackedMatrix>();
  private vectors = new Map<string, GPUBuffer>();
  private buffers = new Map<string, GPUBuffer>();
  private expertCache: ExpertCache;
  private kvState?: GPUBuffer[];
  private headChunks?: { start: number; weight: PackedMatrix }[];
  position = 0;

  constructor(gpu: Gpu, manifest: MtpManifest, expertCacheBytes = 512 << 20) {
    this.gpu = gpu;
    this.manifest = manifest;
    this.c = manifest.config;
    this.file = Deno.openSync(manifest.path, { read: true });
    this.expertCache = new ExpertCache(expertCacheBytes, (b) => gpu.release(b));
    this.g = qwenGeometry({
      layers: 40,
      attention_heads: this.c.heads,
      attention_kv_heads: this.c.kv_heads,
      linear_k_heads: 16,
      linear_v_heads: 32,
    });
    this.res = this.buffer("mtp_res", this.c.hidden * this.c.hc);
  }

  private buffer(key: string, n: number) {
    let b = this.buffers.get(key);
    if (!b) {
      b = this.gpu.buffer(n * 4);
      this.buffers.set(key, b);
    }
    return b;
  }

  private info(name: string) {
    const t = this.manifest.tensors[name];
    if (!t) throw Error(`Missing MTP tensor ${name}`);
    return t;
  }

  private readSync(name: string, offset: number, length: number): Uint8Array<ArrayBuffer> {
    const t = this.info(name);
    this.file.seekSync(t.offset + offset, Deno.SeekMode.Start);
    const data = new Uint8Array(length);
    let at = 0;
    while (at < length) {
      const n = this.file.readSync(data.subarray(at));
      if (n === null || n === 0) throw Error("Short MTP tensor read");
      at += n;
    }
    return data;
  }

  private vector(name: string) {
    let b = this.vectors.get(name);
    if (b) return b;
    const t = this.info(name);
    const raw = this.readSync(name, 0, t.nbytes);
    b = this.gpu.upload(new Float32Array(raw.buffer));
    this.vectors.set(name, b);
    return b;
  }

  private matrix(name: string, expert?: number, first = 0, count?: number): PackedMatrix {
    const key = `${name}:${expert ?? ""}:${first}:${count ?? ""}`;
    if (expert === undefined && this.matrices.has(key)) return this.matrices.get(key)!;
    if (expert !== undefined) {
      const cached = this.expertCache.get(key);
      if (cached) return cached;
    }
    const t = this.info(name), cols = t.shape.at(-1)!, total = t.shape.at(-2)!;
    const rows = count ?? total;
    const raw = this.readSync(name, ((expert ?? 0) * total + first) * t.row_bytes, rows * t.row_bytes);
    if (!isPackedKind(t.kind)) throw Error(`Unsupported MTP kind ${t.kind}`);
    const m: PackedMatrix = {
      kind: t.kind as PackedKind,
      rows,
      cols,
      rowBytes: t.row_bytes,
      buffer: this.gpu.upload(raw),
    };
    if (expert === undefined) this.matrices.set(key, m);
    else this.expertCache.stage(key, m);
    return m;
  }

  private element(mode: number, a: BufferBinding, b: BufferBinding, y: BufferBinding, n: number, width = 1, scale = 1) {
    const u = this.gpu.uniform([
      ["u", n], ["u", width], ["u", this.c.hc], ["u", mode],
      ["f", scale], ["f", 0], ["f", 0], ["f", 0],
      ["f", 0], ["f", 0], ["f", 0], ["f", 0],
    ]);
    this.gpu.dispatch("mtp_element", ELEMENT, [a, b, y, u], [Math.ceil(n / 256), 1, 1]);
  }

  private groupedNorm(x: BufferBinding, w: GPUBuffer, y: GPUBuffer) {
    const c = this.c;
    this.gpu.norm(x, w, y, 1, {
      size: c.hidden,
      groups: c.hc,
      weightGroupStride: c.hidden,
      eps: c.eps,
    });
  }

  private async mix(prefix: string, x: BufferBinding, head = false) {
    const c = this.c, gpu = this.gpu, n = c.hidden * c.hc;
    const norm = this.vector(prefix + "_norm.weight");
    const merged = prefix + "_down_inject.weight";
    let down: PackedMatrix, inject: PackedMatrix | undefined;
    if (merged in this.manifest.tensors) {
      const rows = this.info(merged).shape[0] - c.hc;
      down = this.matrix(merged, undefined, 0, rows);
      inject = this.matrix(merged, undefined, rows, c.hc);
    } else {
      down = this.matrix(prefix + "_down.weight");
      if (!head) inject = this.matrix(prefix + "_inject.weight");
    }
    const up = this.matrix(prefix + "_up.weight");
    const normalized = this.buffer("mtp_hc_norm", n),
      low = this.buffer("mtp_hc_low", down.rows),
      activated = this.buffer("mtp_hc_act", down.rows),
      gate = this.buffer("mtp_hc_gate", n),
      h = this.buffer("mtp_mixed", c.hidden),
      inj = this.buffer("mtp_inject", c.hc);
    gpu.begin();
    this.groupedNorm(x, norm, normalized);
    gpu.matmul(down, normalized, low, 1);
    this.element(0, low, low, activated, down.rows, 1, 1 / c.hc);
    gpu.matmul(up, activated, gate, 1);
    this.element(1, normalized, gate, h, c.hidden, c.hidden);
    if (inject) gpu.matmul(inject, normalized, inj, 1);
    await gpu.end();
    return { h, inject: inj };
  }

  private ensureKv() {
    if (this.kvState) return this.kvState;
    const c = this.c, g = this.g, gpu = this.gpu;
    const f = Float32Array.from({ length: 32 }, (_, j) => c.rope_theta ** (-2 * j / 64));
    this.kvState = [
      gpu.buffer(c.context * g.kv * 4),
      gpu.buffer(c.context * g.kv * 4),
      gpu.upload(f),
    ];
    return this.kvState;
  }

  private ensureHeadChunks() {
    if (this.headChunks) return this.headChunks;
    const name = "output.weight", vocab = this.info(name).shape[0];
    this.headChunks = [];
    for (let start = 0; start < vocab; start += 2048) {
      const rows = Math.min(2048, vocab - start);
      this.headChunks.push({ start, weight: this.matrix(name, undefined, start, rows) });
    }
    return this.headChunks;
  }

  /** Run one MTP step at `pos` given next `token` and previous 4-stream `hBuf`.
   *  Writes new 4-stream residual to `this.res` and returns drafted next token if `select` is true.
   */
  async step(token: number, hBuf: BufferBinding, pos: number, select = true): Promise<number> {
    const c = this.c, g = this.g, gpu = this.gpu, p = `blk.${c.layer}.`;
    const n = c.hidden * c.hc;

    // 1. Embed token + enorm + hnorm + concat + eh_proj
    const tokRow = this.matrix("token_embd.weight", undefined, token, 1);
    const tokId = gpu.upload(new Uint32Array([0]));
    const emb = this.buffer("mtp_emb", c.hidden);
    const eNorm = this.buffer("mtp_enorm", c.hidden);
    const hNorm = this.buffer("mtp_hnorm", n);
    const eh = this.buffer("mtp_eh", n * 2);
    const wEnorm = this.vector(p + "nextn.enorm.weight");
    const wHnorm = this.vector(p + "nextn.hnorm.weight");
    const wEhProj = this.matrix(p + "nextn.eh_proj.weight");

    gpu.begin();
    gpu.gather([{ ...tokRow, first: 0 }], tokId, emb, 1);
    gpu.norm(emb, wEnorm, eNorm, 1, { size: c.hidden, eps: c.eps });
    this.groupedNorm(hBuf, wHnorm, hNorm);
    gpu.dispatch("mtp_concat", MTP_CONCAT, [
      eNorm, hNorm, eh,
      gpu.uniform([["u", c.hidden], ["u", c.hc], ["u", 0], ["u", 0]]),
    ], [Math.ceil((n * 2) / 256), 1, 1]);
    gpu.matmul(wEhProj, eh, this.res, c.hc);
    await gpu.end();
    gpu.release(tokId);

    // 2. Full attention block (blk.40)
    const attnMix = await this.mix(p + "hc_attn", this.res);
    const q = this.matrix(p + "attn_q.weight"),
      k = this.matrix(p + "attn_k.weight"),
      v = this.matrix(p + "attn_v.weight"),
      o = this.matrix(p + "attn_output.weight"),
      qn = this.vector(p + "attn_q_norm.weight"),
      kn = this.vector(p + "attn_k_norm.weight"),
      kv = this.ensureKv();
    const qg = this.buffer("mtp_qg", 2 * g.attention),
      query = this.buffer("mtp_q", g.attention),
      key = this.buffer("mtp_k", g.kv),
      keyNorm = this.buffer("mtp_kn", g.kv),
      value = this.buffer("mtp_v", g.kv),
      attn = this.buffer("mtp_attn", g.attention),
      attnOut = this.buffer("mtp_out", c.hidden),
      part = this.buffer("mtp_part", Math.ceil(c.context / 512) * g.attention),
      ml = this.buffer("mtp_ml", Math.ceil(c.context / 512) * c.heads * 2);

    gpu.begin();
    gpu.matmul(q, attnMix.h, qg, 1);
    gpu.matmul(k, attnMix.h, key, 1);
    gpu.matmul(v, attnMix.h, value, 1);
    gpu.norm(qg, qn, query, 1, { size: 256, groups: c.heads, inGroup: 512, eps: c.eps });
    gpu.norm(key, kn, keyNorm, 1, { size: 256, groups: c.kv_heads, eps: c.eps });
    gpu.rope(query, kv[2], 1, c.heads, g.attention, 256, pos);
    gpu.rope(keyNorm, kv[2], 1, c.kv_heads, g.kv, 256, pos);
    gpu.store(keyNorm, kv[0], 1, pos, c.context, "f32", g);
    gpu.store(value, kv[1], 1, pos, c.context, "f32", g);
    gpu.attention(query, kv[0], kv[1], qg, attn, 1, pos, c.context, "f32", part, ml, g);
    gpu.matmul(o, attn, attnOut, 1);
    this.element(2, attnOut, attnMix.inject, this.res, n, c.hidden, 1 / c.hc);
    await gpu.end();

    // 3. MoE block (blk.40) - Q4_0 GPU-cached experts + shared expert
    const ffnMix = await this.mix(p + "hc_ffn", this.res);
    const router = this.matrix(p + "ffn_gate_inp.weight");
    const scores = this.buffer("mtp_scores", c.experts);
    gpu.begin();
    gpu.matmul(router, ffnMix.h, scores, 1);
    await gpu.end();
    const values = new Float32Array(await gpu.read(scores, c.experts * 4));
    const ids = Array.from({ length: c.experts }, (_, idx) => idx)
      .sort((a, b) => values[b] - values[a] || a - b)
      .slice(0, c.top_k);
    const weights = ids.map((idx) => Math.exp(values[idx] - values[ids[0]]));
    const sum = weights.reduce((a, b) => a + b, 0);

    const moeOut = this.buffer("mtp_moe_out", c.hidden);
    gpu.device.queue.writeBuffer(moeOut, 0, new Float32Array(c.hidden));

    // Load all 8 experts (cached in 512 MiB GPU LRU) and run in ONE command buffer!
    const expOps = ids.map((e, j) => ({
      gate: this.matrix(p + "ffn_gate_exps.weight", e),
      up: this.matrix(p + "ffn_up_exps.weight", e),
      down: this.matrix(p + "ffn_down_exps.weight", e),
      scale: weights[j] / sum,
    }));
    const sGate = this.matrix(p + "ffn_gate_shexp.weight"),
      sUp = this.matrix(p + "ffn_up_shexp.weight"),
      sDown = this.matrix(p + "ffn_down_shexp.weight"),
      sgRaw = this.vector(p + "ffn_gate_inp_shexp.weight"),
      sg: PackedMatrix = { kind: "F32", rows: 1, cols: c.hidden, rowBytes: c.hidden * 4, buffer: sgRaw };
    const ea = this.buffer("mtp_ea", expOps[0].gate.rows),
      eb = this.buffer("mtp_eb", expOps[0].up.rows),
      er = this.buffer("mtp_er", c.hidden),
      gs = this.buffer("mtp_gs", 1);

    gpu.begin();
    for (const op of expOps) {
      gpu.matmul(op.gate, ffnMix.h, ea, 1);
      gpu.matmul(op.up, ffnMix.h, eb, 1);
      gpu.siluMul(ea, eb, op.gate.rows);
      gpu.matmul(op.down, eb, er, 1);
      this.element(4, er, er, moeOut, c.hidden, 1, op.scale);
    }
    gpu.matmul(sGate, ffnMix.h, ea, 1);
    gpu.matmul(sUp, ffnMix.h, eb, 1);
    gpu.matmul(sg, ffnMix.h, gs, 1);
    gpu.siluMul(ea, eb, sGate.rows);
    gpu.matmul(sDown, eb, er, 1);
    this.element(6, er, gs, moeOut, c.hidden);
    this.element(2, moeOut, ffnMix.inject, this.res, n, c.hidden, 1 / c.hc);
    await gpu.end();
    this.expertCache.submitted();

    this.position = pos + 1;
    if (!select) return -1;

    // 4. Head mix + Q4_0 output projection + GPU argmax
    const headMix = await this.mix(p + "nextn.hc_head", this.res, true);
    const vocab = this.info("output.weight").shape[0];
    const logits = this.buffer("mtp_logits", vocab);
    const selected = this.buffer("mtp_sel", 1);
    const chunks = this.ensureHeadChunks();
    gpu.begin();
    for (const { start, weight } of chunks) {
      gpu.matmul(weight, headMix.h, logits, 1, { yStride: vocab, rowBase: start });
    }
    gpu.argmax(logits, selected, vocab);
    await gpu.end();
    const top = new Uint32Array((await gpu.read(selected, 4)).buffer)[0];
    return top;
  }

  reset() {
    this.position = 0;
  }

  destroy() {
    this.file.close();
    for (const b of this.buffers.values()) this.gpu.release(b);
    for (const m of this.matrices.values()) this.gpu.release(m.buffer);
    for (const b of this.vectors.values()) this.gpu.release(b);
    if (this.kvState) for (const b of this.kvState) this.gpu.release(b);
    this.expertCache.clear();
  }
}
