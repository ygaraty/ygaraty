// DFlash2 speculative drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2).
// Runs a 5-layer causal GQA block-diffusion drafter with 2-tap dynamic convolutions
// (dfconv) and a host-side pairwise codebook path selector on top of WebGPU Q8_0 GEMV.
//
// Design & validation notes adapted from JustVugg/colibri v2.4.0 (credit: KairaCode
// for strict config/target-layer validation and causal DFlash2; Anionex for Qwen4
// next_layer_mix feature tap convention).

import type { Gpu } from "./qwen35_gpu.mjs";
import type { PackedMatrix } from "./webgpu_kernels.mjs";

export interface DFlashRawConfig {
  hidden_size: number;
  vocab_size: number;
  num_hidden_layers: number;
  intermediate_size: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim?: number;
  rms_norm_eps?: number;
  rope_theta?: number;
  is_causal?: boolean;
  sliding_window?: number | null;
  block_size?: number;
  dflash_config?: {
    block_size?: number;
    target_layer_ids?: number[];
    mask_token_id?: number;
    conv_kernel_size?: number;
    conv_group_size?: number;
    selector_rank?: number;
    selector_top_k?: number;
    output_multiplier?: number;
  };
}

export interface DFlashConfig {
  hidden: number;
  vocab: number;
  layers: number;
  inter: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  eps: number;
  ropeTheta: number;
  causal: boolean;
  slidingWindow: number;
  blockSize: number;
  targetLayerIds: number[];
  maskTokenId: number;
  convGroupSize: number;
  convGroups: number;
  selectorRank: number;
  selectorTopK: number;
}

function isPosInt(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v > 0 && v <= 0x7fffffff;
}

export function validateDFlashConfig(
  raw: DFlashRawConfig,
  targetHidden: number,
  targetVocab: number,
  targetLayers: number,
  stageFirst: number,
  stageLast: number,
): DFlashConfig {
  const dc = raw.dflash_config;
  if (!dc || !Array.isArray(dc.target_layer_ids) || dc.target_layer_ids.length === 0) {
    throw Error("DFlash2 config missing dflash_config.target_layer_ids");
  }
  const hidden = raw.hidden_size;
  const vocab = raw.vocab_size;
  const layers = raw.num_hidden_layers;
  const inter = raw.intermediate_size;
  const heads = raw.num_attention_heads;
  const kvHeads = raw.num_key_value_heads;
  const headDim = raw.head_dim ?? Math.floor(hidden / heads);
  const blockSize = dc.block_size ?? raw.block_size ?? 8;
  const maskTokenId = dc.mask_token_id;
  const convGroupSize = dc.conv_group_size ?? 16;
  const selectorRank = dc.selector_rank ?? 256;
  const selectorTopK = dc.selector_top_k ?? 16;
  const slidingWindow = raw.sliding_window && raw.sliding_window > 0 ? raw.sliding_window : 2048;

  if (
    !isPosInt(hidden) || !isPosInt(vocab) || !isPosInt(layers) || !isPosInt(inter) ||
    !isPosInt(heads) || !isPosInt(kvHeads) || !isPosInt(headDim) ||
    !isPosInt(blockSize) || !isPosInt(convGroupSize) || !isPosInt(selectorRank) ||
    !isPosInt(selectorTopK) || !isPosInt(slidingWindow) ||
    typeof maskTokenId !== "number" || !Number.isInteger(maskTokenId) || maskTokenId < 0 || maskTokenId >= vocab
  ) {
    throw Error("DFlash2 config contains invalid non-positive or non-integer dimensions");
  }
  if (hidden !== targetHidden) {
    throw Error(`DFlash2 hidden_size ${hidden} != target hidden ${targetHidden}`);
  }
  if (vocab !== targetVocab) {
    throw Error(`DFlash2 vocab_size ${vocab} != target vocab ${targetVocab}`);
  }
  if (heads % kvHeads !== 0 || hidden % convGroupSize !== 0 || hidden % 32 !== 0 || inter % 32 !== 0) {
    throw Error("DFlash2 head/group/block alignment mismatch");
  }
  if (blockSize < 2 || blockSize > 16 || selectorTopK > 32) {
    throw Error(`DFlash2 unsupported block_size=${blockSize} or selector_top_k=${selectorTopK}`);
  }
  const seen = new Set<number>();
  for (const id of dc.target_layer_ids) {
    if (typeof id !== "number" || !Number.isInteger(id) || id < 0 || id >= targetLayers - 1) {
      throw Error(`DFlash2 target_layer_id ${id} out of valid range [0, ${targetLayers - 2}]`);
    }
    if (seen.has(id)) {
      throw Error(`DFlash2 duplicate target_layer_id ${id}`);
    }
    seen.add(id);
    // Qwen4 causal DFlash2 taps the next layer's attention input mix (layer id + 1).
    if (id + 1 < stageFirst || id + 1 >= stageLast) {
      throw Error(`DFlash2 tap layer ${id + 1} outside local stage [${stageFirst}, ${stageLast})`);
    }
  }
  return {
    hidden,
    vocab,
    layers,
    inter,
    heads,
    kvHeads,
    headDim,
    eps: raw.rms_norm_eps ?? 1e-6,
    ropeTheta: raw.rope_theta ?? 10_000_000,
    causal: raw.is_causal ?? true,
    slidingWindow,
    blockSize,
    targetLayerIds: [...dc.target_layer_ids],
    maskTokenId,
    convGroupSize,
    convGroups: hidden / convGroupSize,
    selectorRank,
    selectorTopK,
  };
}

// Fast IEEE-754 float32 <-> float16 conversion for Q8_0 scales and BF16 decode.
const f32Arr = new Float32Array(1);
const u32Arr = new Uint32Array(f32Arr.buffer);

function bf16ToF32(h: number): number {
  u32Arr[0] = (h & 0xffff) << 16;
  return f32Arr[0];
}

function f32ToF16(val: number): number {
  f32Arr[0] = val;
  const x = u32Arr[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 112;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function f16ToF32(h: number): number {
  const s = (h & 0x8000) << 16;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) {
    if (m === 0) { u32Arr[0] = s; return f32Arr[0]; }
    return (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024);
  }
  if (e === 31) { u32Arr[0] = s | 0x7f800000 | (m << 13); return f32Arr[0]; }
  u32Arr[0] = s | ((e + 112) << 23) | (m << 13);
  return f32Arr[0];
}

function quantizeBf16ToQ8_0(bf16: Uint16Array, rows: number, cols: number): Uint8Array<ArrayBuffer> {
  if (cols % 32 !== 0) throw Error(`Q8_0 requires cols % 32 == 0, got ${cols}`);
  const blocksPerRow = cols / 32;
  const rowBytes = blocksPerRow * 34;
  const padded = (rows * rowBytes + 3) & ~3;
  const out = new Uint8Array(new ArrayBuffer(padded));
  const dv = new DataView(out.buffer);
  const tmp = new Float32Array(32);
  for (let r = 0; r < rows; r++) {
    const srcRow = r * cols;
    const dstRow = r * rowBytes;
    for (let b = 0; b < blocksPerRow; b++) {
      let amax = 0;
      const sOff = srcRow + b * 32;
      for (let i = 0; i < 32; i++) {
        const v = bf16ToF32(bf16[sOff + i]);
        tmp[i] = v;
        const a = Math.abs(v);
        if (a > amax) amax = a;
      }
      const d16 = f32ToF16(amax / 127);
      const d32 = f16ToF32(d16);
      const inv = d32 > 0 ? 1 / d32 : 0;
      const dOff = dstRow + b * 34;
      dv.setUint16(dOff, d16, true);
      for (let i = 0; i < 32; i++) {
        let q = Math.round(tmp[i] * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        out[dOff + 2 + i] = q & 0xff;
      }
    }
  }
  return out;
}

interface SafetensorEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

class SafetensorsReader {
  private file: Deno.FsFile;
  private dataStart: number;
  private header: Record<string, SafetensorEntry>;

  constructor(path: string) {
    this.file = Deno.openSync(path, { read: true });
    const lenBuf = new Uint8Array(8);
    this.readExact(0, lenBuf);
    const hLen = Number(new DataView(lenBuf.buffer).getBigUint64(0, true));
    if (!Number.isSafeInteger(hLen) || hLen <= 0 || hLen > 64 * 1024 * 1024) {
      this.file.close();
      throw Error("Invalid safetensors header length");
    }
    const hBuf = new Uint8Array(hLen);
    this.readExact(8, hBuf);
    this.header = JSON.parse(new TextDecoder().decode(hBuf));
    this.dataStart = 8 + hLen;
  }

  private readExact(offset: number, out: Uint8Array) {
    this.file.seekSync(offset, Deno.SeekMode.Start);
    let at = 0;
    while (at < out.length) {
      const n = this.file.readSync(out.subarray(at));
      if (n === null || n === 0) throw Error("Unexpected EOF reading safetensors");
      at += n;
    }
  }

  readBf16(name: string, expectedShape: number[]): Uint16Array {
    const e = this.header[name];
    if (!e) throw Error(`Missing DFlash2 tensor ${name}`);
    if (e.dtype !== "BF16") throw Error(`Expected BF16 for ${name}, got ${e.dtype}`);
    if (e.shape.length !== expectedShape.length || e.shape.some((v, i) => v !== expectedShape[i])) {
      throw Error(`Shape mismatch for ${name}: got [${e.shape}], expected [${expectedShape}]`);
    }
    const [o0, o1] = e.data_offsets;
    const raw = new Uint8Array(new ArrayBuffer(o1 - o0));
    this.readExact(this.dataStart + o0, raw);
    return new Uint16Array(raw.buffer);
  }

  readF32(name: string, expectedShape: number[]): Float32Array<ArrayBuffer> {
    const bf = this.readBf16(name, expectedShape);
    const out = new Float32Array(new ArrayBuffer(bf.length * 4));
    for (let i = 0; i < bf.length; i++) out[i] = bf16ToF32(bf[i]);
    return out;
  }

  close() {
    this.file.close();
  }
}

// ---- WGSL Shaders ----

const DF_TAP_COPY = /* wgsl */ `
struct P { count: u32, D: u32, nt: u32, tapIdx: u32 }
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let total = p.count * p.D;
  if (i >= total) { return; }
  let r = i / p.D;
  let c = i % p.D;
  dst[(r * p.nt + p.tapIdx) * p.D + c] = src[i];
}
`;

const DF_CONV = /* wgsl */ `
struct P { rows: u32, D: u32, gs: u32, kpOff: u32, baseOff: u32, G: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> kp: array<f32>;
@group(0) @binding(2) var<storage, read> baseW: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let total = p.rows * p.D;
  if (i >= total) { return; }
  let r = i / p.D;
  let c = i % p.D;
  let g = c / p.gs;
  let kpBase = r * (4u * p.G) + p.kpOff + g;
  let k0 = baseW[p.baseOff + c] + kp[kpBase];
  let k1 = baseW[p.baseOff + p.D + c] + kp[kpBase + p.G];
  let xv = x[i];
  let xp = select(0.0, x[(r - 1u) * p.D + c], r > 0u);
  y[i] = k0 * xv + k1 * xp;
}
`;

const DF_ROPE = /* wgsl */ `
struct P { rows: u32, heads: u32, hd: u32, pos0: u32, theta: f32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let half = p.hd >> 1u;
  let total = p.rows * p.heads * half;
  let idx = id.x;
  if (idx >= total) { return; }
  let j = idx % half;
  let rh = idx / half;
  let h = rh % p.heads;
  let r = rh / p.heads;
  let pos = f32(p.pos0 + r);
  let inv = pow(p.theta, -2.0 * f32(j) / f32(p.hd));
  let ang = pos * inv;
  let c = cos(ang);
  let s = sin(ang);
  let base = (r * p.heads + h) * p.hd;
  let a = x[base + j];
  let b = x[base + half + j];
  x[base + j] = a * c - b * s;
  x[base + half + j] = a * s + b * c;
}
`;

const DF_KV_STORE = /* wgsl */ `
struct P { rows: u32, kvHeads: u32, hd: u32, cap: u32, pos0: u32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<storage, read> kIn: array<f32>;
@group(0) @binding(1) var<storage, read> vIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(3) var<storage, read_write> vCache: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let total = p.rows * p.kvHeads * p.hd;
  if (i >= total) { return; }
  let d = i % p.hd;
  let rh = i / p.hd;
  let h = rh % p.kvHeads;
  let r = rh / p.kvHeads;
  let slot = (p.pos0 + r) % p.cap;
  let dst = (h * p.cap + slot) * p.hd + d;
  kCache[dst] = kIn[i];
  vCache[dst] = vIn[i];
}
`;

const DF_CAUSAL_ATTN = /* wgsl */ `
struct P { rows: u32, heads: u32, kvHeads: u32, hd: u32, cap: u32, pos0: u32, causal: u32, scale: f32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kCache: array<f32>;
@group(0) @binding(2) var<storage, read> vCache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> qShared: array<f32, 128>;
var<workgroup> scores: array<f32, 2048>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let h = wg.x;
  let r = wg.y;
  let tid = li.x;
  let kvh = h / (p.heads / p.kvHeads);
  let qBase = (r * p.heads + h) * p.hd;
  if (tid < p.hd) { qShared[tid] = q[qBase + tid]; }
  workgroupBarrier();
  let endPos = select(p.pos0 + p.rows - 1u, p.pos0 + r, p.causal != 0u);
  let startPos = select(0u, endPos + 1u - p.cap, endPos + 1u > p.cap);
  let len = endPos - startPos + 1u;
  var localMax = -1e30;
  for (var t = tid; t < len; t += 128u) {
    let slot = (startPos + t) % p.cap;
    let kBase = (kvh * p.cap + slot) * p.hd;
    var dot = 0.0;
    for (var d = 0u; d < p.hd; d++) { dot += qShared[d] * kCache[kBase + d]; }
    let sc = dot * p.scale;
    scores[t] = sc;
    localMax = max(localMax, sc);
  }
  red[tid] = localMax;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) {
    if (tid < st) { red[tid] = max(red[tid], red[tid + st]); }
    workgroupBarrier();
  }
  let maxVal = red[0];
  var localSum = 0.0;
  for (var t = tid; t < len; t += 128u) {
    let e = exp(scores[t] - maxVal);
    scores[t] = e;
    localSum += e;
  }
  red[tid] = localSum;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st >>= 1u) {
    if (tid < st) { red[tid] += red[tid + st]; }
    workgroupBarrier();
  }
  let invSum = 1.0 / red[0];
  if (tid < p.hd) {
    var acc = 0.0;
    for (var t = 0u; t < len; t++) {
      let slot = (startPos + t) % p.cap;
      acc += scores[t] * vCache[(kvh * p.cap + slot) * p.hd + tid];
    }
    out[qBase + tid] = acc * invSum;
  }
}
`;

const DF_ADD = /* wgsl */ `
struct P { n: u32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.n) { a[id.x] += b[id.x]; }
}
`;

const DF_TOPK_PASS1 = /* wgsl */ `
struct P { V: u32, K: u32, splits: u32, _0: u32 }
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> sc: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
var<workgroup> st: array<u32, 256>;
var<workgroup> win: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = wg.x;
  let g = wg.y;
  let tid = li.x;
  let per = (p.V + p.splits - 1u) / p.splits;
  let lo = g * per;
  let hi = min(p.V, lo + per);
  var lv: array<f32, 16>;
  var lidx: array<u32, 16>;
  var m = 0u;
  let rowOff = r * p.V;
  for (var i = lo + tid; i < hi; i += 256u) {
    let x = logits[rowOff + i];
    if (m == p.K && (x < lv[p.K - 1u] || (x == lv[p.K - 1u] && i >= lidx[p.K - 1u]))) { continue; }
    var at = select(p.K - 1u, m, m < p.K);
    if (m < p.K) { m++; }
    while (at > 0u && (x > lv[at - 1u] || (x == lv[at - 1u] && i < lidx[at - 1u]))) {
      lv[at] = lv[at - 1u];
      lidx[at] = lidx[at - 1u];
      at--;
    }
    lv[at] = x;
    lidx[at] = i;
  }
  let outBase = (r * p.splits + g) * (2u * p.K);
  var head = 0u;
  for (var k = 0u; k < p.K; k++) {
    sv[tid] = select(-1e30, lv[head], head < m);
    si[tid] = select(0x7fffffffu, lidx[head], head < m);
    st[tid] = tid;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off >>= 1u) {
      if (tid < off) {
        let a = sv[tid + off]; let ia = si[tid + off];
        let b = sv[tid]; let ib = si[tid];
        if (a > b || (a == b && ia < ib)) {
          sv[tid] = a; si[tid] = ia; st[tid] = st[tid + off];
        }
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      sc[outBase + k] = sv[0];
      sc[outBase + p.K + k] = bitcast<f32>(si[0]);
      win = st[0];
    }
    workgroupBarrier();
    if (tid == win) { head++; }
    workgroupBarrier();
  }
}
`;

const DF_TOPK_PASS2 = /* wgsl */ `
struct P { V: u32, K: u32, splits: u32, _0: u32 }
@group(0) @binding(0) var<storage, read> sc: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
var<workgroup> st: array<u32, 256>;
var<workgroup> win: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = wg.x;
  let tid = li.x;
  let n = p.splits * p.K;
  let rowOff = r * p.splits * (2u * p.K);
  var lv: array<f32, 16>;
  var lidx: array<u32, 16>;
  var m = 0u;
  for (var i = tid; i < n; i += 256u) {
    let g = i / p.K;
    let kk = i % p.K;
    let x = sc[rowOff + g * (2u * p.K) + kk];
    let c = bitcast<u32>(sc[rowOff + g * (2u * p.K) + p.K + kk]);
    if (m == p.K && (x < lv[p.K - 1u] || (x == lv[p.K - 1u] && c >= lidx[p.K - 1u]))) { continue; }
    var at = select(p.K - 1u, m, m < p.K);
    if (m < p.K) { m++; }
    while (at > 0u && (x > lv[at - 1u] || (x == lv[at - 1u] && c < lidx[at - 1u]))) {
      lv[at] = lv[at - 1u];
      lidx[at] = lidx[at - 1u];
      at--;
    }
    lv[at] = x;
    lidx[at] = c;
  }
  let outBase = r * (2u * p.K);
  var head = 0u;
  for (var k = 0u; k < p.K; k++) {
    sv[tid] = select(-1e30, lv[head], head < m);
    si[tid] = select(0x7fffffffu, lidx[head], head < m);
    st[tid] = tid;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off >>= 1u) {
      if (tid < off) {
        let a = sv[tid + off]; let ia = si[tid + off];
        let b = sv[tid]; let ib = si[tid];
        if (a > b || (a == b && ia < ib)) {
          sv[tid] = a; si[tid] = ia; st[tid] = st[tid + off];
        }
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      out[outBase + k] = sv[0];
      out[outBase + p.K + k] = bitcast<f32>(si[0]);
      win = st[0];
    }
    workgroupBarrier();
    if (tid == win) { head++; }
    workgroupBarrier();
  }
}
`;

interface DFlashLayerWeights {
  ln1: GPUBuffer;
  ln2: GPUBuffer;
  qNorm: GPUBuffer;
  kNorm: GPUBuffer;
  attnConvBase: GPUBuffer;
  mlpConvBase: GPUBuffer;
  attnConvProj: PackedMatrix;
  mlpConvProj: PackedMatrix;
  q: PackedMatrix;
  k: PackedMatrix;
  v: PackedMatrix;
  o: PackedMatrix;
  gate: PackedMatrix;
  up: PackedMatrix;
  down: PackedMatrix;
  kCache: GPUBuffer;
  vCache: GPUBuffer;
}

export interface DFlashTargetHooks {
  embedRow: (token: number) => Promise<Float32Array>;
  projectHidden: (hidden: GPUBuffer, logits: GPUBuffer, count: number) => Promise<void>;
}

const TOPK_SPLITS = 64;
const MAX_TAP_ROWS = 32;

export class Qwen4DFlashDrafter {
  readonly cfg: DFlashConfig;
  readonly gpuBytes: number;
  private fc: PackedMatrix;
  private hiddenNorm: GPUBuffer;
  private norm: GPUBuffer;
  private hiddenProj: PackedMatrix;
  private predCodebook: Uint16Array;
  private succCodebook: Uint16Array;
  private layers: DFlashLayerWeights[] = [];
  private maskEmbedding: Float32Array | null = null;
  private tapMap = new Map<number, number>();
  private tappedCount = 0;
  private ctxLen = 0;

  // Scratch buffers
  private feat: GPUBuffer;
  private cx: GPUBuffer;
  private cn: GPUBuffer;
  private ck: GPUBuffer;
  private ckNorm: GPUBuffer;
  private cv: GPUBuffer;
  private h: GPUBuffer;
  private n: GPUBuffer;
  private a: GPUBuffer;
  private t: GPUBuffer;
  private kp: GPUBuffer;
  private qb: GPUBuffer;
  private qbNorm: GPUBuffer;
  private kb: GPUBuffer;
  private kbNorm: GPUBuffer;
  private vb: GPUBuffer;
  private att: GPUBuffer;
  private g: GPUBuffer;
  private u: GPUBuffer;
  private fin: GPUBuffer;
  private logits: GPUBuffer;
  private topSc: GPUBuffer;
  private topOut: GPUBuffer;
  private hgOut: GPUBuffer;

  constructor(
    private gpu: Gpu,
    dir: string,
    targetHidden: number,
    targetVocab: number,
    targetLayers: number,
    stageFirst: number,
    stageLast: number,
  ) {
    const rawCfg = JSON.parse(Deno.readTextFileSync(`${dir}/config.json`)) as DFlashRawConfig;
    this.cfg = validateDFlashConfig(rawCfg, targetHidden, targetVocab, targetLayers, stageFirst, stageLast);
    const c = this.cfg;
    for (let i = 0; i < c.targetLayerIds.length; i++) {
      // Qwen4 causal DFlash2 taps the next layer's attention input mix (layer id + 1).
      this.tapMap.set(c.targetLayerIds[i] + 1, i);
    }

    const st = new SafetensorsReader(`${dir}/model.safetensors`);
    let uploadedBytes = 0;
    const uploadQ8 = (name: string, rows: number, cols: number): PackedMatrix => {
      const bf = st.readBf16(name, [rows, cols]);
      const q8 = quantizeBf16ToQ8_0(bf, rows, cols);
      uploadedBytes += q8.byteLength;
      return {
        kind: "Q8_0",
        rows,
        cols,
        rowBytes: (cols / 32) * 34,
        buffer: gpu.upload(q8),
      };
    };
    const uploadF32 = (name: string, shape: number[]): GPUBuffer => {
      const f = st.readF32(name, shape);
      uploadedBytes += f.byteLength;
      return gpu.upload(f);
    };

    try {
      const nt = c.targetLayerIds.length;
      this.fc = uploadQ8("fc.weight", c.hidden, nt * c.hidden);
      this.hiddenNorm = uploadF32("hidden_norm.weight", [c.hidden]);
      this.norm = uploadF32("norm.weight", [c.hidden]);
      this.hiddenProj = uploadQ8("candidate_selector.hidden_projection.weight", c.selectorRank, c.hidden);
      this.predCodebook = st.readBf16("candidate_selector.predecessor_codebook", [c.vocab, c.selectorRank]);
      this.succCodebook = st.readBf16("candidate_selector.successor_codebook", [c.vocab, c.selectorRank]);

      const kvCacheBytes = c.kvHeads * c.slidingWindow * c.headDim * 4;
      for (let l = 0; l < c.layers; l++) {
        const p = `layers.${l}.`;
        this.layers.push({
          ln1: uploadF32(p + "input_layernorm.weight", [c.hidden]),
          ln2: uploadF32(p + "post_attention_layernorm.weight", [c.hidden]),
          qNorm: uploadF32(p + "self_attn.q_norm.weight", [c.headDim]),
          kNorm: uploadF32(p + "self_attn.k_norm.weight", [c.headDim]),
          attnConvBase: uploadF32(p + "attention_conv.base_kernel", [2, 2, c.hidden]),
          mlpConvBase: uploadF32(p + "mlp_conv.base_kernel", [2, 2, c.hidden]),
          attnConvProj: uploadQ8(p + "attention_conv.kernel_projection.weight", 4 * c.convGroups, c.hidden),
          mlpConvProj: uploadQ8(p + "mlp_conv.kernel_projection.weight", 4 * c.convGroups, c.hidden),
          q: uploadQ8(p + "self_attn.q_proj.weight", c.heads * c.headDim, c.hidden),
          k: uploadQ8(p + "self_attn.k_proj.weight", c.kvHeads * c.headDim, c.hidden),
          v: uploadQ8(p + "self_attn.v_proj.weight", c.kvHeads * c.headDim, c.hidden),
          o: uploadQ8(p + "self_attn.o_proj.weight", c.hidden, c.heads * c.headDim),
          gate: uploadQ8(p + "mlp.gate_proj.weight", c.inter, c.hidden),
          up: uploadQ8(p + "mlp.up_proj.weight", c.inter, c.hidden),
          down: uploadQ8(p + "mlp.down_proj.weight", c.hidden, c.inter),
          kCache: gpu.buffer(kvCacheBytes),
          vCache: gpu.buffer(kvCacheBytes),
        });
        uploadedBytes += 2 * kvCacheBytes;
      }
    } finally {
      st.close();
    }

    const B = c.blockSize;
    const R = B - 1;
    const qo = c.heads * c.headDim;
    const kvo = c.kvHeads * c.headDim;
    const nt = c.targetLayerIds.length;
    const alloc = (floats: number) => {
      uploadedBytes += floats * 4;
      return gpu.buffer(floats * 4);
    };
    this.feat = alloc(MAX_TAP_ROWS * nt * c.hidden);
    this.cx = alloc(MAX_TAP_ROWS * c.hidden);
    this.cn = alloc(MAX_TAP_ROWS * c.hidden);
    this.ck = alloc(MAX_TAP_ROWS * kvo);
    this.ckNorm = alloc(MAX_TAP_ROWS * kvo);
    this.cv = alloc(MAX_TAP_ROWS * kvo);
    this.h = alloc(B * c.hidden);
    this.n = alloc(B * c.hidden);
    this.a = alloc(B * c.hidden);
    this.t = alloc(B * c.hidden);
    this.kp = alloc(B * 4 * c.convGroups);
    this.qb = alloc(B * qo);
    this.qbNorm = alloc(B * qo);
    this.kb = alloc(B * kvo);
    this.kbNorm = alloc(B * kvo);
    this.vb = alloc(B * kvo);
    this.att = alloc(B * qo);
    this.g = alloc(B * c.inter);
    this.u = alloc(B * c.inter);
    this.fin = alloc(R * c.hidden);
    this.logits = alloc(R * c.vocab);
    this.topSc = alloc(R * TOPK_SPLITS * 2 * c.selectorTopK);
    this.topOut = alloc(R * 2 * c.selectorTopK);
    this.hgOut = alloc(R * c.selectorRank);
    this.gpuBytes = uploadedBytes;
  }

  reset() {
    this.tappedCount = 0;
    this.ctxLen = 0;
  }

  truncate(newLen: number) {
    this.ctxLen = Math.max(0, Math.min(this.ctxLen, newLen));
  }

  // Called from Qwen4Stage right after mix / mixPrefill for layer `layer`.
  async tapLayer(layer: number, hidden: GPUBuffer, count: number, inOpenSubmission = false) {
    const tapIdx = this.tapMap.get(layer);
    if (tapIdx === undefined || count < 1 || count > MAX_TAP_ROWS) return;
    const c = this.cfg;
    if (!inOpenSubmission) this.gpu.begin();
    this.gpu.dispatch(
      "df_tap_copy",
      DF_TAP_COPY,
      [hidden, this.feat, this.gpu.uniform([["u", count], ["u", c.hidden], ["u", c.targetLayerIds.length], ["u", tapIdx]])],
      [Math.ceil((count * c.hidden) / 256), 1, 1],
    );
    if (!inOpenSubmission) await this.gpu.end();
    this.tappedCount = count;
  }

  // Projects tapped rows through fc + hidden_norm + per-layer K/V into the sliding-window cache.
  async commitContext(count: number, pos0: number) {
    if (count < 1 || count > this.tappedCount) return;
    const c = this.cfg;
    const gpu = this.gpu;
    gpu.begin();
    gpu.matmul(this.fc, this.feat, this.cx, count);
    gpu.norm(this.cx, this.hiddenNorm, this.cn, count, { size: c.hidden, eps: c.eps });
    const kvo = c.kvHeads * c.headDim;
    const ropeU = gpu.uniform([
      ["u", count], ["u", c.kvHeads], ["u", c.headDim], ["u", pos0],
      ["f", c.ropeTheta], ["u", 0], ["u", 0], ["u", 0],
    ]);
    const storeU = gpu.uniform([
      ["u", count], ["u", c.kvHeads], ["u", c.headDim], ["u", c.slidingWindow],
      ["u", pos0], ["u", 0], ["u", 0], ["u", 0],
    ]);
    for (const L of this.layers) {
      gpu.matmul(L.k, this.cn, this.ck, count);
      gpu.matmul(L.v, this.cn, this.cv, count);
      gpu.norm(this.ck, L.kNorm, this.ckNorm, count, { size: c.headDim, groups: c.kvHeads, eps: c.eps });
      gpu.dispatch("df_rope", DF_ROPE, [this.ckNorm, ropeU], [Math.ceil((count * c.kvHeads * (c.headDim / 2)) / 128), 1, 1]);
      gpu.dispatch("df_kv_store", DF_KV_STORE, [this.ckNorm, this.cv, L.kCache, L.vCache, storeU], [Math.ceil((count * kvo) / 256), 1, 1]);
    }
    await gpu.end();
    this.ctxLen = pos0 + count;
    this.tappedCount = 0;
  }

  // Drafts `K` tokens (1 <= K <= blockSize - 1) after `verifiedToken` at position `pos`.
  async draft(verifiedToken: number, pos: number, K: number, hooks: DFlashTargetHooks): Promise<Uint32Array> {
    const c = this.cfg;
    const gpu = this.gpu;
    const R = Math.min(Math.max(1, K), c.blockSize - 1);
    const Bf = c.causal ? R + 1 : c.blockSize;

    if (!this.maskEmbedding) {
      this.maskEmbedding = await hooks.embedRow(c.maskTokenId);
    }
    const verEmb = await hooks.embedRow(verifiedToken);
    const initRows = new Float32Array(Bf * c.hidden);
    initRows.set(verEmb, 0);
    for (let r = 1; r < Bf; r++) initRows.set(this.maskEmbedding, r * c.hidden);
    gpu.device.queue.writeBuffer(this.h, 0, initRows);

    const qo = c.heads * c.headDim;
    const kvo = c.kvHeads * c.headDim;
    gpu.begin();
    const preConvU = gpu.uniform([
      ["u", Bf], ["u", c.hidden], ["u", c.convGroupSize], ["u", 0],
      ["u", 0], ["u", c.convGroups], ["u", 0], ["u", 0],
    ]);
    const postConvU = gpu.uniform([
      ["u", Bf], ["u", c.hidden], ["u", c.convGroupSize], ["u", 2 * c.convGroups],
      ["u", 2 * c.hidden], ["u", c.convGroups], ["u", 0], ["u", 0],
    ]);
    const ropeQU = gpu.uniform([
      ["u", Bf], ["u", c.heads], ["u", c.headDim], ["u", pos],
      ["f", c.ropeTheta], ["u", 0], ["u", 0], ["u", 0],
    ]);
    const ropeKU = gpu.uniform([
      ["u", Bf], ["u", c.kvHeads], ["u", c.headDim], ["u", pos],
      ["f", c.ropeTheta], ["u", 0], ["u", 0], ["u", 0],
    ]);
    const storeU = gpu.uniform([
      ["u", Bf], ["u", c.kvHeads], ["u", c.headDim], ["u", c.slidingWindow],
      ["u", pos], ["u", 0], ["u", 0], ["u", 0],
    ]);
    const attnU = gpu.uniform([
      ["u", Bf], ["u", c.heads], ["u", c.kvHeads], ["u", c.headDim],
      ["u", c.slidingWindow], ["u", pos], ["u", c.causal ? 1 : 0], ["f", 1 / Math.sqrt(c.headDim)],
    ]);
    const addU = gpu.uniform([["u", Bf * c.hidden], ["u", 0], ["u", 0], ["u", 0]]);
    const convWg = Math.ceil((Bf * c.hidden) / 256);
    for (const L of this.layers) {
      // Attention sublayer with pre/post 2-tap dynamic convolution
      gpu.norm(this.h, L.ln1, this.n, Bf, { size: c.hidden, eps: c.eps });
      gpu.matmul(L.attnConvProj, this.n, this.kp, Bf);
      gpu.dispatch("df_conv", DF_CONV, [this.n, this.kp, L.attnConvBase, this.a, preConvU], [convWg, 1, 1]);
      gpu.matmul(L.q, this.a, this.qb, Bf);
      gpu.matmul(L.k, this.a, this.kb, Bf);
      gpu.matmul(L.v, this.a, this.vb, Bf);
      gpu.norm(this.qb, L.qNorm, this.qbNorm, Bf, { size: c.headDim, groups: c.heads, eps: c.eps });
      gpu.norm(this.kb, L.kNorm, this.kbNorm, Bf, { size: c.headDim, groups: c.kvHeads, eps: c.eps });
      gpu.dispatch("df_rope", DF_ROPE, [this.qbNorm, ropeQU], [Math.ceil((Bf * c.heads * (c.headDim / 2)) / 128), 1, 1]);
      gpu.dispatch("df_rope", DF_ROPE, [this.kbNorm, ropeKU], [Math.ceil((Bf * c.kvHeads * (c.headDim / 2)) / 128), 1, 1]);
      gpu.dispatch("df_kv_store", DF_KV_STORE, [this.kbNorm, this.vb, L.kCache, L.vCache, storeU], [Math.ceil((Bf * kvo) / 256), 1, 1]);
      gpu.dispatch("df_attn", DF_CAUSAL_ATTN, [this.qbNorm, L.kCache, L.vCache, this.att, attnU], [c.heads, Bf, 1]);
      gpu.matmul(L.o, this.att, this.t, Bf);
      gpu.dispatch("df_conv", DF_CONV, [this.t, this.kp, L.attnConvBase, this.a, postConvU], [convWg, 1, 1]);
      gpu.dispatch("df_add", DF_ADD, [this.h, this.a, addU], [convWg, 1, 1]);

      // MLP sublayer with pre/post 2-tap dynamic convolution
      gpu.norm(this.h, L.ln2, this.n, Bf, { size: c.hidden, eps: c.eps });
      gpu.matmul(L.mlpConvProj, this.n, this.kp, Bf);
      gpu.dispatch("df_conv", DF_CONV, [this.n, this.kp, L.mlpConvBase, this.a, preConvU], [convWg, 1, 1]);
      gpu.matmul(L.gate, this.a, this.g, Bf);
      gpu.matmul(L.up, this.a, this.u, Bf);
      gpu.siluMul(this.g, this.u, Bf * c.inter);
      gpu.matmul(L.down, this.u, this.t, Bf);
      gpu.dispatch("df_conv", DF_CONV, [this.t, this.kp, L.mlpConvBase, this.a, postConvU], [convWg, 1, 1]);
      gpu.dispatch("df_add", DF_ADD, [this.h, this.a, addU], [convWg, 1, 1]);
    }
    // Final norm on the R mask rows (starting at row 1, offset c.hidden * 4 bytes)
    gpu.norm(
      { buffer: this.h, offset: c.hidden * 4, size: R * c.hidden * 4 },
      this.norm,
      this.fin,
      R,
      { size: c.hidden, eps: c.eps },
    );
    await gpu.end();

    // Project mask rows through target lm_head (reused, zero duplicate weights)
    await hooks.projectHidden(this.fin, this.logits, R);

    // Top-K candidates + selector hidden projection
    gpu.begin();
    const tkU = gpu.uniform([["u", c.vocab], ["u", c.selectorTopK], ["u", TOPK_SPLITS], ["u", 0]]);
    gpu.dispatch("df_topk1", DF_TOPK_PASS1, [this.logits, this.topSc, tkU], [R, TOPK_SPLITS, 1]);
    gpu.dispatch("df_topk2", DF_TOPK_PASS2, [this.topSc, this.topOut, tkU], [R, 1, 1]);
    gpu.matmul(this.hiddenProj, this.fin, this.hgOut, R);
    await gpu.end();

    // Readback tiny top-K (R * 32 floats) + hidden projection (R * 256 floats)
    const topBytes = R * 2 * c.selectorTopK * 4;
    const hgBytes = R * c.selectorRank * 4;
    const read = await gpu.read(this.topOut, topBytes, { buffer: this.hgOut, bytes: hgBytes });
    const topF = read.subarray(0, R * 2 * c.selectorTopK);
    const topU = new Uint32Array(read.buffer, read.byteOffset, R * 2 * c.selectorTopK);
    const hgF = read.subarray(R * 2 * c.selectorTopK);

    // Pairwise codebook path selector: S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
    const drafts = new Uint32Array(R);
    const rk = c.selectorRank;
    const ag = new Float32Array(rk);
    let prev = verifiedToken;
    for (let t = 0; t < R; t++) {
      const aOff = prev * rk;
      const gOff = t * rk;
      for (let j = 0; j < rk; j++) ag[j] = bf16ToF32(this.predCodebook[aOff + j]) * hgF[gOff + j];
      const base = t * 2 * c.selectorTopK;
      let bestId = topU[base + c.selectorTopK];
      let bestScore = -Infinity;
      for (let ci = 0; ci < c.selectorTopK; ci++) {
        const id = topU[base + c.selectorTopK + ci];
        if (id >= c.vocab) continue;
        const bOff = id * rk;
        let score = topF[base + ci];
        for (let j = 0; j < rk; j++) score += ag[j] * bf16ToF32(this.succCodebook[bOff + j]);
        if (score > bestScore) {
          bestScore = score;
          bestId = id;
        }
      }
      drafts[t] = bestId;
      prev = bestId;
    }
    return drafts;
  }

  destroy() {
    this.gpu.release(this.fc.buffer);
    this.gpu.release(this.hiddenNorm);
    this.gpu.release(this.norm);
    this.gpu.release(this.hiddenProj.buffer);
    for (const L of this.layers) {
      this.gpu.release(L.ln1);
      this.gpu.release(L.ln2);
      this.gpu.release(L.qNorm);
      this.gpu.release(L.kNorm);
      this.gpu.release(L.attnConvBase);
      this.gpu.release(L.mlpConvBase);
      this.gpu.release(L.attnConvProj.buffer);
      this.gpu.release(L.mlpConvProj.buffer);
      this.gpu.release(L.q.buffer);
      this.gpu.release(L.k.buffer);
      this.gpu.release(L.v.buffer);
      this.gpu.release(L.o.buffer);
      this.gpu.release(L.gate.buffer);
      this.gpu.release(L.up.buffer);
      this.gpu.release(L.down.buffer);
      this.gpu.release(L.kCache);
      this.gpu.release(L.vCache);
    }
    for (const b of [
      this.feat, this.cx, this.cn, this.ck, this.ckNorm, this.cv,
      this.h, this.n, this.a, this.t, this.kp,
      this.qb, this.qbNorm, this.kb, this.kbNorm, this.vb, this.att, this.g, this.u,
      this.fin, this.logits, this.topSc, this.topOut, this.hgOut,
    ]) {
      this.gpu.release(b);
    }
  }
}
