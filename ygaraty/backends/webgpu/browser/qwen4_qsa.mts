// Qwen4 QSA Sparse Attention (FP16 KV + 4-token pooled lightning indexer, top-512 pools = 2048 keys).
// Keeps attention compute and KV bandwidth constant from 2K up to 32K+ context.
import { F16 } from "./qwen35_gpu.mjs";
import type { Gpu } from "./qwen35_gpu.mjs";
import type { BufferBinding } from "./webgpu_kernels.mjs";

// Update 4-token raw key ring and emit RMSNorm + RoPE pooled key whenever (pos + t) % 4 == 3.
const QSA_POOL_UPDATE = /* wgsl */ `
struct P { tokens: u32, pos: u32, eps: f32, p0: u32 };
@group(0) @binding(0) var<storage, read> kRaw: array<f32>;
@group(0) @binding(1) var<storage, read> kNorm: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;
@group(0) @binding(3) var<storage, read_write> ring: array<f32>;
@group(0) @binding(4) var<storage, read_write> pool: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> buf: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  let d = li.x;
  for (var t = 0u; t < p.tokens; t++) {
    let pos = p.pos + t;
    let slot = pos & 3u;
    ring[slot * 128u + d] = kRaw[t * 128u + d];
    workgroupBarrier();
    if (slot == 3u) {
      let mean = 0.25 * (ring[d] + ring[128u + d] + ring[256u + d] + ring[384u + d]);
      buf[d] = mean;
      red[d] = mean * mean;
      workgroupBarrier();
      for (var s = 64u; s > 0u; s >>= 1u) {
        if (d < s) { red[d] += red[d + s]; }
        workgroupBarrier();
      }
      let inv = inverseSqrt(red[0] / 128.0 + p.eps);
      buf[d] = buf[d] * inv * kNorm[d];
      workgroupBarrier();
      var outVal = buf[d];
      if (d < 64u) {
        let pair = d & 31u;
        let ang = f32(pos) * freqs[pair];
        let c = cos(ang); let sn = sin(ang);
        let a = buf[pair]; let b = buf[pair + 32u];
        outVal = select(a * sn + b * c, a * c - b * sn, d < 32u);
      }
      pool[(pos >> 2u) * 128u + d] = outVal;
      workgroupBarrier();
    }
  }
}
`;

// Lightning indexer score: score[b] = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(q[h], pool[b])).
const QSA_SCORE = /* wgsl */ `
struct P { nPools: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> pool: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= p.nPools) { return; }
  let pb = b * 32u;
  var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
  for (var i = 0u; i < 32u; i++) {
    let kv = pool[pb + i];
    s0 += dot(q[i], kv);
    s1 += dot(q[32u + i], kv);
    s2 += dot(q[64u + i], kv);
    s3 += dot(q[96u + i], kv);
  }
  scores[b] = (max(s0, 0.0) + max(s1, 0.0) + max(s2, 0.0) + max(s3, 0.0)) * 0.08838834764831845;
}
`;

// Exact O(N) GPU top-512 pool selector using 20-step threshold binary search + atomic compaction.
const QSA_TOPK_512 = /* wgsl */ `
struct P { nPools: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> sel: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> fmin: array<f32, 256>;
var<workgroup> fmax: array<f32, 256>;
var<workgroup> cnt: array<u32, 256>;
var<workgroup> outCount: atomic<u32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  let tid = li.x;
  var lo = 1e30; var hi = -1e30;
  for (var i = tid; i < p.nPools; i += 256u) {
    let v = scores[i];
    lo = min(lo, v);
    hi = max(hi, v);
  }
  fmin[tid] = lo; fmax[tid] = hi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      fmin[tid] = min(fmin[tid], fmin[tid + s]);
      fmax[tid] = max(fmax[tid], fmax[tid + s]);
    }
    workgroupBarrier();
  }
  lo = fmin[0]; hi = fmax[0];
  for (var iter = 0u; iter < 20u; iter++) {
    let mid = 0.5 * (lo + hi);
    var c = 0u;
    for (var i = tid; i < p.nPools; i += 256u) {
      if (scores[i] > mid) { c++; }
    }
    cnt[tid] = c;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
      if (tid < s) { cnt[tid] += cnt[tid + s]; }
      workgroupBarrier();
    }
    if (cnt[0] >= 512u) { lo = mid; } else { hi = mid; }
    workgroupBarrier();
  }
  if (tid == 0u) { atomicStore(&outCount, 0u); }
  workgroupBarrier();
  for (var i = tid; i < p.nPools; i += 256u) {
    if (scores[i] > lo) {
      let idx = atomicAdd(&outCount, 1u);
      if (idx < 512u) { sel[idx] = i; }
    }
  }
  workgroupBarrier();
  for (var i = tid; i < p.nPools; i += 256u) {
    if (scores[i] <= lo && scores[i] >= lo - 1e-6) {
      let idx = atomicAdd(&outCount, 1u);
      if (idx < 512u) { sel[idx] = i; }
    }
  }
  workgroupBarrier();
  // Fallback if numerical ties left any slot unfilled: fill from most recent pools.
  if (tid == 0u) {
    var cur = atomicLoad(&outCount);
    var b = p.nPools;
    while (cur < 512u && b > 0u) {
      b--;
      sel[cur] = b;
      cur++;
    }
  }
}
`;

// Sparse F16 causal attention for 1 token over 512 selected pools (2048 keys) + 1..4 tail keys.
// 16 query heads, 2 KV heads (8 query heads per KV head), head_dim = 256.
// Grid: [16 (qHead), 1, 1], workgroup_size(256) (1 thread per head_dim element d = 0..255).
// Online softmax over 512*4 + tail <= 2052 keys -> direct gated output (no combine pass needed!).
const QSA_SPARSE_ATTN_F16 = /* wgsl */ `
struct P { pos: u32, capacity: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;        // [16, 256]
@group(0) @binding(1) var<storage, read> K: array<u32>;        // [2, capacity, 128] packed f16
@group(0) @binding(2) var<storage, read> V: array<u32>;        // [2, capacity, 128] packed f16
@group(0) @binding(3) var<storage, read> QG: array<f32>;       // [16, 512] (q|gate interleaved)
@group(0) @binding(4) var<storage, read> sel: array<u32>;      // [512] pool indices
@group(0) @binding(5) var<storage, read_write> out: array<f32>;// [16, 256]
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> qv: array<f32, 256>;
var<workgroup> red: array<f32, 256>;
${F16}
fn readF16(bufIdx: u32, d: u32, isV: bool) -> f32 {
  let w = select(K[bufIdx * 128u + (d >> 1u)], V[bufIdx * 128u + (d >> 1u)], isV);
  return f16_value((w >> ((d & 1u) * 16u)) & 0xffffu);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let h = wg.x;
  let d = li.x;
  let kv = h >> 3u; // 16 heads / 2 kv_heads = 8
  let qVal = Q[h * 256u + d];
  qv[d] = qVal;
  workgroupBarrier();

  let tailStart = p.pos & (~3u);
  let tailLen = (p.pos - tailStart) + 1u;
  let totalKeys = 2048u + tailLen;
  let kvBase = kv * p.capacity;

  var m = -1e30;
  var l = 0.0;
  var acc = 0.0;
  for (var ki = 0u; ki < totalKeys; ki++) {
    var kPos = 0u;
    if (ki < 2048u) {
      kPos = sel[ki >> 2u] * 4u + (ki & 3u);
    } else {
      kPos = tailStart + (ki - 2048u);
    }
    let row = kvBase + kPos;
    let kVal = readF16(row, d, false);
    red[d] = qVal * kVal;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
      if (d < s) { red[d] += red[d + s]; }
      workgroupBarrier();
    }
    let score = red[0] * 0.0625; // 1 / sqrt(256)
    let mNew = max(m, score);
    let alpha = exp(m - mNew);
    let beta = exp(score - mNew);
    let vVal = readF16(row, d, true);
    acc = acc * alpha + beta * vVal;
    l = l * alpha + beta;
    m = mNew;
  }
  let gate = QG[h * 512u + 256u + d];
  let sig = 1.0 / (1.0 + exp(-gate));
  out[h * 256u + d] = (acc / l) * sig;
}
`;

export function encodeQsaPoolUpdate(
  gpu: Gpu,
  kRaw: BufferBinding,
  kNorm: GPUBuffer,
  freqs: GPUBuffer,
  ring: GPUBuffer,
  pool: GPUBuffer,
  tokens: number,
  pos: number,
  eps: number,
) {
  const u = gpu.uniform([["u", tokens], ["u", pos], ["f", eps], ["u", 0]]);
  gpu.dispatch("qsa_pool_update", QSA_POOL_UPDATE, [kRaw, kNorm, freqs, ring, pool, u], [1, 1, 1]);
}

// Group-32 Q8_0 KV cache layout per [kv_head, pos] row (head_dim = 256):
//   68 u32 words = 272 bytes (46.9% smaller than FP16's 512 bytes, 100% 4-byte aligned):
//     words 0..3:  8 packed f16 group scales (2 per u32 via pack2x16float)
//     words 4..67: 256 packed signed int8 quants (4 per u32, little-endian)
export const Q8_KV_ROW_WORDS = 68;
export const Q8_KV_ROW_BYTES = Q8_KV_ROW_WORDS * 4;

const KV_STORE_Q8 = /* wgsl */ `
struct P { tokens: u32, pos: u32, capacity: u32, kvHeads: u32 };
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> amax: array<f32, 256>;
var<workgroup> scales: array<f32, 8>;
var<workgroup> q8: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let kv = wg.x;
  let t = wg.y;
  let d = li.x;
  let g = d >> 5u;
  let lane = d & 31u;
  let val = src[(t * p.kvHeads + kv) * 256u + d];
  amax[d] = abs(val);
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) { amax[d] = max(amax[d], amax[d + s]); }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let rawSc = amax[g * 32u] / 127.0;
    let sc16 = unpack2x16float(pack2x16float(vec2<f32>(rawSc, 0.0))).x;
    scales[g] = sc16;
  }
  workgroupBarrier();
  let sc = scales[g];
  let inv = select(0.0, 1.0 / sc, sc > 0.0);
  let qi = clamp(i32(round(val * inv)), -127, 127);
  q8[d] = u32(qi & 255);
  workgroupBarrier();
  let base = (kv * p.capacity + p.pos + t) * 68u;
  if (d < 4u) {
    dst[base + d] = pack2x16float(vec2<f32>(scales[d * 2u], scales[d * 2u + 1u]));
  }
  if (d < 64u) {
    let o = d * 4u;
    dst[base + 4u + d] = q8[o] | (q8[o + 1u] << 8u) | (q8[o + 2u] << 16u) | (q8[o + 3u] << 24u);
  }
}
`;

const DENSE_ATTN_Q8 = /* wgsl */ `
struct P { pos: u32, capacity: u32, tokens: u32, p0: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;        // [tokens, 16, 256]
@group(0) @binding(1) var<storage, read> K: array<u32>;        // [2, capacity, 68]
@group(0) @binding(2) var<storage, read> V: array<u32>;        // [2, capacity, 68]
@group(0) @binding(3) var<storage, read> QG: array<f32>;       // [tokens, 16, 512]
@group(0) @binding(4) var<storage, read_write> out: array<f32>;// [tokens, 16, 256]
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
fn readQ8K(row: u32, d: u32) -> f32 {
  let base = row * 68u;
  let g = d >> 5u;
  let sp = unpack2x16float(K[base + (g >> 1u)]);
  let sc = select(sp.x, sp.y, (g & 1u) != 0u);
  let w = K[base + 4u + (d >> 2u)];
  let q = (bitcast<i32>(w << (24u - (d & 3u) * 8u))) >> 24;
  return f32(q) * sc;
}
fn readQ8V(row: u32, d: u32) -> f32 {
  let base = row * 68u;
  let g = d >> 5u;
  let sp = unpack2x16float(V[base + (g >> 1u)]);
  let sc = select(sp.x, sp.y, (g & 1u) != 0u);
  let w = V[base + 4u + (d >> 2u)];
  let q = (bitcast<i32>(w << (24u - (d & 3u) * 8u))) >> 24;
  return f32(q) * sc;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let h = wg.x;
  let t = wg.y;
  let d = li.x;
  let kv = h >> 3u;
  let qPos = p.pos + t;
  let qOff = (t * 16u + h) * 256u + d;
  let qVal = Q[qOff];
  let kvBase = kv * p.capacity;
  var m = -1e30;
  var l = 0.0;
  var acc = 0.0;
  for (var kPos = 0u; kPos <= qPos; kPos++) {
    let row = kvBase + kPos;
    red[d] = qVal * readQ8K(row, d);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
      if (d < s) { red[d] += red[d + s]; }
      workgroupBarrier();
    }
    let score = red[0] * 0.0625;
    let mNew = max(m, score);
    let alpha = exp(m - mNew);
    let beta = exp(score - mNew);
    acc = acc * alpha + beta * readQ8V(row, d);
    l = l * alpha + beta;
    m = mNew;
  }
  let gate = QG[(t * 16u + h) * 512u + 256u + d];
  out[qOff] = (acc / l) / (1.0 + exp(-gate));
}
`;

const QSA_SPARSE_ATTN_Q8 = /* wgsl */ `
struct P { pos: u32, capacity: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;        // [16, 256]
@group(0) @binding(1) var<storage, read> K: array<u32>;        // [2, capacity, 68]
@group(0) @binding(2) var<storage, read> V: array<u32>;        // [2, capacity, 68]
@group(0) @binding(3) var<storage, read> QG: array<f32>;       // [16, 512]
@group(0) @binding(4) var<storage, read> sel: array<u32>;      // [512]
@group(0) @binding(5) var<storage, read_write> out: array<f32>;// [16, 256]
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
fn readQ8K(row: u32, d: u32) -> f32 {
  let base = row * 68u;
  let g = d >> 5u;
  let sp = unpack2x16float(K[base + (g >> 1u)]);
  let sc = select(sp.x, sp.y, (g & 1u) != 0u);
  let w = K[base + 4u + (d >> 2u)];
  let q = (bitcast<i32>(w << (24u - (d & 3u) * 8u))) >> 24;
  return f32(q) * sc;
}
fn readQ8V(row: u32, d: u32) -> f32 {
  let base = row * 68u;
  let g = d >> 5u;
  let sp = unpack2x16float(V[base + (g >> 1u)]);
  let sc = select(sp.x, sp.y, (g & 1u) != 0u);
  let w = V[base + 4u + (d >> 2u)];
  let q = (bitcast<i32>(w << (24u - (d & 3u) * 8u))) >> 24;
  return f32(q) * sc;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let h = wg.x;
  let d = li.x;
  let kv = h >> 3u;
  let qVal = Q[h * 256u + d];
  let tailStart = p.pos & (~3u);
  let tailLen = (p.pos - tailStart) + 1u;
  let totalKeys = 2048u + tailLen;
  let kvBase = kv * p.capacity;
  var m = -1e30;
  var l = 0.0;
  var acc = 0.0;
  for (var ki = 0u; ki < totalKeys; ki++) {
    var kPos = 0u;
    if (ki < 2048u) {
      kPos = sel[ki >> 2u] * 4u + (ki & 3u);
    } else {
      kPos = tailStart + (ki - 2048u);
    }
    let row = kvBase + kPos;
    red[d] = qVal * readQ8K(row, d);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
      if (d < s) { red[d] += red[d + s]; }
      workgroupBarrier();
    }
    let score = red[0] * 0.0625;
    let mNew = max(m, score);
    let alpha = exp(m - mNew);
    let beta = exp(score - mNew);
    acc = acc * alpha + beta * readQ8V(row, d);
    l = l * alpha + beta;
    m = mNew;
  }
  let gate = QG[h * 512u + 256u + d];
  out[h * 256u + d] = (acc / l) / (1.0 + exp(-gate));
}
`;

export function encodeKvStoreQ8(
  gpu: Gpu,
  src: BufferBinding,
  dst: GPUBuffer,
  tokens: number,
  pos: number,
  capacity: number,
  kvHeads: number,
) {
  const u = gpu.uniform([["u", tokens], ["u", pos], ["u", capacity], ["u", kvHeads]]);
  gpu.dispatch("kv_store_q8", KV_STORE_Q8, [src, dst, u], [kvHeads, tokens, 1]);
}

export function encodeDenseAttentionQ8(
  gpu: Gpu,
  q: BufferBinding,
  K: GPUBuffer,
  V: GPUBuffer,
  qg: BufferBinding,
  out: BufferBinding,
  tokens: number,
  pos: number,
  capacity: number,
) {
  const u = gpu.uniform([["u", pos], ["u", capacity], ["u", tokens], ["u", 0]]);
  gpu.dispatch("dense_attn_q8", DENSE_ATTN_Q8, [q, K, V, qg, out, u], [16, tokens, 1]);
}

export function encodeQsaSparseAttention(
  gpu: Gpu,
  qIdx: BufferBinding,
  pool: GPUBuffer,
  scores: GPUBuffer,
  sel: GPUBuffer,
  q: BufferBinding,
  K: GPUBuffer,
  V: GPUBuffer,
  qg: BufferBinding,
  out: BufferBinding,
  pos: number,
  capacity: number,
) {
  const nPools = pos >> 2;
  const uScore = gpu.uniform([["u", nPools], ["u", 0], ["u", 0], ["u", 0]]);
  gpu.dispatch("qsa_score", QSA_SCORE, [qIdx, pool, scores, uScore], [Math.ceil(nPools / 64), 1, 1]);
  gpu.dispatch("qsa_topk_512", QSA_TOPK_512, [scores, sel, uScore], [1, 1, 1]);
  const uAttn = gpu.uniform([["u", pos], ["u", capacity], ["u", 0], ["u", 0]]);
  gpu.dispatch("qsa_sparse_attn_q8", QSA_SPARSE_ATTN_Q8, [q, K, V, qg, sel, out, uAttn], [16, 1, 1]);
}
