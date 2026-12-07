// Full GPU-resident routed MoE for Qwen4-35B-A3B (zero CPU router readbacks).
// Fast vectorized path for Q4_K (split into two 72 MiB halves), plus generic mixed-quant
// WGSL path supporting IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, BF16, etc.
import type { Gpu } from "./qwen35_gpu.mjs";
import type { Qwen4Manifest } from "./qwen4_gpu.mjs";
import { DEQ, isPackedKind } from "./webgpu_kernels.mjs";
import type { PackedKind } from "./webgpu_kernels.mjs";
import { IQ1_M_GRID, IQ2_XXS_GRID, IQ2_XS_GRID, IQ2_S_GRID, IQ3_S_ARRAY } from "./gguf_iq_tables.mjs";

const dotHelper = (fn: string, buf: string, items: number, xBuf: string) => /* wgsl */ `
fn ${fn}_word(b: u32) -> u32 {
  let i = b >> 2u; let sh = (b & 3u) * 8u;
  if (sh == 0u) { return ${buf}[i]; }
  return (${buf}[i] >> sh) | (${buf}[i + 1u] << (32u - sh));
}
fn ${fn}_half(b: u32) -> f32 { return unpack2x16float(${fn}_word(b) & 0xffffu).x; }
fn ${fn}_sc6(b: u32, j: u32) -> vec2<f32> {
  let w0 = ${fn}_word(b); let w1 = ${fn}_word(b + 4u); let w2 = ${fn}_word(b + 8u);
  if (j < 4u) { return vec2<f32>(f32((w0 >> (j * 8u)) & 63u), f32((w1 >> (j * 8u)) & 63u)); }
  let k = j - 4u;
  let s = ((w2 >> (k * 8u)) & 15u) | (((w0 >> (k * 8u + 6u)) & 3u) << 4u);
  let m = ((w2 >> (k * 8u + 4u)) & 15u) | (((w1 >> (k * 8u + 6u)) & 3u) << 4u);
  return vec2<f32>(f32(s), f32(m));
}
fn ${fn}(baseByte: u32, xb: u32, k: u32) -> f32 {
  var acc = 0.0;
  for (var it = k; it < ${items}u; it += ${items === 32 ? 16 : 8}u) {
    let sb = it >> 2u; let g = it & 3u;
    let b = baseByte + sb * 144u;
    let d = ${fn}_half(b); let dm = ${fn}_half(b + 2u);
    let cl = ${fn}_sc6(b + 4u, 2u * g); let ch = ${fn}_sc6(b + 4u, 2u * g + 1u);
    let sl = d * cl.x; let ml = dm * cl.y; let sh = d * ch.x; let mh = dm * ch.y;
    let qo = b + 16u + 32u * g;
    let xl = xb + sb * 64u + 16u * g;
    let xh = xl + 8u;
    for (var i = 0u; i < 8u; i++) {
      let u = ${fn}_word(qo + 4u * i);
      let qv = vec4<u32>(u & 255u, (u >> 8u) & 255u, (u >> 16u) & 255u, u >> 24u);
      let lo = sl * vec4<f32>(qv & vec4<u32>(15u)) - ml;
      let hi = sh * vec4<f32>(qv >> vec4<u32>(4u)) - mh;
      acc += dot(lo, ${xBuf}[xl + i]) + dot(hi, ${xBuf}[xh + i]);
    }
  }
  return acc;
}
`;

const MOE_TOPK = /* wgsl */ `
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> topIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> topWeights: array<f32>;
var<workgroup> vals: array<f32, 256>;
var<workgroup> idx: array<u32, 256>;
var<workgroup> chosenVal: array<f32, 8>;
var<workgroup> chosenId: array<u32, 8>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let t = wg.x;
  let tid = li.x;
  var myVal = scores[t * 256u + tid];
  var myId = tid;
  for (var k = 0u; k < 8u; k++) {
    vals[tid] = myVal;
    idx[tid] = myId;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
      if (tid < s) {
        let va = vals[tid]; let vb = vals[tid + s];
        let ia = idx[tid]; let ib = idx[tid + s];
        if (vb > va || (vb == va && ib < ia)) {
          vals[tid] = vb;
          idx[tid] = ib;
        }
      }
      workgroupBarrier();
    }
    let bestId = idx[0];
    let bestVal = vals[0];
    if (tid == 0u) {
      chosenId[k] = bestId;
      chosenVal[k] = bestVal;
    }
    if (myId == bestId) {
      myVal = -1e38;
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let m = chosenVal[0];
    var sum = 0.0;
    var w: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
      w[k] = exp(chosenVal[k] - m);
      sum += w[k];
    }
    for (var k = 0u; k < 8u; k++) {
      topIds[t * 8u + k] = chosenId[k];
      topWeights[t * 8u + k] = w[k] / sum;
    }
  }
}
`;

const MOE_GATE_UP_Q4K = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gate0: array<u32>;
@group(0) @binding(1) var<storage, read> gate1: array<u32>;
@group(0) @binding(2) var<storage, read> up0: array<u32>;
@group(0) @binding(3) var<storage, read> up1: array<u32>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> topIds: array<u32>;
@group(0) @binding(6) var<storage, read_write> mid: array<f32>;
var<workgroup> pGate: array<f32, 64>;
var<workgroup> pUp: array<f32, 64>;
${dotHelper("dg0", "gate0", 32, "x")}
${dotHelper("dg1", "gate1", 32, "x")}
${dotHelper("du0", "up0", 32, "x")}
${dotHelper("du1", "up1", 32, "x")}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x >> 4u;
  let k = li.x & 15u;
  let row = wg.x * 4u + r;
  let slot = wg.y;
  let t = wg.z;
  let e = topIds[t * 8u + slot];
  let localE = e & 127u;
  let baseByte = localE * 589824u + row * 1152u;
  let xb = t * 512u;
  var ag = 0.0;
  var au = 0.0;
  if (e < 128u) {
    ag = dg0(baseByte, xb, k);
    au = du0(baseByte, xb, k);
  } else {
    ag = dg1(baseByte, xb, k);
    au = du1(baseByte, xb, k);
  }
  pGate[li.x] = ag;
  pUp[li.x] = au;
  workgroupBarrier();
  for (var s = 8u; s > 0u; s >>= 1u) {
    if (k < s) {
      pGate[li.x] += pGate[li.x + s];
      pUp[li.x] += pUp[li.x + s];
    }
    workgroupBarrier();
  }
  if (k == 0u) {
    let gVal = pGate[r * 16u];
    let uVal = pUp[r * 16u];
    mid[(t * 8u + slot) * 512u + row] = (gVal / (1.0 + exp(-gVal))) * uVal;
  }
}
`;

const MOE_DOWN_Q4K = /* wgsl */ `
@group(0) @binding(0) var<storage, read> down0: array<u32>;
@group(0) @binding(1) var<storage, read> down1: array<u32>;
@group(0) @binding(2) var<storage, read> mid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> topIds: array<u32>;
@group(0) @binding(4) var<storage, read> topWeights: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
var<workgroup> part: array<f32, 64>;
${dotHelper("dd0", "down0", 8, "mid")}
${dotHelper("dd1", "down1", 8, "mid")}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x >> 3u;
  let k = li.x & 7u;
  let row = wg.x * 8u + r;
  let t = wg.z;
  var total = 0.0;
  for (var slot = 0u; slot < 8u; slot++) {
    let e = topIds[t * 8u + slot];
    let wScale = topWeights[t * 8u + slot];
    let localE = e & 127u;
    let baseByte = localE * 589824u + row * 288u;
    let xb = (t * 8u + slot) * 128u;
    var v = 0.0;
    if (e < 128u) {
      v = dd0(baseByte, xb, k);
    } else {
      v = dd1(baseByte, xb, k);
    }
    total += wScale * v;
  }
  part[li.x] = total;
  workgroupBarrier();
  for (var s = 4u; s > 0u; s >>= 1u) {
    if (k < s) { part[li.x] += part[li.x + s]; }
    workgroupBarrier();
  }
  if (k == 0u) {
    out[t * 2048u + row] = part[r * 8u];
  }
}
`;

// Generic WGSL shaders for mixed-quant routed MoE tensors (IQ1_M..IQ4_XS, Q4_K, BF16, etc.)
const genericByteHelpers = (buf: string, pfx = "") => /* wgsl */ `
fn ${pfx}byte_at(b: u32) -> u32 { return (${buf}[b >> 2u] >> ((b & 3u) * 8u)) & 255u; }
fn ${pfx}word_at(b: u32) -> u32 {
  let i = b >> 2u; let sh = (b & 3u) * 8u;
  if (sh == 0u) { return ${buf}[i]; }
  return (${buf}[i] >> sh) | (${buf}[i + 1u] << (32u - sh));
}
fn ${pfx}half_at(b: u32) -> f32 { return unpack2x16float(${pfx}word_at(b) & 0xffffu).x; }
`;

interface FastIqSubblock {
  grid: string;
  blockBytes: number;
  body: (xBuf: string, pfx: string, acc: string, baseVar: string) => string;
}

const FAST_IQ_SUBBLOCK: Partial<Record<PackedKind, FastIqSubblock>> = {
  IQ3_S: {
    grid: IQ3_S_ARRAY,
    blockBytes: 110,
    body: (xBuf, p, acc, base) => `{
      let d = ${p}half_at(${base});
      let sc = (${p}byte_at(${base} + 106u + (sub >> 1u)) >> ((sub & 1u) * 4u)) & 15u;
      let db = d * f32(1u + 2u * sc);
      let qh = ${p}byte_at(${base} + 66u + sub);
      let qsOff = ${base} + 2u + sub * 8u;
      let sgOff = ${base} + 74u + sub * 4u;
      var sAcc = 0.0;
      for (var q = 0u; q < 8u; q++) {
        let idx = ${p}byte_at(qsOff + q) | (((qh >> q) & 1u) << 8u);
        let g4 = iq3s_lut[idx];
        let s4 = (${p}byte_at(sgOff + (q >> 1u)) >> ((q & 1u) * 4u)) & 15u;
        let xo = xb + q * 4u;
        sAcc += f32(g4 & 255u) * select(1.0, -1.0, (s4 & 1u) != 0u) * ${xBuf}[xo];
        sAcc += f32((g4 >> 8u) & 255u) * select(1.0, -1.0, (s4 & 2u) != 0u) * ${xBuf}[xo + 1u];
        sAcc += f32((g4 >> 16u) & 255u) * select(1.0, -1.0, (s4 & 4u) != 0u) * ${xBuf}[xo + 2u];
        sAcc += f32(g4 >> 24u) * select(1.0, -1.0, (s4 & 8u) != 0u) * ${xBuf}[xo + 3u];
      }
      ${acc} += db * sAcc;
    }`,
  },
  IQ2_S: {
    grid: IQ2_S_GRID,
    blockBytes: 82,
    body: (xBuf, p, acc, base) => `{
      let d = ${p}half_at(${base}) * 0.25;
      let scb = ${p}byte_at(${base} + 74u + sub);
      let db0 = d * (0.5 + f32(scb & 15u));
      let db1 = d * (0.5 + f32(scb >> 4u));
      let qh = ${p}byte_at(${base} + 66u + sub);
      for (var q = 0u; q < 4u; q++) {
        let g = sub * 4u + q;
        let idx = (${p}byte_at(${base} + 2u + g) | (((qh >> (q * 2u)) & 3u) << 8u)) * 8u;
        let sg = ${p}byte_at(${base} + 34u + g);
        let db = select(db0, db1, q >= 2u);
        let xo = xb + q * 8u;
        var sAcc = 0.0;
        for (var l = 0u; l < 8u; l++) {
          sAcc += grid_at(idx + l) * select(1.0, -1.0, ((sg >> l) & 1u) != 0u) * ${xBuf}[xo + l];
        }
        ${acc} += db * sAcc;
      }
    }`,
  },
  IQ2_XS: {
    grid: IQ2_XS_GRID,
    blockBytes: 74,
    body: (xBuf, p, acc, base) => `{
      let d = ${p}half_at(${base}) * 0.25;
      let scb = ${p}byte_at(${base} + 66u + sub);
      let db0 = d * (0.5 + f32(scb & 15u));
      let db1 = d * (0.5 + f32(scb >> 4u));
      for (var q = 0u; q < 4u; q++) {
        let g = sub * 4u + q;
        let qv = ${p}byte_at(${base} + 2u + g * 2u) | (${p}byte_at(${base} + 3u + g * 2u) << 8u);
        let idx = (qv & 511u) * 8u;
        let b7 = qv >> 9u;
        let sg = b7 | ((countOneBits(b7) & 1u) << 7u);
        let db = select(db0, db1, q >= 2u);
        let xo = xb + q * 8u;
        var sAcc = 0.0;
        for (var l = 0u; l < 8u; l++) {
          sAcc += grid_at(idx + l) * select(1.0, -1.0, ((sg >> l) & 1u) != 0u) * ${xBuf}[xo + l];
        }
        ${acc} += db * sAcc;
      }
    }`,
  },
  IQ2_XXS: {
    grid: IQ2_XXS_GRID,
    blockBytes: 66,
    body: (xBuf, p, acc, base) => `{
      let d = ${p}half_at(${base}) * 0.25;
      let s = ${p}word_at(${base} + 2u + sub * 8u + 4u);
      let db = d * (0.5 + f32(s >> 28u));
      var sAcc = 0.0;
      for (var q = 0u; q < 4u; q++) {
        let idx = ${p}byte_at(${base} + 2u + sub * 8u + q) * 8u;
        let b7 = (s >> (q * 7u)) & 127u;
        let sg = b7 | ((countOneBits(b7) & 1u) << 7u);
        let xo = xb + q * 8u;
        for (var l = 0u; l < 8u; l++) {
          sAcc += grid_at(idx + l) * select(1.0, -1.0, ((sg >> l) & 1u) != 0u) * ${xBuf}[xo + l];
        }
      }
      ${acc} += db * sAcc;
    }`,
  },
  IQ1_M: {
    grid: IQ1_M_GRID,
    blockBytes: 56,
    body: (xBuf, p, acc, base) => `{
      var bits = 0u;
      for (var bk = 0u; bk < 4u; bk++) { bits |= (${p}byte_at(${base} + 49u + bk * 2u) >> 4u) << (bk * 4u); }
      let d = unpack2x16float(bits).x;
      let scw = ${p}byte_at(${base} + 48u + (sub >> 1u) * 2u) | (${p}byte_at(${base} + 49u + (sub >> 1u) * 2u) << 8u);
      let scSh = (sub & 1u) * 6u;
      let db0 = d * f32(2u * ((scw >> scSh) & 7u) + 1u);
      let db1 = d * f32(2u * ((scw >> (scSh + 3u)) & 7u) + 1u);
      for (var q = 0u; q < 4u; q++) {
        let g = sub * 4u + q;
        let h = (${p}byte_at(${base} + 32u + (g >> 1u)) >> ((g & 1u) * 4u)) & 15u;
        let idx = (${p}byte_at(${base} + g) | ((h & 7u) << 8u)) * 8u;
        let delta = select(0.125, -0.125, (h & 8u) != 0u);
        let db = select(db0, db1, q >= 2u);
        let xo = xb + q * 8u;
        var sAcc = 0.0;
        for (var l = 0u; l < 8u; l++) {
          sAcc += (grid_at(idx + l) + delta) * ${xBuf}[xo + l];
        }
        ${acc} += db * sAcc;
      }
    }`,
  },
  IQ1_S: {
    grid: IQ1_M_GRID,
    blockBytes: 50,
    body: (xBuf, p, acc, base) => `{
      let d = ${p}half_at(${base});
      let h = ${p}byte_at(${base} + 34u + sub * 2u) | (${p}byte_at(${base} + 35u + sub * 2u) << 8u);
      let db = d * f32(2u * ((h >> 12u) & 7u) + 1u);
      let delta = select(0.125, -0.125, (h & 32768u) != 0u);
      var sAcc = 0.0;
      for (var q = 0u; q < 4u; q++) {
        let g = sub * 4u + q;
        let idx = (${p}byte_at(${base} + 2u + g) | (((h >> (q * 3u)) & 7u) << 8u)) * 8u;
        let xo = xb + q * 8u;
        for (var l = 0u; l < 8u; l++) {
          sAcc += (grid_at(idx + l) + delta) * ${xBuf}[xo + l];
        }
      }
      ${acc} += db * sAcc;
    }`,
  },
};

const genericShaderCache = new Map<string, string>();
function genericFusedGateUpShader(kind: PackedKind, rowBytes: number, expertBytes: number): string {
  const key = `fgu:${kind}:${rowBytes}:${expertBytes}`;
  let s = genericShaderCache.get(key);
  if (s) return s;
  const fast = FAST_IQ_SUBBLOCK[kind];
  if (!fast) throw Error(`No fast fused gate+up shader for ${kind}`);
  s = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Wg: array<u32>;
@group(0) @binding(1) var<storage, read> Wu: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> topIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> mid: array<f32>;
var<workgroup> partG: array<f32, 64>;
var<workgroup> partU: array<f32, 64>;
${genericByteHelpers("Wg", "g_")}
${genericByteHelpers("Wu", "u_")}
${fast.grid}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x >> 4u;
  let k = li.x & 15u;
  let row = wg.x * 4u + r;
  let slot = wg.y;
  let t = wg.z;
  let e = topIds[t * 8u + slot];
  let baseByte = e * ${expertBytes}u + row * ${rowBytes}u;
  let xBase = t * 2048u;
  var accG = 0.0;
  var accU = 0.0;
  for (var it = k; it < 64u; it += 16u) {
    let sb = it >> 3u; let sub = it & 7u;
    let base = baseByte + sb * ${fast.blockBytes}u;
    let xb = xBase + it * 32u;
    ${fast.body("x", "g_", "accG", "base")}
    ${fast.body("x", "u_", "accU", "base")}
  }
  partG[li.x] = accG;
  partU[li.x] = accU;
  workgroupBarrier();
  for (var st = 8u; st > 0u; st >>= 1u) {
    if (k < st) {
      partG[li.x] += partG[li.x + st];
      partU[li.x] += partU[li.x + st];
    }
    workgroupBarrier();
  }
  if (k == 0u) {
    let vg = partG[r * 16u];
    let vu = partU[r * 16u];
    mid[(t * 8u + slot) * 512u + row] = (vg / (1.0 + exp(-vg))) * vu;
  }
}
`;
  genericShaderCache.set(key, s);
  return s;
}

function genericGateOrUpShader(kind: PackedKind, rowBytes: number, expertBytes: number, isUp: boolean, half = -1): string {
  const key = `gu:${kind}:${rowBytes}:${expertBytes}:${isUp ? 1 : 0}:${half}`;
  let s = genericShaderCache.get(key);
  if (s) return s;
  const fast = FAST_IQ_SUBBLOCK[kind];
  const deq = fast ? fast.grid : DEQ[kind as keyof typeof DEQ];
  if (!deq) throw Error(`No generic WGSL decoder for MoE kind ${kind}`);
  const guard = half === 0 ? "if (e >= 128u) { return; }" : half === 1 ? "if (e < 128u) { return; }" : "";
  const localE = half >= 0 ? "(e & 127u)" : "e";
  const inner = fast
    ? `for (var it = k; it < 64u; it += 16u) {
        let sb = it >> 3u; let sub = it & 7u;
        let base = baseByte + sb * ${fast.blockBytes}u;
        let xb = xBase + it * 32u;
        ${fast.body("x", "", "acc", "base")}
      }`
    : `for (var c = k; c < 2048u; c += 16u) { acc += deq(baseByte, c) * x[xBase + c]; }`;
  s = /* wgsl */ `
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> topIds: array<u32>;
@group(0) @binding(3) var<storage, read_write> mid: array<f32>;
var<workgroup> part: array<f32, 64>;
${genericByteHelpers("W")}
${deq}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x >> 4u;
  let k = li.x & 15u;
  let row = wg.x * 4u + r;
  let slot = wg.y;
  let t = wg.z;
  let e = topIds[t * 8u + slot];
  ${guard}
  let baseByte = ${localE} * ${expertBytes}u + row * ${rowBytes}u;
  let xBase = t * 2048u;
  var acc = 0.0;
  ${inner}
  part[li.x] = acc;
  workgroupBarrier();
  for (var st = 8u; st > 0u; st >>= 1u) {
    if (k < st) { part[li.x] += part[li.x + st]; }
    workgroupBarrier();
  }
  if (k == 0u) {
    let v = part[r * 16u];
    let idx = (t * 8u + slot) * 512u + row;
    ${isUp ? "mid[idx] = mid[idx] * v;" : "mid[idx] = v / (1.0 + exp(-v));"}
  }
}
`;
  genericShaderCache.set(key, s);
  return s;
}

function genericDownShader(kind: PackedKind, rowBytes: number, expertBytes: number, half = -1): string {
  const key = `dn:${kind}:${rowBytes}:${expertBytes}:${half}`;
  let s = genericShaderCache.get(key);
  if (s) return s;
  const fast = FAST_IQ_SUBBLOCK[kind];
  const deq = fast ? fast.grid : DEQ[kind as keyof typeof DEQ];
  if (!deq) throw Error(`No generic WGSL decoder for MoE kind ${kind}`);
  const match = half === 0 ? "if (e >= 128u) { continue; }" : half === 1 ? "if (e < 128u) { continue; }" : "";
  const localE = half >= 0 ? "(e & 127u)" : "e";
  const store = half === 1 ? "out[t * 2048u + row] += part[r * 8u];" : "out[t * 2048u + row] = part[r * 8u];";
  const inner = fast
    ? `for (var it = k; it < 16u; it += 8u) {
        let sb = it >> 3u; let sub = it & 7u;
        let base = baseByte + sb * ${fast.blockBytes}u;
        let xb = xBase + it * 32u;
        ${fast.body("mid", "", "acc", "base")}
      }`
    : `for (var c = k; c < 512u; c += 8u) { acc += deq(baseByte, c) * mid[xBase + c]; }`;
  s = /* wgsl */ `
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> mid: array<f32>;
@group(0) @binding(2) var<storage, read> topIds: array<u32>;
@group(0) @binding(3) var<storage, read> topWeights: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> part: array<f32, 64>;
${genericByteHelpers("W")}
${deq}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x >> 3u;
  let k = li.x & 7u;
  let row = wg.x * 8u + r;
  let t = wg.z;
  var total = 0.0;
  for (var slot = 0u; slot < 8u; slot++) {
    let e = topIds[t * 8u + slot];
    ${match}
    let wScale = topWeights[t * 8u + slot];
    let baseByte = ${localE} * ${expertBytes}u + row * ${rowBytes}u;
    let xBase = (t * 8u + slot) * 512u;
    var acc = 0.0;
    ${inner}
    total += wScale * acc;
  }
  part[li.x] = total;
  workgroupBarrier();
  for (var st = 4u; st > 0u; st >>= 1u) {
    if (k < st) { part[li.x] += part[li.x + st]; }
    workgroupBarrier();
  }
  if (k == 0u) {
    ${store}
  }
}
`;
  genericShaderCache.set(key, s);
  return s;
}

interface TensorSlot {
  kind: PackedKind;
  rowBytes: number;
  expertBytes: number;
  buf0: GPUBuffer;
  buf1?: GPUBuffer; // Only set for split >128 MiB Q4_K tensors
}

interface LayerBuffers {
  gate: TensorSlot;
  up: TensorSlot;
  down: TensorSlot;
  fastQ4K: boolean;
}

export class Qwen4GpuMoe {
  private layers = new Map<number, LayerBuffers>();
  private topIds: GPUBuffer;
  private topWeights: GPUBuffer;
  private mid: GPUBuffer;
  private maxTokens = 32;

  constructor(
    private gpu: Gpu,
    manifest: Qwen4Manifest & { paths: string[] },
    first: number,
    last: number,
    layerList?: number[],
  ) {
    const c = manifest.config;
    if (c.hidden !== 2048 || c.experts !== 256 || c.top_k !== 8) {
      throw Error("Qwen4GpuMoe requires hidden=2048, experts=256, top_k=8");
    }
    this.topIds = gpu.buffer(this.maxTokens * 8 * 4);
    this.topWeights = gpu.buffer(this.maxTokens * 8 * 4);
    this.mid = gpu.buffer(this.maxTokens * 8 * 512 * 4);

    const files = manifest.paths.map((p) => Deno.openSync(p, { read: true }));
    try {
      const readSlice = (shard: number, offset: number, length: number) => {
        const padded = (length + 3) & ~3;
        const buf = new Uint8Array(padded);
        const f = files[shard];
        f.seekSync(offset, Deno.SeekMode.Start);
        let at = 0;
        while (at < length) {
          const n = f.readSync(buf.subarray(at, length));
          if (n === null || n === 0) throw Error("Short GPU MoE read");
          at += n;
        }
        return gpu.upload(buf);
      };
      const loadTensor = (name: string): TensorSlot => {
        const t = manifest.tensors[name];
        if (!t || !isPackedKind(t.kind)) {
          throw Error(`Unsupported GPU MoE tensor ${name} (${t?.kind})`);
        }
        const expertBytes = Math.floor(t.nbytes / 256);
        if (t.kind === "Q4_K" && t.nbytes === 256 * 589824) {
          const half = 128 * 589824;
          return {
            kind: "Q4_K",
            rowBytes: t.row_bytes,
            expertBytes,
            buf0: readSlice(t.shard, t.offset, half),
            buf1: readSlice(t.shard, t.offset + half, half),
          };
        }
        if (t.nbytes > 128 * 1024 * 1024) {
          throw Error(`GPU MoE tensor ${name} (${t.kind}, ${t.nbytes} B) exceeds 128 MiB single binding`);
        }
        return {
          kind: t.kind as PackedKind,
          rowBytes: t.row_bytes,
          expertBytes,
          buf0: readSlice(t.shard, t.offset, t.nbytes),
        };
      };
      const targets = layerList ?? Array.from({ length: last - first }, (_, idx) => first + idx);
      for (const i of targets) {
        const p = `blk.${i}.`;
        const gate = loadTensor(p + "ffn_gate_exps.weight");
        const up = loadTensor(p + "ffn_up_exps.weight");
        const down = loadTensor(p + "ffn_down_exps.weight");
        const fastQ4K = Boolean(
          gate.kind === "Q4_K" && gate.buf1 &&
          up.kind === "Q4_K" && up.buf1 &&
          down.kind === "Q4_K" && down.buf1
        );
        this.layers.set(i, { gate, up, down, fastQ4K });
      }
    } finally {
      for (const f of files) f.close();
    }
  }

  hasLayer(layer: number) {
    return this.layers.has(layer);
  }

  encode(layer: number, h: GPUBuffer, scores: GPUBuffer, out: GPUBuffer, tokens: number) {
    if (tokens < 1 || tokens > this.maxTokens) throw Error("Qwen4GpuMoe token count out of range");
    const L = this.layers.get(layer);
    if (!L) throw Error(`Missing GPU MoE layer ${layer}`);
    this.gpu.dispatch("moe_topk", MOE_TOPK, [scores, this.topIds, this.topWeights], [tokens, 1, 1]);
    if (L.fastQ4K) {
      this.gpu.dispatch("moe_gate_up_q4k", MOE_GATE_UP_Q4K, [
        L.gate.buf0, L.gate.buf1!, L.up.buf0, L.up.buf1!, h, this.topIds, this.mid,
      ], [128, 8, tokens]);
      this.gpu.dispatch("moe_down_q4k", MOE_DOWN_Q4K, [
        L.down.buf0, L.down.buf1!, this.mid, this.topIds, this.topWeights, out,
      ], [256, 1, tokens]);
      return;
    }
    if (!L.gate.buf1 && !L.up.buf1 && L.gate.kind === L.up.kind && FAST_IQ_SUBBLOCK[L.gate.kind]) {
      this.gpu.dispatch(
        `moe_fgu_${L.gate.kind}`,
        genericFusedGateUpShader(L.gate.kind, L.gate.rowBytes, L.gate.expertBytes),
        [L.gate.buf0, L.up.buf0, h, this.topIds, this.mid],
        [128, 8, tokens],
      );
    } else {
      const runGU = (slot: TensorSlot, isUp: boolean) => {
        const tag = isUp ? "moe_up" : "moe_gate";
        if (slot.buf1) {
          this.gpu.dispatch(`${tag}_${slot.kind}_h0`, genericGateOrUpShader(slot.kind, slot.rowBytes, slot.expertBytes, isUp, 0), [slot.buf0, h, this.topIds, this.mid], [128, 8, tokens]);
          this.gpu.dispatch(`${tag}_${slot.kind}_h1`, genericGateOrUpShader(slot.kind, slot.rowBytes, slot.expertBytes, isUp, 1), [slot.buf1, h, this.topIds, this.mid], [128, 8, tokens]);
        } else {
          this.gpu.dispatch(`${tag}_${slot.kind}`, genericGateOrUpShader(slot.kind, slot.rowBytes, slot.expertBytes, isUp, -1), [slot.buf0, h, this.topIds, this.mid], [128, 8, tokens]);
        }
      };
      runGU(L.gate, false);
      runGU(L.up, true);
    }
    if (L.down.buf1) {
      this.gpu.dispatch(`moe_down_${L.down.kind}_h0`, genericDownShader(L.down.kind, L.down.rowBytes, L.down.expertBytes, 0), [L.down.buf0, this.mid, this.topIds, this.topWeights, out], [256, 1, tokens]);
      this.gpu.dispatch(`moe_down_${L.down.kind}_h1`, genericDownShader(L.down.kind, L.down.rowBytes, L.down.expertBytes, 1), [L.down.buf1, this.mid, this.topIds, this.topWeights, out], [256, 1, tokens]);
    } else {
      this.gpu.dispatch(`moe_down_${L.down.kind}`, genericDownShader(L.down.kind, L.down.rowBytes, L.down.expertBytes, -1), [L.down.buf0, this.mid, this.topIds, this.topWeights, out], [256, 1, tokens]);
    }
  }

  destroy() {
    this.gpu.release(this.topIds);
    this.gpu.release(this.topWeights);
    this.gpu.release(this.mid);
    for (const L of this.layers.values()) {
      for (const s of [L.gate, L.up, L.down]) {
        this.gpu.release(s.buf0);
        if (s.buf1) this.gpu.release(s.buf1);
      }
    }
    this.layers.clear();
  }
}
