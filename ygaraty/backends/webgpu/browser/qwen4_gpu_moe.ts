// Full GPU-resident Q4_K routed MoE for Qwen4-35B-A3B (zero CPU router readbacks).
// Splits each 256-expert table into two 128-expert (72 MiB) buffers to stay within
// WebGPU's default 128 MiB maxStorageBufferBindingSize and <= 8 storage buffers/stage.
import type { Gpu } from "./qwen35_gpu.mjs";
import type { Qwen4Manifest } from "./qwen4_gpu.mjs";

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

interface LayerBuffers {
  gate0: GPUBuffer;
  gate1: GPUBuffer;
  up0: GPUBuffer;
  up1: GPUBuffer;
  down0: GPUBuffer;
  down1: GPUBuffer;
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
  ) {
    const c = manifest.config;
    if (c.hidden !== 2048 || c.experts !== 256 || c.top_k !== 8) {
      throw Error("Qwen4GpuMoe requires hidden=2048, experts=256, top_k=8");
    }
    this.topIds = gpu.buffer(this.maxTokens * 8 * 4);
    this.topWeights = gpu.buffer(this.maxTokens * 8 * 4);
    this.mid = gpu.buffer(this.maxTokens * 8 * 512 * 4);

    const files = manifest.paths.map((p) => Deno.openSync(p, { read: true }));
    const halfBytes = 128 * 589824; // 72 MiB
    const tmp = new Uint8Array(halfBytes);
    try {
      const uploadHalf = (name: string, half: number) => {
        const t = manifest.tensors[name];
        if (!t || t.kind !== "Q4_K" || t.nbytes !== 2 * halfBytes) {
          throw Error(`Expected 144 MiB Q4_K expert tensor for ${name}`);
        }
        const f = files[t.shard];
        f.seekSync(t.offset + half * halfBytes, Deno.SeekMode.Start);
        let at = 0;
        while (at < halfBytes) {
          const n = f.readSync(tmp.subarray(at));
          if (n === null || n === 0) throw Error("Short GPU MoE read");
          at += n;
        }
        return gpu.upload(tmp);
      };
      for (let i = first; i < last; i++) {
        const p = `blk.${i}.`;
        this.layers.set(i, {
          gate0: uploadHalf(p + "ffn_gate_exps.weight", 0),
          gate1: uploadHalf(p + "ffn_gate_exps.weight", 1),
          up0: uploadHalf(p + "ffn_up_exps.weight", 0),
          up1: uploadHalf(p + "ffn_up_exps.weight", 1),
          down0: uploadHalf(p + "ffn_down_exps.weight", 0),
          down1: uploadHalf(p + "ffn_down_exps.weight", 1),
        });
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
    this.gpu.dispatch("moe_gate_up_q4k", MOE_GATE_UP_Q4K, [
      L.gate0, L.gate1, L.up0, L.up1, h, this.topIds, this.mid,
    ], [128, 8, tokens]);
    this.gpu.dispatch("moe_down_q4k", MOE_DOWN_Q4K, [
      L.down0, L.down1, this.mid, this.topIds, this.topWeights, out,
    ], [256, 1, tokens]);
  }

  destroy() {
    this.gpu.release(this.topIds);
    this.gpu.release(this.topWeights);
    this.gpu.release(this.mid);
    for (const L of this.layers.values()) {
      this.gpu.release(L.gate0);
      this.gpu.release(L.gate1);
      this.gpu.release(L.up0);
      this.gpu.release(L.up1);
      this.gpu.release(L.down0);
      this.gpu.release(L.down1);
    }
    this.layers.clear();
  }
}
