
struct P { size: u32, groups: u32, in_stride: u32, in_group: u32,
           out_stride: u32, out_group: u32, gate_stride: u32, gate_group: u32,
           in_offset: u32, out_offset: u32, gate_offset: u32, use_gate: u32,
           eps: f32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let t = wg.x / p.groups; let g = wg.x % p.groups;
  let xi = t * p.in_stride + g * p.in_group + p.in_offset;
  var s = 0.0;
  for (var e = li.x; e < p.size; e += 256u) { let v = x[xi + e]; s += v * v; }
  part[li.x] = s;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li.x < k) { part[li.x] += part[li.x + k]; }
    workgroupBarrier();
  }
  let r = inverseSqrt(part[0] / f32(p.size) + p.eps);
  let yi = t * p.out_stride + g * p.out_group + p.out_offset;
  let gi = t * p.gate_stride + g * p.gate_group + p.gate_offset;
  for (var e = li.x; e < p.size; e += 256u) {
    var v = x[xi + e] * r * wt[e];
    if (p.use_gate == 1u) { let z = gate[gi + e]; v = v * (z / (1.0 + exp(-z))); }
    y[yi + e] = v;
  }
}