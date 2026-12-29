
struct P { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var v = -3.0e38; var i = 0xffffffffu;
  for (var e = li.x; e < p.n; e += 256u) {
    if (x[e] > v) { v = x[e]; i = e; }
  }
  bv[li.x] = v; bi[li.x] = i;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li.x < s) {
      let ov = bv[li.x + s]; let oi = bi[li.x + s];
      if (ov > bv[li.x] || (ov == bv[li.x] && oi < bi[li.x])) { bv[li.x] = ov; bi[li.x] = oi; }
    }
    workgroupBarrier();
  }
  if (li.x == 0u) { out[0] = bi[0]; }
}