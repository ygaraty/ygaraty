
struct P { tokens: u32, splits: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read> ml: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> qg: array<f32>;     // [T, 16*512]: gate at +256
@group(0) @binding(3) var<storage, read_write> out: array<f32>; // [T, 16*256]
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let t = wg.x / 16u; let h = wg.x % 16u; let d = li.x;
  var mm = -3.0e38;
  for (var s = 0u; s < p.splits; s++) { mm = max(mm, ml[(t * p.splits + s) * 16u + h].x); }
  var l = 0.0; var o = 0.0;
  for (var s = 0u; s < p.splits; s++) {
    let i = (t * p.splits + s) * 16u + h;
    let f = exp(ml[i].x - mm);
    l += ml[i].y * f;
    o += part[i * 256u + d] * f;
  }
  let gate = qg[t * 8192u + h * 512u + 256u + d];
  out[t * 4096u + h * 256u + d] = o / l / (1.0 + exp(-gate));
}