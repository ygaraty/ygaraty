
struct P { tokens: u32, channels: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
fn input(t: i32, c: u32) -> f32 {
  if (t >= 0) { return x[u32(t) * p.channels + c]; }
  return state[u32(3 + t) * p.channels + c];
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let t = gid.y;
  if (c >= p.channels || t >= p.tokens) { return; }
  var s = 0.0;
  for (var k = 0u; k < 4u; k++) { s += wt[c * 4u + k] * input(i32(t) + i32(k) - 3, c); }
  y[t * p.channels + c] = s / (1.0 + exp(-s));
}