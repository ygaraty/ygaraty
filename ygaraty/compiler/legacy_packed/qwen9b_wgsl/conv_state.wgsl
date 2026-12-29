
struct P { tokens: u32, channels: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.channels) { return; }
  var v: array<f32, 3>;
  for (var i = 0; i < 3; i++) {
    let t = i32(p.tokens) - 3 + i;  // the new state's i-th row is input t
    if (t >= 0) { v[i] = x[u32(t) * p.channels + c]; }
    else { v[i] = state[u32(3 + t) * p.channels + c]; }
  }
  for (var i = 0u; i < 3u; i++) { state[i * p.channels + c] = v[i]; }
}