
struct P { tokens: u32, heads: u32, stride: u32, head_stride: u32, position: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> inv_freq: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let t = wg.x / p.heads; let h = wg.x % p.heads; let i = li.x;
  let angle = f32(p.position + t) * inv_freq[i];
  let c = cos(angle); let s = sin(angle);
  let b = t * p.stride + h * p.head_stride;
  let x1 = x[b + i]; let x2 = x[b + i + 32u];
  x[b + i] = x1 * c - x2 * s;
  x[b + i + 32u] = x2 * c + x1 * s;
}