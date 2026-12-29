
struct P { first: u32, count: u32, cols: u32, row_bytes: u32, tokens: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;

fn byte_at(o: u32) -> u32 { return (w[o >> 2u] >> ((o & 3u) * 8u)) & 0xffu; }
fn word_at(o: u32) -> u32 {
  let s = (o & 3u) * 8u; let i = o >> 2u;
  if (s == 0u) { return w[i]; }
  return (w[i] >> s) | (w[i + 1u] << (32u - s));
}
fn bytes4(v: u32) -> vec4<u32> { return (vec4<u32>(v) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u); }
fn half_at(o: u32) -> f32 { return unpack2x16float(byte_at(o) | (byte_at(o + 1u) << 8u)).x; }
fn sbyte_at(o: u32) -> f32 { return f32(bitcast<i32>(byte_at(o) << 24u) >> 24u); }
fn scale_min(b: u32, j: u32) -> vec2<f32> {
  // Q4_K / Q5_K 6-bit scale and min of sub-block j, from 12 bytes at b
  if (j < 4u) {
    return vec2<f32>(f32(byte_at(b + j) & 63u), f32(byte_at(b + j + 4u) & 63u));
  }
  let s = (byte_at(b + j + 4u) & 15u) | ((byte_at(b + j - 4u) >> 6u) << 4u);
  let m = (byte_at(b + j + 4u) >> 4u) | ((byte_at(b + j) >> 6u) << 4u);
  return vec2<f32>(f32(s), f32(m));
}
fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 210u; let j = e % 256u;
    let h = j / 128u; let r = j % 128u;
    let lo = (byte_at(b + h * 64u + r % 64u) >> ((r / 64u) * 4u)) & 15u;
    let hi = (byte_at(b + 128u + h * 32u + r % 32u) >> ((r / 32u) * 2u)) & 3u;
    let q = f32(i32(lo | (hi << 4u)) - 32);
    return half_at(b + 208u) * sbyte_at(b + 192u + j / 16u) * q;
  }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let t = wg.x;
  let id = ids[t];
  if (id < p.first || id >= p.first + p.count) { return; }
  let base = (id - p.first) * p.row_bytes;
  for (var e = li.x; e < p.cols; e += 256u) { y[t * p.cols + e] = deq(base, e); }
}