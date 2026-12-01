
struct P { rows: u32, cols: u32, tokens: u32, row_bytes: u32,
           x_stride: u32, x_offset: u32, y_stride: u32, y_offset: u32,
           accumulate: u32, row_base: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> part: array<f32, 512>;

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
    let b = base + (e / 32u) * 18u; let j = e % 32u;
    let q = (byte_at(b + 2u + j % 16u) >> ((j / 16u) * 4u)) & 15u;
    return half_at(b) * (f32(q) - 8.0);
  }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let row = wg.x + wg.z * 65535u;
  if (row >= p.rows) { return; }
  let t0 = wg.y * 8u;
  var acc: array<f32, 8>;
  let base = row * p.row_bytes;
  for (var e = li.x; e < p.cols; e += 64u) {
    let v = deq(base, e);
    for (var t = 0u; t < 8u; t++) {
      if (t0 + t < p.tokens) { acc[t] += v * x[(t0 + t) * p.x_stride + p.x_offset + e]; }
    }
  }
  for (var t = 0u; t < 8u; t++) { part[t * 64u + li.x] = acc[t]; }
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li.x < s) {
      for (var t = 0u; t < 8u; t++) { part[t * 64u + li.x] += part[t * 64u + li.x + s]; }
    }
    workgroupBarrier();
  }
  if (li.x < 8u && t0 + li.x < p.tokens) {
    let i = (t0 + li.x) * p.y_stride + p.y_offset + p.row_base + row;
    let v = part[li.x * 64u];
    if (p.accumulate == 1u) { y[i] = y[i] + v; } else { y[i] = v; }
  }
}