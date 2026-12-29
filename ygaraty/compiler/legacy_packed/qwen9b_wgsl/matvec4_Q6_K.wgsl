

struct P { rows: u32, cols: u32, tokens: u32, row_bytes: u32,
           x_stride: u32, x_offset: u32, y_stride: u32, y_offset: u32,
           accumulate: u32, row_base: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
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
var<workgroup> part: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x / 16u; let k = li.x % 16u;
  let row = (wg.x + wg.z * 65535u) * 4u + r;
  let t0 = wg.y * 4u;
  let n = min(4u, p.tokens - t0);
  var xb: array<u32, 4>;
  for (var t = 0u; t < 4u; t++) { xb[t] = ((t0 + min(t, n - 1u)) * p.x_stride + p.x_offset) / 4u; }
  var acc = vec4<f32>(0.0);
  if (row < p.rows) {
    let items = p.cols / 64u;
    for (var it = k; it < items; it += 16u) {
      let sb = it / 4u; let g = it % 4u;
      let b = row * p.row_bytes + sb * 210u;
      
      let h = g / 2u; let c = g % 2u;
      let d = half_at(b + 208u); let si = b + 192u + 8u * h + 2u * c;
      let la = d * sbyte_at(si); let lb = d * sbyte_at(si + 1u);
      let ha = d * sbyte_at(si + 4u); let hb = d * sbyte_at(si + 5u);
      let qo = b + 64u * h + 32u * c; let ho = b + 128u + 32u * h;
      let el = 128u * h + 32u * c; let eh = el + 64u;
      let xl = sb * 64u + el / 4u; let xh = sb * 64u + eh / 4u;
      for (var i = 0u; i < 8u; i++) {
        
      let qv = bytes4(word_at(qo + 4u * i)); let hv = bytes4(word_at(ho + 4u * i));
      let sl = select(la, lb, i >= 4u); let sh = select(ha, hb, i >= 4u);
      let lo = sl * (vec4<f32>((qv & vec4<u32>(15u)) | (((hv >> vec4<u32>(2u * c)) & vec4<u32>(3u)) << vec4<u32>(4u))) - 32.0);
      let hi = sh * (vec4<f32>((qv >> vec4<u32>(4u)) | (((hv >> vec4<u32>(4u + 2u * c)) & vec4<u32>(3u)) << vec4<u32>(4u))) - 32.0);
        acc[0] += dot(lo, x[xb[0] + xl + i]) + dot(hi, x[xb[0] + xh + i]);
        acc[1] += dot(lo, x[xb[1] + xl + i]) + dot(hi, x[xb[1] + xh + i]);
        acc[2] += dot(lo, x[xb[2] + xl + i]) + dot(hi, x[xb[2] + xh + i]);
        acc[3] += dot(lo, x[xb[3] + xl + i]) + dot(hi, x[xb[3] + xh + i]);
      }
    }
  }
  part[li.x] = acc;
  workgroupBarrier();
  for (var s = 8u; s > 0u; s >>= 1u) {
    if (k < s) { part[li.x] += part[li.x + s]; }
    workgroupBarrier();
  }
  if (row < p.rows && k < n) {
    let i = (t0 + k) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + part[r * 16u][k]; } else { y[i] = part[r * 16u][k]; }
  }
}