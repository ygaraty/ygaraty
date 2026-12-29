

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
  let xb = p.x_offset / 4u;
  var acc = vec4<f32>(0.0);
  if (row < p.rows) {
    let items = p.cols / 64u;
    let part_i = k % 4u;
    for (var it = k / 4u; it < items; it += 4u) {
      let sb = it / 4u; let g = it % 4u;
      let b = row * p.row_bytes + sb * 272u;
      
      let qa = b + 68u * g;
      let sl = half_at(qa); let sh = half_at(qa + 34u);
      let qo = qa + 2u; let ho = qa + 36u;
      let el = 64u * g; let eh = el + 32u;
      let xl = xb + sb * 64u + el / 4u; let xh = xb + sb * 64u + eh / 4u;
      for (var j = 0u; j < 2u; j++) {
        let i = part_i * 2u + j;
        
      let lv = bitcast<vec4<i32>>(bytes4(word_at(qo + 4u * i)) << vec4<u32>(24u)) >> vec4<u32>(24u);
      let hv = bitcast<vec4<i32>>(bytes4(word_at(ho + 4u * i)) << vec4<u32>(24u)) >> vec4<u32>(24u);
      let lo = sl * vec4<f32>(lv);
      let hi = sh * vec4<f32>(hv);
        acc += lo * x[xl + i] + hi * x[xh + i];
      }
    }
  }
  part[li.x] = acc;
  workgroupBarrier();
  for (var s = 8u; s > 0u; s >>= 1u) {
    if (k < s) { part[li.x] += part[li.x + s]; }
    workgroupBarrier();
  }
  if (row < p.rows && k == 0u) {
    let i = (0u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[li.x], vec4<f32>(1.0)); }
  }
}