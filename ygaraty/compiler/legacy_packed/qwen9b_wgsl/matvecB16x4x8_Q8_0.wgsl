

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
var<workgroup> part: array<vec4<f32>, 512>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x / 16u; let k = li.x % 16u;
  let row = (wg.x + wg.z * 65535u) * 4u + r;
  let wrow = select(0u, row, row < p.rows);
  let items = p.cols / 64u;
  let part_i = k % 4u;
  for (var t0 = 0u; t0 < p.tokens; t0 += 8u) {
    let xb0 = ((t0 + min(0u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc0 = vec4<f32>(0.0);
    let xb1 = ((t0 + min(1u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc1 = vec4<f32>(0.0);
    let xb2 = ((t0 + min(2u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc2 = vec4<f32>(0.0);
    let xb3 = ((t0 + min(3u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc3 = vec4<f32>(0.0);
    let xb4 = ((t0 + min(4u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc4 = vec4<f32>(0.0);
    let xb5 = ((t0 + min(5u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc5 = vec4<f32>(0.0);
    let xb6 = ((t0 + min(6u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc6 = vec4<f32>(0.0);
    let xb7 = ((t0 + min(7u, p.tokens - 1u - t0)) * p.x_stride + p.x_offset) / 4u; var acc7 = vec4<f32>(0.0);
    for (var it = k / 4u; it < items; it += 4u) {
      let sb = it / 4u; let g = it % 4u;
      let b = wrow * p.row_bytes + sb * 272u;
      
      let qa = b + 68u * g;
      let sl = half_at(qa); let sh = half_at(qa + 34u);
      let qo = qa + 2u; let ho = qa + 36u;
      let el = 64u * g; let eh = el + 32u;
      let xo = sb * 64u;
      for (var j = 0u; j < 2u; j++) {
        let i = part_i * 2u + j;
        
      let lv = bitcast<vec4<i32>>(bytes4(word_at(qo + 4u * i)) << vec4<u32>(24u)) >> vec4<u32>(24u);
      let hv = bitcast<vec4<i32>>(bytes4(word_at(ho + 4u * i)) << vec4<u32>(24u)) >> vec4<u32>(24u);
      let lo = sl * vec4<f32>(lv);
      let hi = sh * vec4<f32>(hv);
        { let xl = xb0 + xo + el / 4u; let xh = xb0 + xo + eh / 4u; acc0 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb1 + xo + el / 4u; let xh = xb1 + xo + eh / 4u; acc1 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb2 + xo + el / 4u; let xh = xb2 + xo + eh / 4u; acc2 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb3 + xo + el / 4u; let xh = xb3 + xo + eh / 4u; acc3 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb4 + xo + el / 4u; let xh = xb4 + xo + eh / 4u; acc4 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb5 + xo + el / 4u; let xh = xb5 + xo + eh / 4u; acc5 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb6 + xo + el / 4u; let xh = xb6 + xo + eh / 4u; acc6 += lo * x[xl + i] + hi * x[xh + i]; }
        { let xl = xb7 + xo + el / 4u; let xh = xb7 + xo + eh / 4u; acc7 += lo * x[xl + i] + hi * x[xh + i]; }
      }
    }
    part[0u + li.x] = acc0; part[64u + li.x] = acc1; part[128u + li.x] = acc2; part[192u + li.x] = acc3; part[256u + li.x] = acc4; part[320u + li.x] = acc5; part[384u + li.x] = acc6; part[448u + li.x] = acc7;
    workgroupBarrier();
    for (var s = 8u; s > 0u; s >>= 1u) {
      if (k < s) { part[0u + li.x] += part[0u + li.x + s]; part[64u + li.x] += part[64u + li.x + s]; part[128u + li.x] += part[128u + li.x + s]; part[192u + li.x] += part[192u + li.x + s]; part[256u + li.x] += part[256u + li.x + s]; part[320u + li.x] += part[320u + li.x + s]; part[384u + li.x] += part[384u + li.x + s]; part[448u + li.x] += part[448u + li.x + s]; }
      workgroupBarrier();
    }
    if (row < p.rows && k == 0u) {
      if (t0 + 0u < p.tokens) {
    let i = (t0 + 0u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[0u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[0u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 1u < p.tokens) {
    let i = (t0 + 1u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[64u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[64u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 2u < p.tokens) {
    let i = (t0 + 2u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[128u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[128u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 3u < p.tokens) {
    let i = (t0 + 3u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[192u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[192u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 4u < p.tokens) {
    let i = (t0 + 4u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[256u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[256u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 5u < p.tokens) {
    let i = (t0 + 5u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[320u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[320u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 6u < p.tokens) {
    let i = (t0 + 6u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[384u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[384u + li.x], vec4<f32>(1.0)); }
  }
      if (t0 + 7u < p.tokens) {
    let i = (t0 + 7u) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + dot(part[448u + li.x], vec4<f32>(1.0)); } else { y[i] = dot(part[448u + li.x], vec4<f32>(1.0)); }
  }
    }
    workgroupBarrier();
  }
}