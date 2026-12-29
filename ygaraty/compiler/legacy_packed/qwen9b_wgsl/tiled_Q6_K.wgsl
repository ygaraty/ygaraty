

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
var<workgroup> xs: array<vec4<f32>, 1024>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let r = li.x / 4u; let g = li.x % 4u;
  let row = wg.x * 16u + r;
  let t0 = wg.y * 16u;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  let blocks = p.cols / 256u;
  for (var sb = 0u; sb < blocks; sb++) {
    workgroupBarrier();
    for (var j = 0u; j < 16u; j++) {
      var v = vec4<f32>(0.0);
      if (t0 + j < p.tokens) { v = x[((t0 + j) * p.x_stride + p.x_offset) / 4u + sb * 64u + li.x]; }
      xs[j * 64u + li.x] = v;
    }
    workgroupBarrier();
    if (row < p.rows) {
      let b = row * p.row_bytes + sb * 210u;
      
      let h = g / 2u; let c = g % 2u;
      let d = half_at(b + 208u); let si = b + 192u + 8u * h + 2u * c;
      let la = d * sbyte_at(si); let lb = d * sbyte_at(si + 1u);
      let ha = d * sbyte_at(si + 4u); let hb = d * sbyte_at(si + 5u);
      let qo = b + 64u * h + 32u * c; let ho = b + 128u + 32u * h;
      let el = 128u * h + 32u * c; let eh = el + 64u;
      for (var i = 0u; i < 8u; i++) {
        
      let qv = bytes4(word_at(qo + 4u * i)); let hv = bytes4(word_at(ho + 4u * i));
      let sl = select(la, lb, i >= 4u); let sh = select(ha, hb, i >= 4u);
      let lo = sl * (vec4<f32>((qv & vec4<u32>(15u)) | (((hv >> vec4<u32>(2u * c)) & vec4<u32>(3u)) << vec4<u32>(4u))) - 32.0);
      let hi = sh * (vec4<f32>((qv >> vec4<u32>(4u)) | (((hv >> vec4<u32>(4u + 2u * c)) & vec4<u32>(3u)) << vec4<u32>(4u))) - 32.0);
        let cl = el / 4u + i; let ch = eh / 4u + i;
        a0[0] += dot(lo, xs[0u + cl]) + dot(hi, xs[0u + ch]);
        a0[1] += dot(lo, xs[64u + cl]) + dot(hi, xs[64u + ch]);
        a0[2] += dot(lo, xs[128u + cl]) + dot(hi, xs[128u + ch]);
        a0[3] += dot(lo, xs[192u + cl]) + dot(hi, xs[192u + ch]);
        a1[0] += dot(lo, xs[256u + cl]) + dot(hi, xs[256u + ch]);
        a1[1] += dot(lo, xs[320u + cl]) + dot(hi, xs[320u + ch]);
        a1[2] += dot(lo, xs[384u + cl]) + dot(hi, xs[384u + ch]);
        a1[3] += dot(lo, xs[448u + cl]) + dot(hi, xs[448u + ch]);
        a2[0] += dot(lo, xs[512u + cl]) + dot(hi, xs[512u + ch]);
        a2[1] += dot(lo, xs[576u + cl]) + dot(hi, xs[576u + ch]);
        a2[2] += dot(lo, xs[640u + cl]) + dot(hi, xs[640u + ch]);
        a2[3] += dot(lo, xs[704u + cl]) + dot(hi, xs[704u + ch]);
        a3[0] += dot(lo, xs[768u + cl]) + dot(hi, xs[768u + ch]);
        a3[1] += dot(lo, xs[832u + cl]) + dot(hi, xs[832u + ch]);
        a3[2] += dot(lo, xs[896u + cl]) + dot(hi, xs[896u + ch]);
        a3[3] += dot(lo, xs[960u + cl]) + dot(hi, xs[960u + ch]);
      }
    }
  }
  workgroupBarrier();
  xs[li.x * 4u + 0u] = a0; xs[li.x * 4u + 1u] = a1; xs[li.x * 4u + 2u] = a2; xs[li.x * 4u + 3u] = a3;
  workgroupBarrier();
  let rr = li.x / 4u; let qq = li.x % 4u;  // row rr, tokens 4qq..4qq+3
  let orow = wg.x * 16u + rr;
  let s = xs[(rr * 4u) * 4u + qq] + xs[(rr * 4u + 1u) * 4u + qq] + xs[(rr * 4u + 2u) * 4u + qq] + xs[(rr * 4u + 3u) * 4u + qq];
  if (orow < p.rows) {
    for (var k = 0u; k < 4u; k++) {
      let t = t0 + 4u * qq + k;
      if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + orow;
    if (p.accumulate == 1u) { y[i] = y[i] + s[k]; } else { y[i] = s[k]; }
  }
    }
  }
}