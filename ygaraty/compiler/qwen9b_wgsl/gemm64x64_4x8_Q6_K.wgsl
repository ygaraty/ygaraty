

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
var<workgroup> ws: array<f32, 2048>;
var<workgroup> xs: array<f32, 2048>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let tid = li.x;
  let r0 = wg.x * 64u; let t0 = wg.y * 64u;
  let tr = tid % 16u; let tc = tid / 16u;
  // decode: row dr of the tile, words di..di+WPT-1 of the step's unit
  let dr = tid / 2u; let di = (tid % 2u) * 4u;
  let drow = min(r0 + dr, p.rows - 1u);
  var a0_0 = vec4<f32>(0.0); var sa0_0 = vec4<f32>(0.0); var a0_1 = vec4<f32>(0.0); var sa0_1 = vec4<f32>(0.0); var a1_0 = vec4<f32>(0.0); var sa1_0 = vec4<f32>(0.0); var a1_1 = vec4<f32>(0.0); var sa1_1 = vec4<f32>(0.0); var a2_0 = vec4<f32>(0.0); var sa2_0 = vec4<f32>(0.0); var a2_1 = vec4<f32>(0.0); var sa2_1 = vec4<f32>(0.0); var a3_0 = vec4<f32>(0.0); var sa3_0 = vec4<f32>(0.0); var a3_1 = vec4<f32>(0.0); var sa3_1 = vec4<f32>(0.0);
  let steps = p.cols / 32u;
  for (var st = 0u; st < steps; st++) {
    if (st % 8u == 0u) { sa0_0 += a0_0; a0_0 = vec4<f32>(0.0); sa0_1 += a0_1; a0_1 = vec4<f32>(0.0); sa1_0 += a1_0; a1_0 = vec4<f32>(0.0); sa1_1 += a1_1; a1_1 = vec4<f32>(0.0); sa2_0 += a2_0; a2_0 = vec4<f32>(0.0); sa2_1 += a2_1; a2_1 = vec4<f32>(0.0); sa3_0 += a3_0; a3_0 = vec4<f32>(0.0); sa3_1 += a3_1; a3_1 = vec4<f32>(0.0); }
    workgroupBarrier();
    {
      let b = drow * p.row_bytes + (st / 8u) * 210u; let j = st % 8u;
      
      let h = j / 4u; let d = half_at(b + 208u);
      let s0 = d * sbyte_at(b + 192u + 2u * j); let s1 = d * sbyte_at(b + 193u + 2u * j);
      let qo = b + 64u * h + 32u * (j % 2u); let ho = b + 128u + 32u * h;
      let sh = vec4<u32>(((j % 4u) / 2u) * 4u); let hs = vec4<u32>((j % 4u) * 2u);
      for (var w = 0u; w < 4u; w++) {
        let i = di + w;
        let v = select(s0, s1, i >= 4u) * (vec4<f32>(((bytes4(word_at(qo + 4u * i)) >> sh) & vec4<u32>(15u)) | (((bytes4(word_at(ho + 4u * i)) >> hs) & vec4<u32>(3u)) << vec4<u32>(4u))) - 32.0);
        let k = 4u * i;
        ws[(k) * 64u + dr] = v.x; ws[(k + 1u) * 64u + dr] = v.y;
        ws[(k + 2u) * 64u + dr] = v.z; ws[(k + 3u) * 64u + dr] = v.w;
      }
    }
    for (var q = 0u; q < 4u; q++) {
      let e = tid + q * 128u; let t = e / 8u; let c = e % 8u;
      var v = vec4<f32>(0.0);
      if (t0 + t < p.tokens) { v = x[((t0 + t) * p.x_stride + p.x_offset) / 4u + st * 8u + c]; }
      xs[(4u * c) * 64u + t] = v.x; xs[(4u * c + 1u) * 64u + t] = v.y;
      xs[(4u * c + 2u) * 64u + t] = v.z; xs[(4u * c + 3u) * 64u + t] = v.w;
    }
    workgroupBarrier();
    for (var k = 0u; k < 32u; k++) {
      let w0 = vec4<f32>(ws[k * 64u + tr * 4u + 0u], ws[k * 64u + tr * 4u + 1u], ws[k * 64u + tr * 4u + 2u], ws[k * 64u + tr * 4u + 3u]);
      let x0 = vec4<f32>(xs[k * 64u + tc * 8u + 0u], xs[k * 64u + tc * 8u + 1u], xs[k * 64u + tc * 8u + 2u], xs[k * 64u + tc * 8u + 3u]);
      let x1 = vec4<f32>(xs[k * 64u + tc * 8u + 4u], xs[k * 64u + tc * 8u + 5u], xs[k * 64u + tc * 8u + 6u], xs[k * 64u + tc * 8u + 7u]);
      a0_0 += w0[0] * x0;
      a0_1 += w0[0] * x1;
      a1_0 += w0[1] * x0;
      a1_1 += w0[1] * x1;
      a2_0 += w0[2] * x0;
      a2_1 += w0[2] * x1;
      a3_0 += w0[3] * x0;
      a3_1 += w0[3] * x1;
    }
  }
  sa0_0 += a0_0; sa0_1 += a0_1; sa1_0 += a1_0; sa1_1 += a1_1; sa2_0 += a2_0; sa2_1 += a2_1; sa3_0 += a3_0; sa3_1 += a3_1;
  {
    let row = r0 + tr * 4u + 0u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 0u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa0_0[q]; } else { y[i] = sa0_0[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 0u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 4u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa0_1[q]; } else { y[i] = sa0_1[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 1u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 0u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa1_0[q]; } else { y[i] = sa1_0[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 1u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 4u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa1_1[q]; } else { y[i] = sa1_1[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 2u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 0u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa2_0[q]; } else { y[i] = sa2_0[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 2u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 4u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa2_1[q]; } else { y[i] = sa2_1[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 3u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 0u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa3_0[q]; } else { y[i] = sa3_0[q]; }
  }
      }
    }
  }
  {
    let row = r0 + tr * 4u + 3u;
    if (row < p.rows) {
      for (var q = 0u; q < 4u; q++) {
        let t = t0 + tc * 8u + 4u + q;
        if (t < p.tokens) {
    let i = (t) * p.y_stride + p.y_offset + p.row_base + row;
    if (p.accumulate == 1u) { y[i] = y[i] + sa3_1[q]; } else { y[i] = sa3_1[q]; }
  }
      }
    }
  }
}