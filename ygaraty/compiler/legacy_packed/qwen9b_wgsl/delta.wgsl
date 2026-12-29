
struct P { tokens: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> qkv: array<f32>;     // [T, 8192] after conv
@group(0) @binding(1) var<storage, read> ab: array<f32>;      // [T, 64]: a (32) then b (32)
@group(0) @binding(2) var<storage, read> head: array<f32>;    // [64]: ssm_a (32) then dt_bias (32)
@group(0) @binding(3) var<storage, read_write> S: array<f32>; // [32][128 k][128 j]
@group(0) @binding(4) var<storage, read_write> out: array<f32>; // [T, 4096]
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> qs: array<f32, 128>;
var<workgroup> ks: array<f32, 128>;
var<workgroup> red: array<f32, 256>;
fn softplus(x: f32) -> f32 { if (x > 20.0) { return x; } return log(1.0 + exp(x)); }
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let h = wg.x; let j = li.x; let kh = h % 16u;
  var s: array<f32, 128>;
  for (var k = 0u; k < 128u; k++) { s[k] = S[(h * 128u + k) * 128u + j]; }
  for (var t = 0u; t < p.tokens; t++) {
    let row = t * 8192u;
    let q = qkv[row + kh * 128u + j];
    let kk = qkv[row + 2048u + kh * 128u + j];
    let v = qkv[row + 4096u + h * 128u + j];
    red[j] = q * q; red[128u + j] = kk * kk;
    workgroupBarrier();
    for (var m = 64u; m > 0u; m >>= 1u) {
      if (j < m) { red[j] += red[j + m]; red[128u + j] += red[128u + j + m]; }
      workgroupBarrier();
    }
    qs[j] = q * inverseSqrt(red[0] + 1e-6) / sqrt(128.0);
    ks[j] = kk * inverseSqrt(red[128] + 1e-6);
    workgroupBarrier();
    let a = ab[t * 64u + h]; let b = ab[t * 64u + 32u + h];
    let beta = 1.0 / (1.0 + exp(-b));
    let decay = exp(head[h] * softplus(a + head[32u + h]));
    var kv = 0.0;
    for (var k = 0u; k < 128u; k++) { s[k] = s[k] * decay; kv += s[k] * ks[k]; }
    let delta = (v - kv) * beta;
    var o = 0.0;
    for (var k = 0u; k < 128u; k++) { s[k] = s[k] + ks[k] * delta; o += s[k] * qs[k]; }
    out[t * 4096u + h * 128u + j] = o;
    workgroupBarrier();
  }
  for (var k = 0u; k < 128u; k++) { S[(h * 128u + k) * 128u + j] = s[k]; }
}