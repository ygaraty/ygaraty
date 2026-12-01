
struct P { tokens: u32, position: u32, splits: u32, capacity: u32 };
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;     // [T, 16 heads, 256]
@group(0) @binding(1) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> V: array<u32>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;  // [T][splits][16][256]
@group(0) @binding(4) var<storage, read_write> ml: array<vec2<f32>>; // [T][splits][16]
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> qs: array<vec4<f32>, 256>;  // the 4 query heads
var<workgroup> pr: array<f32, 1024>;       // partial scores [4 heads][64 keys][4]
var<workgroup> sc: array<f32, 256>;        // scores [4 heads][64 keys]
var<workgroup> mx: array<f32, 256>;

fn f16_bits(v: f32) -> u32 {
  let b = bitcast<u32>(v);
  let sign = (b >> 16u) & 0x8000u;
  let a = b & 0x7fffffffu;
  if (a >= 0x7f800000u) { return sign | 0x7c00u | select(0u, 0x200u, a > 0x7f800000u); }
  if (a >= 0x477ff000u) { return sign | 0x7c00u; }
  if (a < 0x38800000u) {
    if (a < 0x33000000u) { return sign; }
    let shift = 126u - (a >> 23u);
    let m = (a & 0x7fffffu) | 0x800000u;
    let q = m >> shift; let rem = m & ((1u << shift) - 1u); let half = 1u << (shift - 1u);
    return sign | (q + select(0u, 1u, rem > half || (rem == half && (q & 1u) == 1u)));
  }
  return sign | ((a + 0xfffu + ((a >> 13u) & 1u) - 0x38000000u) >> 13u);
}
fn f16_value(h: u32) -> f32 {
  let s = (h & 0x8000u) << 16u; let e = (h >> 10u) & 0x1fu; let m = h & 0x3ffu;
  if (e == 0u) { return bitcast<f32>(s | bitcast<u32>(f32(m) * 5.9604644775390625e-8)); }
  if (e == 31u) { return bitcast<f32>(s | 0x7f800000u | (m << 13u)); }
  return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}
fn f16x2(u: u32) -> vec2<f32> { return vec2<f32>(f16_value(u & 0xffffu), f16_value(u >> 16u)); }
fn k4(i: u32) -> vec4<f32> {
  let u = K[i]; return vec4<f32>(f16x2(u.x), f16x2(u.y));
}
fn v1(i: u32) -> f32 {
  return f16_value((V[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let s = wg.x % p.splits; let tg = wg.x / p.splits;
  let g = tg % 4u; let t = tg / 4u;
  let id = li.x;
  qs[id] = q[t * 1024u + g * 256u + id];
  workgroupBarrier();
  let begin = s * 512u;
  let end = min(begin + 512u, p.position + t + 1u);  // keys 0..position+t
  let kk = id / 4u; let pp = id % 4u;  // scores: key kk, dims pp, pp+4, ...
  let hh = id / 64u; let k = id % 64u;  // softmax: head hh, key k
  let base = g * p.capacity;
  var m = vec4<f32>(-3.0e38); var l = vec4<f32>(0.0); var acc = vec4<f32>(0.0);
  for (var k0 = begin; k0 < end; k0 += 64u) {
    var s4 = vec4<f32>(0.0);
    if (k0 + kk < end) {
      let kb = (base + k0 + kk) * 64u;
      for (var i = 0u; i < 16u; i++) {
        let c = pp + 4u * i;
        let kv = k4(kb + c);
        s4 += vec4<f32>(dot(qs[c], kv), dot(qs[64u + c], kv), dot(qs[128u + c], kv), dot(qs[192u + c], kv));
      }
    }
    for (var h = 0u; h < 4u; h++) { pr[(h * 64u + kk) * 4u + pp] = s4[h]; }
    workgroupBarrier();
    var score = -3.0e38;
    if (k0 + k < end) { score = (pr[id * 4u] + pr[id * 4u + 1u] + pr[id * 4u + 2u] + pr[id * 4u + 3u]) * 0.0625; }
    sc[id] = score; mx[id] = score;
    workgroupBarrier();
    for (var r = 32u; r > 0u; r >>= 1u) {
      if (k < r) { mx[id] = max(mx[id], mx[id + r]); }
      workgroupBarrier();
    }
    let mn = max(m, vec4<f32>(mx[0], mx[64], mx[128], mx[192]));
    let corr = exp(m - mn);
    acc *= corr; l *= corr;
    let n = min(64u, end - k0);
    let vb = (base + k0) * 256u + id;
    for (var e = 0u; e < n; e++) {
      let pe = exp(vec4<f32>(sc[e], sc[64u + e], sc[128u + e], sc[192u + e]) - mn);
      l += pe;
      acc += pe * v1(vb + e * 256u);
    }
    m = mn;
    workgroupBarrier();
  }
  let o = ((t * p.splits + s) * 16u + g * 4u) * 256u + id;
  part[o] = acc.x; part[o + 256u] = acc.y; part[o + 512u] = acc.z; part[o + 768u] = acc.w;
  if (id < 4u) { ml[(t * p.splits + s) * 16u + g * 4u + id] = vec2<f32>(m[id], l[id]); }
}