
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
  @group(0) @binding(0) var<storage,read> x:array<f32>;
  @group(0) @binding(1) var<storage,read_write> z:array<u32>;
  @group(0) @binding(2) var<storage,read_write> back:array<f32>;
  @compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid:vec3<u32>){
   let i=gid.x;if(i<{{pairs}}u){let u=f16_bits(x[2u*i])|(f16_bits(x[2u*i+1u])<<16u);
   z[i]=u;let v=f16x2(u);back[2u*i]=v.x;back[2u*i+1u]=v.y;}}