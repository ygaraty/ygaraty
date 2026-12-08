// Element decoders for mixed-precision GGML IQ / BF16 GGUFs. Layouts follow GGML.
import {
  IQ2_XXS_GRID,
  IQ2_XS_GRID,
  IQ2_S_GRID,
  IQ3_XXS_GRID,
  IQ3_S_GRID,
  IQ1_M_GRID,
} from "./gguf_iq_tables.mjs";

const sign = `fn sign7(bits: u32, lane: u32) -> f32 {
  let signs = bits | ((countOneBits(bits) & 1u) << 7u);
  return select(1.0, -1.0, ((signs >> lane) & 1u) != 0u);
}`;
const nonlinear = `var<private> levels: array<f32, 16> = array<f32, 16>(
  -127.0,-104.0,-83.0,-65.0,-49.0,-35.0,-22.0,-10.0,1.0,13.0,25.0,38.0,53.0,69.0,89.0,113.0);`;

export const IQ_DEQ = {
  BF16: `fn deq(base: u32, e: u32) -> f32 {
    let b = base + e * 2u;
    return bitcast<f32>((byte_at(b) | (byte_at(b + 1u) << 8u)) << 16u);
  }`,
  IQ2_XXS: IQ2_XXS_GRID + sign + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 66u; let j = e % 256u;
    let s = word_at(b + 2u + (j / 32u) * 8u + 4u);
    let idx = byte_at(b + 2u + (j / 32u) * 8u + (j % 32u) / 8u);
    return half_at(b) * (0.5 + f32(s >> 28u)) * 0.25 * grid_at(idx * 8u + j % 8u)
      * sign7((s >> (((j % 32u) / 8u) * 7u)) & 127u, j % 8u);
  }`,
  IQ2_S: IQ2_S_GRID + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 82u; let j = e % 256u; let g = j / 8u;
    let idx = byte_at(b + 2u + g) | (((byte_at(b + 66u + g / 4u) >> ((g % 4u) * 2u)) & 3u) << 8u);
    let sc = (byte_at(b + 74u + j / 32u) >> (((j / 16u) % 2u) * 4u)) & 15u;
    let sg = select(1.0, -1.0, ((byte_at(b + 34u + g) >> (j % 8u)) & 1u) != 0u);
    return half_at(b) * (0.5 + f32(sc)) * 0.25 * grid_at(idx * 8u + j % 8u) * sg;
  }`,
  IQ2_XS: IQ2_XS_GRID + sign + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 74u; let j = e % 256u; let g = j / 8u;
    let q = byte_at(b + 2u + g * 2u) | (byte_at(b + 3u + g * 2u) << 8u);
    let sc = (byte_at(b + 66u + j / 32u) >> (((j / 16u) % 2u) * 4u)) & 15u;
    return half_at(b) * (0.5 + f32(sc)) * 0.25 * grid_at((q & 511u) * 8u + j % 8u) * sign7(q >> 9u, j % 8u);
  }`,
  IQ1_S: IQ1_M_GRID + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 50u; let j = e % 256u;
    let h = byte_at(b + 34u + (j / 32u) * 2u) | (byte_at(b + 35u + (j / 32u) * 2u) << 8u);
    let idx = byte_at(b + 2u + j / 8u) | (((h >> (((j / 8u) % 4u) * 3u)) & 7u) << 8u);
    let delta = select(0.125, -0.125, (h & 32768u) != 0u);
    return half_at(b) * f32(2u * ((h >> 12u) & 7u) + 1u) * (grid_at(idx * 8u + j % 8u) + delta);
  }`,
  IQ3_XXS: IQ3_XXS_GRID + sign + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 98u; let j = e % 256u;
    let s = word_at(b + 66u + (j / 32u) * 4u);
    let idx = byte_at(b + 2u + j / 4u);
    return half_at(b) * (0.5 + f32(s >> 28u)) * 0.5 * grid_at(idx * 4u + j % 4u)
      * sign7((s >> (((j % 32u) / 8u) * 7u)) & 127u, j % 8u);
  }`,
  IQ3_S: IQ3_S_GRID + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 110u; let j = e % 256u;
    let q4 = j / 4u; let g32 = j / 32u; let k4 = (j % 32u) / 4u;
    let idx = byte_at(b + 2u + q4) | (((byte_at(b + 66u + g32) >> k4) & 1u) << 8u);
    let sc = (byte_at(b + 106u + g32 / 2u) >> ((g32 % 2u) * 4u)) & 15u;
    let sg = select(1.0, -1.0, ((byte_at(b + 74u + j / 8u) >> (j % 8u)) & 1u) != 0u);
    return half_at(b) * f32(1u + 2u * sc) * grid_at(idx * 4u + j % 4u) * sg;
  }`,
  IQ1_M: IQ1_M_GRID + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 56u; let j = e % 256u; let g = j / 8u;
    var bits = 0u;
    for (var k = 0u; k < 4u; k++) { bits |= (byte_at(b + 49u + k * 2u) >> 4u) << (k * 4u); }
    let d = unpack2x16float(bits).x;
    let si = j / 16u;
    let scword = byte_at(b + 48u + (si / 4u) * 2u) | (byte_at(b + 49u + (si / 4u) * 2u) << 8u);
    let sc = (scword >> ((si % 4u) * 3u)) & 7u;
    let h = (byte_at(b + 32u + g / 2u) >> ((g % 2u) * 4u)) & 15u;
    let idx = byte_at(b + g) | ((h & 7u) << 8u);
    let delta = select(0.125, -0.125, (h & 8u) != 0u);
    return d * f32(2u * sc + 1u) * (grid_at(idx * 8u + j % 8u) + delta);
  }`,
  IQ4_XS: nonlinear + `fn deq(base: u32, e: u32) -> f32 {
    let b = base + (e / 256u) * 136u; let j = e % 256u; let g = j / 32u;
    let hi = byte_at(b + 2u) | (byte_at(b + 3u) << 8u);
    let sc = ((byte_at(b + 4u + g / 2u) >> ((g % 2u) * 4u)) & 15u) | (((hi >> (g * 2u)) & 3u) << 4u);
    let q = (byte_at(b + 8u + g * 16u + j % 16u) >> (((j % 32u) / 16u) * 4u)) & 15u;
    return half_at(b) * (f32(sc) - 32.0) * levels[q];
  }`,
} as const;
