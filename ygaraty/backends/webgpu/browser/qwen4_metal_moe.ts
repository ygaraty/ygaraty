// Deno FFI wrapper for native Apple Silicon Metal routed MoE (libqwen4_metal_moe.dylib).
// Loads all routed MoE layers into contiguous MTLBuffers (no 128 MiB cap) and exposes
// the exact same per-token / batched interface as cpuExperts/cpuExpertBatch so Qwen4Stage
// automatically overlaps sharedExpert on wgpu with routed MoE on Metal.

import type { Qwen4Manifest } from "./qwen4_gpu.mjs";

const KIND_ID: Record<string, number> = {
  IQ3_S: 0,
  IQ2_S: 1,
  IQ2_XS: 2,
  IQ2_XXS: 3,
  IQ1_M: 4,
  IQ1_S: 5,
  Q4_K: 6,
  IQ3_XXS: 7,
};

const SYMBOLS = {
  qwen4_metal_moe_create: {
    parameters: ["buffer", "u32", "u32"],
    result: "pointer",
  },
  qwen4_metal_moe_load_layer: {
    parameters: [
      "pointer", "u32", "buffer",
      "i32", "u64", "u64", "u32",
      "i32", "u64", "u64", "u32",
      "i32", "u64", "u64", "u32",
    ],
    result: "i32",
  },
  qwen4_metal_moe_run: {
    parameters: ["pointer", "u32", "buffer", "buffer", "buffer", "buffer", "u32"],
    result: "i32",
  },
  qwen4_metal_moe_destroy: {
    parameters: ["pointer"],
    result: "void",
  },
} as const;

function cstr(s: string): Uint8Array<ArrayBuffer> {
  const enc = new TextEncoder().encode(s + "\0");
  const out = new Uint8Array(new ArrayBuffer(enc.length));
  out.set(enc);
  return out;
}

export class Qwen4MetalMoe {
  private lib: Deno.DynamicLibrary<typeof SYMBOLS>;
  private handle: Deno.PointerValue;
  private loaded = new Set<number>();

  constructor(
    libraryPath: string,
    shaderDir: string,
    manifest: Qwen4Manifest & { paths: string[] },
    first: number,
    last: number,
    maxTokens = 32,
    layerList?: number[],
  ) {
    this.lib = Deno.dlopen(libraryPath, SYMBOLS);
    const handle = this.lib.symbols.qwen4_metal_moe_create(cstr(shaderDir), manifest.config.layers, maxTokens);
    if (!handle) {
      this.lib.close();
      throw Error("qwen4_metal_moe_create failed");
    }
    this.handle = handle;
    const targets = layerList ?? Array.from({ length: last - first }, (_, idx) => first + idx);
    for (const i of targets) {
      const p = `blk.${i}.`;
      const g = manifest.tensors[p + "ffn_gate_exps.weight"];
      const u = manifest.tensors[p + "ffn_up_exps.weight"];
      const d = manifest.tensors[p + "ffn_down_exps.weight"];
      if (!g || !u || !d) throw Error(`Missing MoE tensors at layer ${i}`);
      const gk = KIND_ID[g.kind], uk = KIND_ID[u.kind], dk = KIND_ID[d.kind];
      if (gk === undefined || uk === undefined || dk === undefined) {
        throw Error(`Unsupported Metal MoE quant at layer ${i}: ${g.kind}/${u.kind}/${d.kind}`);
      }
      if (g.shard !== u.shard || g.shard !== d.shard) {
        throw Error(`Cross-shard MoE tensors not supported at layer ${i}`);
      }
      const rc = this.lib.symbols.qwen4_metal_moe_load_layer(
        this.handle,
        i,
        cstr(manifest.paths[g.shard]),
        gk, BigInt(g.offset), BigInt(g.nbytes), g.row_bytes,
        uk, BigInt(u.offset), BigInt(u.nbytes), u.row_bytes,
        dk, BigInt(d.offset), BigInt(d.nbytes), d.row_bytes,
      );
      if (rc !== 0) {
        this.close();
        throw Error(`qwen4_metal_moe_load_layer(${i}) failed with ${rc}`);
      }
      this.loaded.add(i);
    }
  }

  run(layer: number, x: Float32Array, ids: Int32Array, weights: Float32Array): Float32Array<ArrayBuffer> {
    const tokens = Math.floor(ids.length / 8);
    const xOwned = x.byteOffset === 0 && x.byteLength === x.buffer.byteLength
      ? x : new Float32Array(x);
    const out = new Float32Array(new ArrayBuffer(tokens * 2048 * 4));
    const rc = this.lib.symbols.qwen4_metal_moe_run(
      this.handle,
      layer,
      xOwned as Uint8Array<ArrayBuffer> | Float32Array<ArrayBuffer>,
      ids as Int32Array<ArrayBuffer>,
      weights as Float32Array<ArrayBuffer>,
      out,
      tokens,
    );
    if (rc !== 0) throw Error(`qwen4_metal_moe_run(${layer}, tokens=${tokens}) failed with ${rc}`);
    return out;
  }

  close() {
    if (this.handle) {
      this.lib.symbols.qwen4_metal_moe_destroy(this.handle);
      this.handle = null;
    }
    this.lib.close();
  }
}
