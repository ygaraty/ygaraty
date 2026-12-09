// Deno FFI wrapper for the unified native Apple Silicon Metal stage
// (libqwen4_metal_stage.dylib). Runs all assigned layers (dense + DeltaNet +
// QSA Q8_0 KV + 40/40 resident MoE + lm_head + argmax + optional Q4_0 MTP)
// inside a single MTLCommandBuffer with zero wgpu-native overhead.
import { Qwen4NgramLookup } from "./qwen4_host.mjs";

const SYMBOLS = {
  qwen4_metal_stage_create: {
    parameters: ["buffer", "buffer", "u32", "u32", "u32", "u32"] as const,
    result: "pointer" as const,
  },
  qwen4_metal_stage_forward: {
    parameters: [
      "pointer",
      "buffer",
      "buffer",
      "u32",
      "buffer",
      "buffer",
      "buffer",
      "i32",
    ] as const,
    result: "i32" as const,
  },
  qwen4_metal_stage_commit_verify: {
    parameters: ["pointer", "u32"] as const,
    result: "i32" as const,
  },
  qwen4_metal_stage_reset: {
    parameters: ["pointer"] as const,
    result: "void" as const,
  },
  qwen4_metal_stage_destroy: {
    parameters: ["pointer"] as const,
    result: "void" as const,
  },
  qwen4_metal_stage_set_sampling: {
    parameters: ["pointer", "f32", "f32", "u32", "u64"] as const,
    result: "void" as const,
  },
  qwen4_metal_mtp_load: {
    parameters: ["pointer", "buffer"] as const,
    result: "i32" as const,
  },
  qwen4_metal_mtp_step: {
    parameters: ["pointer", "u32", "buffer", "u32", "u32", "i32", "buffer"] as const,
    result: "i32" as const,
  },
  qwen4_metal_mtp_reset: {
    parameters: ["pointer"] as const,
    result: "void" as const,
  },
  qwen4_metal_dflash_load: {
    parameters: ["pointer", "buffer"] as const,
    result: "i32" as const,
  },
  qwen4_metal_dflash_commit_context: {
    parameters: ["pointer", "u32", "u32"] as const,
    result: "i32" as const,
  },
  qwen4_metal_dflash_draft: {
    parameters: ["pointer", "u32", "u32", "u32", "buffer"] as const,
    result: "i32" as const,
  },
  qwen4_metal_dflash_reset: {
    parameters: ["pointer"] as const,
    result: "void" as const,
  },
};

const VULKAN_SYMBOLS = {
  qwen4_vulkan_stage_create: {
    parameters: ["buffer", "buffer", "u32", "u32", "u32", "u32"] as const,
    result: "pointer" as const,
  },
  qwen4_vulkan_stage_forward: {
    parameters: [
      "pointer",
      "buffer",
      "buffer",
      "u32",
      "buffer",
      "buffer",
      "buffer",
      "i32",
    ] as const,
    result: "i32" as const,
  },
  qwen4_vulkan_stage_commit_verify: {
    parameters: ["pointer", "u32"] as const,
    result: "i32" as const,
  },
  qwen4_vulkan_stage_reset: {
    parameters: ["pointer"] as const,
    result: "void" as const,
  },
  qwen4_vulkan_stage_destroy: {
    parameters: ["pointer"] as const,
    result: "void" as const,
  },
  qwen4_vulkan_stage_set_sampling: {
    parameters: ["pointer", "f32", "f32", "u32", "u64"] as const,
    result: "void" as const,
  },
};

function cstr(s: string): Uint8Array<ArrayBuffer> {
  const b = new TextEncoder().encode(s);
  const out = new Uint8Array(b.length + 1);
  out.set(b);
  return out;
}

export class Qwen4MetalStage {
  private lib: Deno.DynamicLibrary<typeof SYMBOLS> | null = null;
  private vkLib: Deno.DynamicLibrary<typeof VULKAN_SYMBOLS> | null = null;
  readonly backend: "metal" | "vulkan";
  private handle: Deno.PointerValue;
  private files: Deno.FsFile[] = [];
  readonly manifest: any;
  readonly first: number;
  readonly last: number;
  readonly totalLayers: number;
  readonly hasPle: boolean;
  readonly hasMtp: boolean;
  readonly hasDflash: boolean;
  readonly ple: Qwen4NgramLookup | null;
  position = 0;
  mtpPosition = 0;
  private lastVerifyCount = 0;
  private tokIn = new Uint32Array(8);
  private tokOut = new Uint32Array(8);
  private pleBuf = new Float32Array(8 * 2048);
  private hidIn = new Float32Array(8 * 8192);
  private hidOut = new Float32Array(8 * 8192);
  private draftOut = new Uint32Array(8);

  constructor(
    libPath: string,
    shaderDir: string,
    manifestPath: string,
    first: number,
    last: number,
    context: number,
    mtpManifestPath?: string | null,
    dflashDir?: string | null,
    backend: "metal" | "vulkan" = "metal",
  ) {
    this.backend = backend;
    this.manifest = JSON.parse(Deno.readTextFileSync(manifestPath));
    this.manifest.config.context = context;
    this.first = first;
    this.last = last;
    this.totalLayers = this.manifest.config.layers;
    this.hasPle = (this.manifest.config.ple_layers as number[]).some(
      (l) => l >= first && l < last,
    );

    if (this.hasPle) {
      this.files = this.manifest.paths.map((p: string) =>
        Deno.openSync(p, { read: true })
      );
      const table = this.manifest.tensors["per_layer_token_embd.weight"];
      const readRow = (row: number) => {
        const file = this.files[table.shard];
        file.seekSync(table.offset + row * table.row_bytes, Deno.SeekMode.Start);
        const data = new Uint8Array(table.row_bytes);
        let at = 0;
        while (at < data.length) {
          const n = file.readSync(data.subarray(at));
          if (n === null || n === 0) throw Error("Short PLE read");
          at += n;
        }
        return Promise.resolve(data);
      };
      this.ple = new Qwen4NgramLookup(
        this.manifest.ngram,
        table.shape[1],
        readRow,
        16 << 20,
        table.kind,
      );
    } else {
      this.ple = null;
    }

    if (backend === "vulkan") {
      this.vkLib = Deno.dlopen(libPath, VULKAN_SYMBOLS);
      this.handle = this.vkLib.symbols.qwen4_vulkan_stage_create(
        cstr(shaderDir),
        cstr(manifestPath),
        first,
        last,
        context,
        8,
      );
      if (!this.handle) throw Error("qwen4_vulkan_stage_create failed");
      this.hasMtp = false;
      this.hasDflash = false;
    } else {
      this.lib = Deno.dlopen(libPath, SYMBOLS);
      this.handle = this.lib.symbols.qwen4_metal_stage_create(
        cstr(shaderDir),
        cstr(manifestPath),
        first,
        last,
        context,
        8,
      );
      if (!this.handle) throw Error("qwen4_metal_stage_create failed");

      if (dflashDir && last === this.totalLayers) {
        const rc = this.lib.symbols.qwen4_metal_dflash_load(
          this.handle,
          cstr(dflashDir),
        );
        if (rc !== 0) throw Error(`qwen4_metal_dflash_load failed (${rc})`);
        this.hasDflash = true;
        this.hasMtp = false;
      } else if (mtpManifestPath && last === this.totalLayers) {
        const rc = this.lib.symbols.qwen4_metal_mtp_load(
          this.handle,
          cstr(mtpManifestPath),
        );
        if (rc !== 0) throw Error(`qwen4_metal_mtp_load failed (${rc})`);
        this.hasMtp = true;
        this.hasDflash = false;
      } else {
        this.hasMtp = false;
        this.hasDflash = false;
      }
    }
  }

  private async fillPle(tokens: Uint32Array | number[], startPos: number) {
    if (!this.ple) return null;
    for (let j = 0; j < tokens.length; j++) {
      const row = await this.ple.lookup(tokens[j], startPos + j);
      this.pleBuf.set(row, j * 2048);
    }
    return this.pleBuf;
  }

  private forwardChunk(
    count: number,
    pleBuf: Float32Array | null,
    hidInBuf: Float32Array | null,
    wantTokens: boolean,
    wantHidden: boolean,
    captureSnaps: boolean,
  ) {
    const rc = this.vkLib
      ? this.vkLib.symbols.qwen4_vulkan_stage_forward(
        this.handle,
        this.tokIn,
        pleBuf,
        count,
        hidInBuf,
        wantTokens ? this.tokOut : null,
        wantHidden ? this.hidOut : null,
        captureSnaps ? 1 : 0,
      )
      : this.lib!.symbols.qwen4_metal_stage_forward(
        this.handle,
        this.tokIn,
        pleBuf,
        count,
        hidInBuf,
        wantTokens ? this.tokOut : null,
        wantHidden ? this.hidOut : null,
        captureSnaps ? 1 : 0,
      );
    if (rc !== 0) throw Error(`qwen4_${this.backend}_stage_forward failed (${rc})`);
    this.position += count;
    if (captureSnaps) this.lastVerifyCount = count;
  }

  async runToken(token: number, hidden?: Float32Array): Promise<number> {
    this.tokIn[0] = token;
    const pleBuf = await this.fillPle([token], this.position);
    let hidBuf: Float32Array | null = null;
    if (this.first > 0 && hidden) {
      this.hidIn.set(hidden, 0);
      hidBuf = this.hidIn;
    }
    this.forwardChunk(1, pleBuf, hidBuf, true, false, false);
    return this.tokOut[0];
  }

  async runHidden(token: number, hidden?: Float32Array): Promise<Float32Array<ArrayBuffer>> {
    this.tokIn[0] = token;
    const pleBuf = await this.fillPle([token], this.position);
    let hidBuf: Float32Array | null = null;
    if (this.first > 0 && hidden) {
      this.hidIn.set(hidden, 0);
      hidBuf = this.hidIn;
    }
    this.forwardChunk(1, pleBuf, hidBuf, false, true, false);
    return new Float32Array(this.hidOut.subarray(0, 8192));
  }

  async advance(token: number, hidden?: Float32Array): Promise<void> {
    this.tokIn[0] = token;
    const pleBuf = await this.fillPle([token], this.position);
    let hidBuf: Float32Array | null = null;
    if (this.first > 0 && hidden) {
      this.hidIn.set(hidden, 0);
      hidBuf = this.hidIn;
    }
    this.forwardChunk(1, pleBuf, hidBuf, false, false, false);
  }

  async prefill(tokens: Uint32Array): Promise<Float32Array<ArrayBuffer>> {
    const isFinal = this.last === this.totalLayers;
    const out = isFinal ? new Float32Array(0) : new Float32Array(tokens.length * 8192);
    for (let i = 0; i < tokens.length; i += 8) {
      const c = Math.min(8, tokens.length - i);
      const startPos = this.position;
      const slice = tokens.subarray(i, i + c);
      this.tokIn.set(slice, 0);
      const pleBuf = await this.fillPle(slice, startPos);
      this.forwardChunk(c, pleBuf, null, false, !isFinal, false);
      if (this.hasDflash) this.dflashCommitContext(c, startPos);
      if (!isFinal) out.set(this.hidOut.subarray(0, c * 8192), i * 8192);
    }
    return out;
  }

  async prefillResiduals(tokens: Uint32Array, inputs: Float32Array[]): Promise<void> {
    for (let i = 0; i < tokens.length; i += 8) {
      const c = Math.min(8, tokens.length - i);
      const startPos = this.position;
      const slice = tokens.subarray(i, i + c);
      this.tokIn.set(slice, 0);
      for (let j = 0; j < c; j++) this.hidIn.set(inputs[i + j], j * 8192);
      const pleBuf = await this.fillPle(slice, startPos);
      this.forwardChunk(c, pleBuf, this.hidIn, false, false, false);
      if (this.hasDflash) this.dflashCommitContext(c, startPos);
    }
  }

  async verify(
    tokens: Uint32Array,
    inputs?: Float32Array[],
  ): Promise<Uint32Array<ArrayBuffer> | Float32Array<ArrayBuffer>> {
    const count = tokens.length;
    if (count < 1 || count > 8) throw Error(`Unsupported verify batch ${count}`);
    this.tokIn.set(tokens, 0);
    const pleBuf = await this.fillPle(tokens, this.position);
    let hidBuf: Float32Array | null = null;
    if (this.first > 0 && inputs) {
      for (let j = 0; j < count; j++) this.hidIn.set(inputs[j], j * 8192);
      hidBuf = this.hidIn;
    }
    const isFinal = this.last === this.totalLayers;
    this.forwardChunk(count, pleBuf, hidBuf, isFinal, !isFinal, true);
    if (isFinal) return new Uint32Array(this.tokOut.subarray(0, count));
    return new Float32Array(this.hidOut.subarray(0, count * 8192));
  }

  commitVerify(accepted: number): void {
    const rc = this.vkLib
      ? this.vkLib.symbols.qwen4_vulkan_stage_commit_verify(this.handle, accepted)
      : this.lib!.symbols.qwen4_metal_stage_commit_verify(this.handle, accepted);
    if (rc !== 0) throw Error(`qwen4_${this.backend}_stage_commit_verify failed (${rc})`);
    this.position -= (this.lastVerifyCount - accepted);
  }

  mtpStep(token: number, hSlot: number, select: boolean): number {
    const rc = this.lib!.symbols.qwen4_metal_mtp_step(
      this.handle,
      token,
      null,
      hSlot >>> 0,
      this.mtpPosition,
      select ? 1 : 0,
      select ? this.draftOut : null,
    );
    if (rc !== 0) throw Error(`qwen4_metal_mtp_step failed (${rc})`);
    this.mtpPosition++;
    return select ? this.draftOut[0] : -1;
  }

  dflashCommitContext(count: number, pos0: number): void {
    if (!this.hasDflash) return;
    const rc = this.lib!.symbols.qwen4_metal_dflash_commit_context(this.handle, count, pos0);
    if (rc !== 0) throw Error(`qwen4_metal_dflash_commit_context failed (${rc})`);
  }

  dflashDraft(verifiedToken: number, pos: number, K: number): Uint32Array {
    const rc = this.lib!.symbols.qwen4_metal_dflash_draft(
      this.handle,
      verifiedToken,
      pos,
      K,
      this.draftOut,
    );
    if (rc !== 0) throw Error(`qwen4_metal_dflash_draft failed (${rc})`);
    return new Uint32Array(this.draftOut.subarray(0, K));
  }

  setSampling(temperature: number, topP: number, topK: number, seed: bigint): void {
    if (this.vkLib) {
      this.vkLib.symbols.qwen4_vulkan_stage_set_sampling(this.handle, temperature, topP, topK >>> 0, seed);
    } else {
      this.lib!.symbols.qwen4_metal_stage_set_sampling(this.handle, temperature, topP, topK >>> 0, seed);
    }
  }

  reset(): void {
    if (this.vkLib) this.vkLib.symbols.qwen4_vulkan_stage_reset(this.handle);
    else this.lib!.symbols.qwen4_metal_stage_reset(this.handle);
    this.ple?.reset();
    this.position = 0;
    this.mtpPosition = 0;
  }

  close(): void {
    if (this.handle) {
      if (this.vkLib) this.vkLib.symbols.qwen4_vulkan_stage_destroy(this.handle);
      else this.lib!.symbols.qwen4_metal_stage_destroy(this.handle);
      this.handle = null;
    }
    this.vkLib?.close();
    this.lib?.close();
    for (const f of this.files) f.close();
    this.files = [];
  }
}
