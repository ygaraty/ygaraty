// Explicit GPU memory-priority planner for Qwen4 stages:
//   1. Trunk weights (mandatory, never evicted)
//   2. Drafter weights (MTP or DFlash2, if attached) + 1st active KV/recurrent slot
//   3. Routed MoE expert layers (contiguous suffix with CPU experts, or smallest-first)
//   4. Extra concurrent KV/recurrent slots from remaining headroom
//
// Enforcing trunk -> experts -> extra KV slots prevents multi-slot KV allocations
// from starving trunk or GPU-resident MoE layers on memory-constrained GPUs
// (inspired by colibri #3247 / #3249).

export interface Qwen4MemoryManifest {
  config: {
    layers: number;
    kv_heads: number;
    head_dim: number;
    kh: number;
    vh: number;
    dh: number;
    kernel: number;
    context: number;
    recurrent: boolean[];
  };
  tensors: Record<string, { nbytes: number }>;
}

export interface MemoryPlanOptions {
  totalGpuBudgetBytes: number;
  maxMoeBytes: number;
  drafterBytes?: number;
  requestedSlots?: number;
  contiguousSuffix?: boolean;
}

export interface Qwen4MemoryPlan {
  totalGpuBudgetBytes: number;
  trunkBytes: number;
  drafterBytes: number;
  kvPerSlotBytes: number;
  moeBudgetBytes: number;
  moeBytes: number;
  moeLayers: number[];
  gpuFirst: number;
  requestedSlots: number;
  plannedSlots: number;
  extraKvTruncated: boolean;
  remainingBytes: number;
}

const ROUTED_SUFFIXES = new Set([
  "ffn_gate_exps.weight",
  "ffn_up_exps.weight",
  "ffn_down_exps.weight",
]);

export function stageLayerMoeBytes(manifest: Qwen4MemoryManifest, layer: number): number {
  const p = `blk.${layer}.`;
  return (manifest.tensors[p + "ffn_gate_exps.weight"]?.nbytes ?? 0) +
    (manifest.tensors[p + "ffn_up_exps.weight"]?.nbytes ?? 0) +
    (manifest.tensors[p + "ffn_down_exps.weight"]?.nbytes ?? 0);
}

export function stageTrunkBytes(manifest: Qwen4MemoryManifest, first: number, last: number): number {
  let bytes = 0;
  for (const [name, tensor] of Object.entries(manifest.tensors)) {
    if (name.startsWith("blk.")) {
      const dot = name.indexOf(".", 4);
      if (dot < 0) continue;
      const layer = Number(name.slice(4, dot));
      if (!Number.isInteger(layer) || layer < first || layer >= last) continue;
      const suffix = name.slice(dot + 1);
      if (ROUTED_SUFFIXES.has(suffix)) continue;
      bytes += tensor.nbytes;
    } else if (
      (name === "token_embd.weight" && first === 0) ||
      ((name === "output.weight" || name === "output_norm.weight") && last === manifest.config.layers)
    ) {
      bytes += tensor.nbytes;
    }
  }
  return bytes;
}

export function stageKvPerSlotBytes(manifest: Qwen4MemoryManifest, first: number, last: number): number {
  const c = manifest.config;
  let attnLayers = 0;
  let recLayers = 0;
  for (let i = first; i < last; i++) {
    if (c.recurrent[i]) recLayers++;
    else attnLayers++;
  }
  // Full attention: Group-32 Q8_0 K + V (272 B/head-pos when head_dim=256) + QSA pooled keys (128 F32/4-token pool).
  const q8HeadBytes = Math.ceil(c.head_dim / 32) * 34;
  const perAttn = c.context * c.kv_heads * q8HeadBytes * 2 +
    (c.context > 2048 ? Math.ceil(c.context / 4) * 128 * 4 : 0);
  // Recurrent DeltaNet: state [vh, dh, dh] F32 + conv ring [(kernel-1), (2*kh + vh)*dh] F32.
  const perRec = c.vh * c.dh * c.dh * 4 +
    Math.max(0, c.kernel - 1) * (2 * c.kh + c.vh) * c.dh * 4;
  return attnLayers * perAttn + recLayers * perRec;
}

export function planQwen4Memory(
  manifest: Qwen4MemoryManifest,
  first: number,
  last: number,
  opts: MemoryPlanOptions,
): Qwen4MemoryPlan {
  const requestedSlots = Math.max(1, Math.floor(opts.requestedSlots ?? 1));
  const trunkBytes = stageTrunkBytes(manifest, first, last);
  const drafterBytes = Math.max(0, opts.drafterBytes ?? 0);
  const kvPerSlotBytes = stageKvPerSlotBytes(manifest, first, last);

  // Priority 1 & 2: Trunk + drafter + 1 active KV slot are mandatory.
  const mandatory = trunkBytes + drafterBytes + kvPerSlotBytes;
  const afterMandatory = Math.max(0, opts.totalGpuBudgetBytes - mandatory);

  // Priority 3: Routed MoE experts up to maxMoeBytes and remaining budget.
  const moeBudgetBytes = Math.min(Math.max(0, opts.maxMoeBytes), afterMandatory);
  const moeLayers: number[] = [];
  let moeBytes = 0;
  let gpuFirst = last;

  if (opts.contiguousSuffix) {
    for (let i = last - 1; i >= first; i--) {
      const lb = stageLayerMoeBytes(manifest, i);
      if (moeBytes + lb > moeBudgetBytes) break;
      moeBytes += lb;
      gpuFirst = i;
      moeLayers.push(i);
    }
    moeLayers.reverse();
  } else {
    const candidates = Array.from({ length: last - first }, (_, idx) => {
      const i = first + idx;
      return { i, bytes: stageLayerMoeBytes(manifest, i) };
    }).sort((a, b) => a.bytes - b.bytes || a.i - b.i);
    for (const c of candidates) {
      if (moeBytes + c.bytes > moeBudgetBytes) continue;
      moeBytes += c.bytes;
      moeLayers.push(c.i);
    }
    moeLayers.sort((a, b) => a - b);
    gpuFirst = moeLayers.length ? moeLayers[0] : last;
  }

  // Priority 4: Extra KV slots from whatever headroom remains after trunk + experts.
  const afterMoe = Math.max(0, opts.totalGpuBudgetBytes - mandatory - moeBytes);
  const extraCapacity = kvPerSlotBytes > 0 ? Math.floor(afterMoe / kvPerSlotBytes) : requestedSlots - 1;
  const plannedSlots = 1 + Math.min(requestedSlots - 1, extraCapacity);
  const extraKvTruncated = plannedSlots < requestedSlots;
  const remainingBytes = Math.max(0, afterMoe - (plannedSlots - 1) * kvPerSlotBytes);

  return {
    totalGpuBudgetBytes: opts.totalGpuBudgetBytes,
    trunkBytes,
    drafterBytes,
    kvPerSlotBytes,
    moeBudgetBytes,
    moeBytes,
    moeLayers,
    gpuFirst,
    requestedSlots,
    plannedSlots,
    extraKvTruncated,
    remainingBytes,
  };
}
