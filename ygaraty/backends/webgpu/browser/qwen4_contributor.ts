// Qwen4 native session adapter. C/wgpu compute; TypeScript host scheduling.
// Local model paths and native library come only from the user's launcher.
import type { createCwgpu } from "./qwen4_cwgpu.ts";
import { cpuExperts } from "./qwen4_cpu_experts.ts";
import { Qwen4DFlashDrafter } from "./qwen4_dflash.ts";
import { Qwen4GpuMoe } from "./qwen4_gpu_moe.ts";
import { planQwen4Memory } from "./qwen4_memory_plan.mjs";
import { Qwen4MetalMoe } from "./qwen4_metal_moe.ts";
import { Qwen4MetalStage } from "./qwen4_metal_stage.ts";
import { Qwen4MtpHead } from "./qwen4_mtp.ts";
import { openStage } from "./qwen4_native.ts";
import { tokenBody, topToken } from "./qwen4_response.mjs";

interface Config {
  url: string;
  key: string;
  identity: string;
  slot: number;
  manifest: string;
  mtpManifest?: string | null;
  dflashDir?: string | null;
  metalMoeLibrary?: string | null;
  metalMoeShaderDir?: string | null;
  metalStageLibrary?: string | null;
  metalStageShaderDir?: string | null;
  vulkanStageLibrary?: string | null;
  vulkanStageSpvDir?: string | null;
  gpuBudgetMiB?: number | null;
  nativeLibrary: string;
  cpuExpertLibrary?: string;
  cpuExpertThreads?: number;
  cpuExpertLayerBatch?: boolean;
  expertCacheBytes: number;
  kernels: "reference" | "fast-q8";
  profileHost?: boolean;
  moeBatchSize?: number;
  tensorIO?: "auto" | "async" | "sync";
}
const config: Config = JSON.parse(await Deno.readTextFile(Deno.args[0]));
const base = new URL(config.url);
const localHttp = base.protocol === "http:" &&
  ["127.0.0.1", "localhost", "[::1]"].includes(base.hostname);
if (
  (base.protocol !== "https:" && !localHttp) || base.username || base.password || base.search ||
  base.hash
) {
  throw Error("Invalid coordinator origin");
}
let worker = "", stopped = false;
const abort = new AbortController();
const stop = () => {
  stopped = true;
  abort.abort();
};
for (const signal of ["SIGTERM", "SIGINT"] as const) {
  Deno.addSignalListener(signal, stop);
}
async function request(
  path: string,
  body: Uint8Array<ArrayBuffer>,
  headers: Record<string, string> = {},
) {
  const response = await fetch(new URL(path, base), {
    method: "POST",
    redirect: "error",
    signal: AbortSignal.any([abort.signal, AbortSignal.timeout(150000)]),
    headers: {
      authorization: `Bearer ${config.key}`,
      "X-Worker": worker,
      ...headers,
    },
    body,
  });
  if (!response.ok) {
    await response.body?.cancel();
    throw Error(`Coordinator returned HTTP ${response.status}`);
  }
  return response;
}
let cpu: ReturnType<typeof cpuExperts> | undefined;
let metalMoe: Qwen4MetalMoe | undefined;
let metalStage: Qwen4MetalStage | undefined;
let model: Awaited<ReturnType<typeof openStage>> | undefined;
let mtp: Qwen4MtpHead | undefined;
let dflash: Qwen4DFlashDrafter | undefined;
const dflashDir = config.dflashDir || null;
let pleBeforeVerify: ReturnType<NonNullable<typeof model>["ple"]["snapshot"]> | null = null;
let verifyHeadTokens: Uint32Array | null = null;
let verifyHeadStart = 0;
try {
  const useMetalStage = Deno.build.os === "darwin" &&
    Boolean(config.metalStageLibrary && config.metalStageShaderDir);
  const useVulkanStage = Deno.build.os === "linux" &&
    Boolean(config.vulkanStageLibrary && config.vulkanStageSpvDir);
  const useNativeStage = useMetalStage || useVulkanStage;
  const joined = await (await request(
    "/qwen4/join",
    new TextEncoder().encode(JSON.stringify({
      identity: config.identity,
      executor: "c-wgpu",
      slot: config.slot,
      capabilities: config.capabilities ?? undefined,
      decodeBatch: useNativeStage ? 1 : 4,
      prefixFork: !useNativeStage,
      activationBatch: true,
      activationBatchMax: useNativeStage ? 8 : 32,
      mtpVerify: true,
      mtpHead: Boolean(config.mtpManifest || dflashDir),
      prefillBatch: useNativeStage
        ? 8
        : (config.slot === 0 && config.cpuExpertLibrary && Deno.build.os === "linux" ? 32 : 1),
    })),
  )).json();
  worker = joined.worker;
  if (
    typeof worker !== "string" || !/^[a-f0-9]{48}$/.test(worker) ||
    joined.identity !== config.identity ||
    !Number.isInteger(joined.first) || !Number.isInteger(joined.last)
  ) throw Error("Invalid assignment");
  if (useNativeStage) {
    metalStage = new Qwen4MetalStage(
      useVulkanStage ? config.vulkanStageLibrary! : config.metalStageLibrary!,
      useVulkanStage ? config.vulkanStageSpvDir! : config.metalStageShaderDir!,
      config.manifest,
      joined.first,
      joined.last,
      joined.context,
      useVulkanStage ? null : config.mtpManifest,
      useVulkanStage ? null : dflashDir,
      useVulkanStage ? "vulkan" : "metal",
    );
    await (await request("/qwen4/ready", new Uint8Array())).arrayBuffer();
    console.log(
      JSON.stringify({
        ready: true,
        executor: useVulkanStage ? "vulkan-native" : "metal-native",
        routedExperts: useVulkanStage ? "vulkan-resident" : "metal-resident",
        mtpHead: metalStage.hasMtp || metalStage.hasDflash,
        drafter: metalStage.hasDflash ? "metal-dflash2" : (metalStage.hasMtp ? "metal-mtp" : "none"),
        slot: config.slot,
        layers: [metalStage.first, metalStage.last],
      }),
    );
    let body: Uint8Array<ArrayBuffer> = new Uint8Array(),
      task = 0,
      seconds = 0,
      digest = "";
    const width = metalStage.manifest.config.hidden * metalStage.manifest.config.hc;
    while (!stopped) {
      const response = await request("/qwen4/exchange", body, {
        "X-Task": String(task),
        "X-Seconds": String(seconds),
        "X-GPU-Peak-Bytes": "0",
        "X-Logits-SHA256": digest,
      });
      body = new Uint8Array();
      task = 0;
      seconds = 0;
      digest = "";
      if (response.status === 204) continue;
      const next = Number(response.headers.get("X-Task"));
      let position = Number(response.headers.get("X-Position"));
      let operation = response.headers.get("X-Operation");
      if (operation?.startsWith("chat-")) {
        position = Math.floor(position / 4);
        operation = operation.slice(5);
      }
      if (!Number.isSafeInteger(next) || next < 1) throw Error("Invalid task identity");
      const raw = await response.arrayBuffer();
      const started = performance.now();
      if (operation === "reset") {
        metalStage.reset();
        pleBeforeVerify = null;
        verifyHeadTokens = null;
      } else if (operation === "sampling") {
        const view = new DataView(raw);
        const temperature = view.getFloat32(0, true);
        const topP = view.getFloat32(4, true);
        const topK = view.getUint32(8, true);
        const seed = view.getBigUint64(12, true);
        metalStage.setSampling(temperature, topP, topK, seed);
      } else if (operation === "commit-verify") {
        const accepted = new DataView(raw).getUint32(0, true);
        metalStage.commitVerify(accepted);
        if (pleBeforeVerify && verifyHeadTokens && metalStage.ple && accepted < verifyHeadTokens.length) {
          metalStage.ple.restore(pleBeforeVerify);
          for (let j = 0; j < accepted; j++) {
            await metalStage.ple.lookup(verifyHeadTokens[j], verifyHeadStart + j);
          }
        }
        pleBeforeVerify = null;
        verifyHeadTokens = null;
      } else if (operation === "step-token-mtp") {
        const view = new DataView(raw);
        const K = view.getUint32(0, true);
        const token = view.getUint32(4, true);
        const hidden = metalStage.first === 0 ? undefined : new Float32Array(raw.slice(8));
        const startPos = metalStage.position;
        const nextTok = await metalStage.runToken(token, hidden);
        if (metalStage.hasDflash) metalStage.dflashCommitContext(1, startPos);
        const out = new Uint32Array(1 + K);
        out[0] = nextTok;
        if (K > 0) {
          if (metalStage.hasDflash) {
            const drafted = metalStage.dflashDraft(nextTok, startPos + 1, K);
            for (let k = 0; k < K; k++) out[1 + k] = drafted[k];
          } else if (metalStage.hasMtp) {
            let dTok = metalStage.mtpStep(nextTok, 0, true);
            out[1] = dTok;
            for (let k = 1; k < K; k++) {
              dTok = metalStage.mtpStep(dTok, 0xffffffff, true);
              out[1 + k] = dTok;
            }
          }
        }
        body = new Uint8Array(out.buffer);
      } else if (operation === "verify") {
        const view = new DataView(raw);
        const singleWorker = metalStage.first === 0 && metalStage.last === metalStage.totalLayers;
        if (singleWorker) {
          const K = view.getUint32(0, true);
          const M = view.getUint32(4, true);
          const tokens = Uint32Array.from({ length: M }, (_, j) => view.getUint32((2 + j) * 4, true));
          const pleSnap = metalStage.ple ? metalStage.ple.snapshot() : null;
          const startPos = metalStage.position;
          const preds = (await metalStage.verify(tokens)) as Uint32Array;
          let accepted = 1;
          for (let k = 0; k < M - 1; k++) {
            if (preds[k] === tokens[k + 1]) accepted++;
            else break;
          }
          metalStage.commitVerify(accepted);
          if (pleSnap && metalStage.ple && accepted < M) {
            metalStage.ple.restore(pleSnap);
            for (let j = 0; j < accepted; j++) {
              await metalStage.ple.lookup(tokens[j], startPos + j);
            }
          }
          if (metalStage.hasDflash) {
            metalStage.dflashCommitContext(accepted, startPos);
          } else if (metalStage.hasMtp) {
            const rejectedExtra = Math.max(0, (M - 2) - Math.max(0, accepted - 2));
            metalStage.mtpPosition = Math.max(0, metalStage.mtpPosition - rejectedExtra);
          }
          const out = new Uint32Array(1 + accepted + K);
          out[0] = accepted;
          for (let j = 0; j < accepted; j++) out[1 + j] = preds[j];
          if (K > 0) {
            if (metalStage.hasDflash) {
              const drafted = metalStage.dflashDraft(preds[accepted - 1], startPos + accepted, K);
              for (let k = 0; k < K; k++) out[1 + accepted + k] = drafted[k];
            } else if (metalStage.hasMtp) {
              for (let j = 0; j + 1 < accepted; j++) {
                metalStage.mtpStep(preds[j], j, false);
              }
              let dTok = metalStage.mtpStep(preds[accepted - 1], accepted - 1, true);
              out[1 + accepted] = dTok;
              for (let k = 1; k < K; k++) {
                dTok = metalStage.mtpStep(dTok, 0xffffffff, true);
                out[1 + accepted + k] = dTok;
              }
            }
          }
          body = new Uint8Array(out.buffer);
        } else if (metalStage.first === 0) {
          const prevCommit = view.getUint32(0, true);
          const M = view.getUint32(4, true);
          if (prevCommit > 0) {
            metalStage.commitVerify(prevCommit);
            if (pleBeforeVerify && verifyHeadTokens && metalStage.ple && prevCommit < verifyHeadTokens.length) {
              metalStage.ple.restore(pleBeforeVerify);
              for (let j = 0; j < prevCommit; j++) {
                await metalStage.ple.lookup(verifyHeadTokens[j], verifyHeadStart + j);
              }
            }
            pleBeforeVerify = null;
            verifyHeadTokens = null;
          }
          const tokens = Uint32Array.from({ length: M }, (_, j) => view.getUint32((2 + j) * 4, true));
          pleBeforeVerify = metalStage.ple ? metalStage.ple.snapshot() : null;
          verifyHeadTokens = tokens;
          verifyHeadStart = metalStage.position;
          const res = (await metalStage.verify(tokens)) as Float32Array<ArrayBuffer>;
          body = new Uint8Array(res.buffer);
        } else {
          const K = view.getUint32(0, true);
          const M = view.getUint32(4, true);
          const floatBase = (2 + M) * 4;
          const tokens = Uint32Array.from({ length: M }, (_, j) => view.getUint32((2 + j) * 4, true));
          const inputs = Array.from({ length: M }, (_, j) =>
            new Float32Array(raw.slice(floatBase + j * width * 4, floatBase + (j + 1) * width * 4)));
          const startPos = metalStage.position;
          const preds = (await metalStage.verify(tokens, inputs)) as Uint32Array;
          let accepted = 1;
          for (let k = 0; k < M - 1; k++) {
            if (preds[k] === tokens[k + 1]) accepted++;
            else break;
          }
          metalStage.commitVerify(accepted);
          if (metalStage.hasDflash) {
            metalStage.dflashCommitContext(accepted, startPos);
          } else if (metalStage.hasMtp) {
            const rejectedExtra = Math.max(0, (M - 2) - Math.max(0, accepted - 2));
            metalStage.mtpPosition = Math.max(0, metalStage.mtpPosition - rejectedExtra);
          }
          const out = new Uint32Array(1 + accepted + K);
          out[0] = accepted;
          for (let j = 0; j < accepted; j++) out[1 + j] = preds[j];
          if (K > 0) {
            if (metalStage.hasDflash) {
              const drafted = metalStage.dflashDraft(preds[accepted - 1], startPos + accepted, K);
              for (let k = 0; k < K; k++) out[1 + accepted + k] = drafted[k];
            } else if (metalStage.hasMtp) {
              for (let j = 0; j + 1 < accepted; j++) {
                metalStage.mtpStep(preds[j], j, false);
              }
              let dTok = metalStage.mtpStep(preds[accepted - 1], accepted - 1, true);
              out[1 + accepted] = dTok;
              for (let k = 1; k < K; k++) {
                dTok = metalStage.mtpStep(dTok, 0xffffffff, true);
                out[1 + accepted + k] = dTok;
              }
            }
          }
          body = new Uint8Array(out.buffer);
        }
      } else if (operation === "prefill-activations") {
        const count = raw.byteLength / (4 + width * 4);
        const ids = new DataView(raw, 0, count * 4);
        const inputs = Array.from({ length: count }, (_, j) =>
          new Float32Array(raw, (count + j * width) * 4, width));
        const tokens = Uint32Array.from(inputs, (_, j) => ids.getUint32(j * 4, true));
        await metalStage.prefillResiduals(tokens, inputs);
      } else if (operation === "prefill-batch") {
        const view = new DataView(raw);
        const tokens = Uint32Array.from({ length: raw.byteLength / 4 }, (_, j) => view.getUint32(4 * j, true));
        body = new Uint8Array((await metalStage.prefill(tokens)).buffer);
      } else if (operation === "prefill") {
        const token = new DataView(raw).getUint32(0, true);
        const hidden = metalStage.first === 0 ? undefined : new Float32Array(raw.slice(4));
        const startPos = metalStage.position;
        await metalStage.advance(token, hidden);
        if (metalStage.hasDflash) metalStage.dflashCommitContext(1, startPos);
      } else if (operation === "step-token" || operation === "step") {
        const token = new DataView(raw).getUint32(0, true);
        const hidden = metalStage.first === 0 ? undefined : new Float32Array(raw.slice(4));
        const startPos = metalStage.position;
        if (metalStage.last === metalStage.totalLayers) {
          body = new Uint8Array(tokenBody(await metalStage.runToken(token, hidden)));
          if (metalStage.hasDflash) metalStage.dflashCommitContext(1, startPos);
          if (operation === "step") {
            digest = Array.from(
              new Uint8Array(await crypto.subtle.digest("SHA-256", body)),
            ).map((x) => x.toString(16).padStart(2, "0")).join("");
          }
        } else {
          body = new Uint8Array((await metalStage.runHidden(token, hidden)).buffer);
        }
      } else {
        throw Error(`Unknown work operation: ${operation}`);
      }
      seconds = (performance.now() - started) / 1000;
      task = next;
    }
    throw Error("STOPPED_CLEAN");
  }
  model = await openStage(
    config.manifest,
    joined.first,
    joined.last,
    config.expertCacheBytes,
    undefined,
    config.kernels,
    config.nativeLibrary,
    config.profileHost,
    config.tensorIO,
    config.moeBatchSize,
    joined.context,
  );
  const { stage, manifest } = model;
  if (joined.context !== manifest.config.context) {
    throw Error("Context differs from local model");
  }
  let gpuMoe: Qwen4GpuMoe | undefined;
  // Explicit GPU memory-priority ordering: trunk -> drafter + 1st KV -> routed MoE -> extra KV slots.
  // Empirically verified safe budgets:
  // - Apple M5 (24 GiB Metal): 12.0 GiB total / 8.65 GiB MoE cap (20L Q4_K_M or 37L IQ2_S at pressure=1)
  // - Linux Radeon 680M (RADV): 6.2 GiB total / 4.4 GiB MoE cap (10L Q4_K_M or 16L IQ2_S)
  const MiB = 1024 * 1024;
  const GiB = 1024 * MiB;
  const envBudgetMiB = Number(config.gpuBudgetMiB || 0);
  const totalGpuBudgetBytes = envBudgetMiB > 0
    ? envBudgetMiB * MiB
    : (Deno.build.os === "darwin" ? 12.5 * GiB : 6.2 * GiB);
  const maxMoeBytes = Deno.build.os === "darwin" ? 8.65 * GiB : 4.4 * GiB;
  const isFinalStage = stage.last === manifest.config.layers;
  const drafterEstimateBytes = isFinalStage
    ? (dflashDir ? 340 * MiB : (config.mtpManifest ? 460 * MiB : 0))
    : 0;
  const requestedSlots = Number.isInteger(joined.slots) && joined.slots > 0 ? joined.slots : 1;
  const memPlan = planQwen4Memory(manifest, stage.first, stage.last, {
    totalGpuBudgetBytes,
    maxMoeBytes,
    drafterBytes: drafterEstimateBytes,
    requestedSlots,
    contiguousSuffix: Boolean(config.cpuExpertLibrary),
  });
  if (memPlan.extraKvTruncated) {
    console.error(
      `[qwen4] memory plan: keeping trunk (${(memPlan.trunkBytes / MiB).toFixed(0)} MiB) + ` +
      `${memPlan.moeLayers.length} GPU MoE layers (${(memPlan.moeBytes / MiB).toFixed(0)} MiB); ` +
      `headroom fits ${memPlan.plannedSlots}/${memPlan.requestedSlots} KV slots`,
    );
  }
  const gpuFirst = memPlan.gpuFirst;
  if (memPlan.moeLayers.length) {
    gpuMoe = config.cpuExpertLibrary
      ? new Qwen4GpuMoe(model.gpu, model.manifest, gpuFirst, stage.last)
      : new Qwen4GpuMoe(model.gpu, model.manifest, stage.first, stage.last, memPlan.moeLayers);
    stage.gpuMoe = gpuMoe;
  }
  const moeSet = new Set(memPlan.moeLayers);
  const overflowLayers = Array.from({ length: stage.last - stage.first }, (_, idx) => stage.first + idx)
    .filter((i) => !moeSet.has(i));
  if (Deno.build.os === "darwin" && config.metalMoeLibrary && config.metalMoeShaderDir && overflowLayers.length > 0) {
    metalMoe = new Qwen4MetalMoe(
      config.metalMoeLibrary,
      config.metalMoeShaderDir,
      model.manifest,
      stage.first,
      stage.last,
      32,
      overflowLayers,
    );
    const runMetal = (layer: number, x: Float32Array, ids: Int32Array, weights: Float32Array) =>
      metalMoe!.run(layer, x, ids, weights);
    stage.cpuExperts = runMetal;
    stage.cpuExpertBatch = runMetal;
  }
  if (!metalMoe && config.cpuExpertLibrary && stage.first < gpuFirst) {
    cpu = cpuExperts(model, config.cpuExpertLibrary, config.cpuExpertThreads, gpuFirst);
    if (
      (Deno.build.os === "darwin" || config.cpuExpertLayerBatch) &&
      "handoffRead" in model.gpu
    ) {
      const gpu = model.gpu as ReturnType<typeof createCwgpu>;
      gpu.reuseStaging = true;
      gpu.shortHandoffWait = Deno.build.os === "darwin";
      stage.nativeHandoff = {
        batchRouter: true,
        batchAttention: config.cpuExpertLayerBatch,
        batchResidual: config.cpuExpertLayerBatch,
        overlap: true,
        read: gpu.handoffRead.bind(gpu),
      };
    }
  } else if (Deno.build.os === "darwin" && "handoffRead" in model.gpu) {
    const gpu = model.gpu as ReturnType<typeof createCwgpu>;
    gpu.reuseStaging = true;
    gpu.shortHandoffWait = true;
  }
  const dflashHooks = {
    embedRow: (tok: number) => stage.embedRow(tok),
    projectHidden: (h: GPUBuffer, lg: GPUBuffer, cnt: number) => stage.projectHidden(h, lg, cnt),
  };
  if (dflashDir && stage.last === manifest.config.layers) {
    const vocab = manifest.tensors["output.weight"]?.shape[0] ?? manifest.tensors["token_embd.weight"]?.shape[0];
    dflash = new Qwen4DFlashDrafter(
      model.gpu,
      dflashDir,
      manifest.config.hidden,
      vocab,
      manifest.config.layers,
      stage.first,
      stage.last,
    );
    stage.onAttnInput = (layer, hidden, count, inOpen) => dflash!.tapLayer(layer, hidden, count, inOpen);
  } else if (config.mtpManifest && stage.last === manifest.config.layers) {
    const mtpManifest = JSON.parse(await Deno.readTextFile(config.mtpManifest));
    mtpManifest.config.context = joined.context;
    mtp = new Qwen4MtpHead(model.gpu, mtpManifest, 512 * 1024 * 1024);
  }
  await (await request("/qwen4/ready", new Uint8Array())).arrayBuffer();
  console.log(
    JSON.stringify({
      ready: true,
      executor: "c-wgpu",
      routedExperts: metalMoe ? "metal-moe" : (cpu ? "cpu-repack" : "gpu"),
      mtpHead: Boolean(mtp || dflash),
      drafter: dflash ? "dflash2" : (mtp ? "mtp" : "none"),
      memoryPlan: {
        trunkMiB: Math.round(memPlan.trunkBytes / MiB),
        drafterMiB: Math.round((dflash ? dflash.gpuBytes : memPlan.drafterBytes) / MiB),
        moeMiB: Math.round(memPlan.moeBytes / MiB),
        moeLayers: memPlan.moeLayers.length,
        kvSlotMiB: Math.round(memPlan.kvPerSlotBytes / MiB),
        plannedSlots: memPlan.plannedSlots,
      },
      tensorIO: model.tensorIO,
      moeBatchSize: model.moeBatchSize,
      adapter: model.adapter,
      slot: config.slot,
      layers: [stage.first, stage.last],
    }),
  );
  let body: Uint8Array<ArrayBuffer> = new Uint8Array(),
    task = 0,
    seconds = 0,
    digest = "";
  while (!stopped) {
    const response = await request("/qwen4/exchange", body, {
      "X-Task": String(task),
      "X-Seconds": String(seconds),
      "X-GPU-Peak-Bytes": String(model.gpu.peak),
      "X-Logits-SHA256": digest,
    });
    body = new Uint8Array();
    task = 0;
    seconds = 0;
    digest = "";
    if (response.status === 204) continue;
    const next = Number(response.headers.get("X-Task"));
    let position = Number(response.headers.get("X-Position"));
    let operation = response.headers.get("X-Operation");
    if (operation?.startsWith("chat-")) {
      if (!Number.isSafeInteger(position) || position < 0) throw Error("Invalid chat position");
      model.selectChat(position % 4);
      position = Math.floor(position / 4);
      operation = operation.slice(5);
    }
    if (!Number.isSafeInteger(next) || next < 1) {
      throw Error("Invalid task identity");
    }
    const length = Number(response.headers.get("Content-Length"));
    if (!Number.isSafeInteger(length) || length < 0 || length > 2 ** 21) {
      await response.body?.cancel();
      throw Error("Invalid coordinator payload size");
    }
    const raw = await response.arrayBuffer();
    const before = config.profileHost ? model.hostSnapshot() : null;
    const started = performance.now();
    let modelMs = 0;
    if (operation === "decode-batch") {
      const count = position;
      const stride = 12 + (stage.first === 0 ? 0 : manifest.config.hidden * manifest.config.hc * 4);
      if (!Number.isInteger(count) || count < 2 || count > 4 || raw.byteLength !== count * stride)
        throw Error("Invalid decode batch payload");
      const view = new DataView(raw), chats = [], positions = [], inputs = [];
      const tokens = new Uint32Array(count);
      for (let j = 0; j < count; j++) {
        const offset = j * stride;
        chats.push(view.getUint32(offset, true));
        positions.push(view.getUint32(offset + 4, true));
        tokens[j] = view.getUint32(offset + 8, true);
        inputs.push(stage.first === 0 ? undefined : new Float32Array(raw, offset + 12, (stride - 12) / 4));
      }
      const result = await stage.decodeBatch(tokens, chats, positions, inputs, model.selectChat);
      body = new Uint8Array(result.buffer);
    } else if (operation === "fork-prefix") {
      if (raw.byteLength !== 4) throw Error("Invalid prefix fork payload");
      await model.forkChat(new DataView(raw).getUint32(0, true), position);
    } else if (operation === "reset") {
      if (raw.byteLength) throw Error("Unexpected reset payload");
      model.reset();
      mtp?.reset();
      dflash?.reset();
      pleBeforeVerify = null;
      verifyHeadTokens = null;
    } else if (operation === "commit-verify") {
      if (raw.byteLength !== 4) throw Error("Invalid commit-verify payload");
      const accepted = new DataView(raw).getUint32(0, true);
      await stage.commitVerify(accepted);
      if (pleBeforeVerify && verifyHeadTokens && accepted < verifyHeadTokens.length) {
        model.ple.restore(pleBeforeVerify);
        for (let j = 0; j < accepted; j++) {
          await model.ple.lookup(verifyHeadTokens[j], verifyHeadStart + j);
        }
      }
      pleBeforeVerify = null;
      verifyHeadTokens = null;
    } else if (operation === "step-token-mtp") {
      const width = manifest.config.hidden * manifest.config.hc;
      const expected = 8 + (stage.first === 0 ? 0 : width * 4);
      if (
        (!mtp && !dflash) || stage.last !== manifest.config.layers ||
        raw.byteLength !== expected || position !== stage.position
      ) {
        throw Error("Invalid step-token-mtp payload");
      }
      const view = new DataView(raw);
      const K = view.getUint32(0, true);
      const token = view.getUint32(4, true);
      const hidden = stage.first === 0 ? undefined : new Float32Array(raw.slice(8));
      const startPos = stage.position;
      const nextTok = await model.runToken(token, hidden);
      if (dflash) await dflash.commitContext(1, startPos);
      const out = new Uint32Array(1 + K);
      out[0] = nextTok;
      if (K > 0) {
        if (dflash) {
          const drafted = await dflash.draft(nextTok, startPos + 1, K, dflashHooks);
          for (let k = 0; k < K; k++) out[1 + k] = drafted[k];
        } else if (mtp) {
          let dTok = await mtp.step(nextTok, stage.x, mtp.position, true);
          out[1] = dTok;
          for (let k = 1; k < K; k++) {
            dTok = await mtp.step(dTok, mtp.res, mtp.position, true);
            out[1 + k] = dTok;
          }
        }
      }
      body = new Uint8Array(out.buffer);
      modelMs = performance.now() - started;
    } else if (operation === "verify") {
      const width = manifest.config.hidden * manifest.config.hc;
      const view = new DataView(raw);
      const singleWorker = stage.first === 0 && stage.last === manifest.config.layers;
      if (singleWorker) {
        if ((!mtp && !dflash) || raw.byteLength < 12) throw Error("Invalid single-worker verify payload");
        const K = view.getUint32(0, true);
        const M = view.getUint32(4, true);
        if (M < 2 || M > 8 || K > 7 || raw.byteLength !== (2 + M) * 4 || position !== stage.position) {
          throw Error("Invalid single-worker verify batch");
        }
        const tokens = Uint32Array.from({ length: M }, (_, j) => view.getUint32((2 + j) * 4, true));
        const pleSnap = model.ple.snapshot();
        const startPos = stage.position;
        const preds = (await stage.verify(tokens)) as Uint32Array;
        let accepted = 1;
        for (let k = 0; k < M - 1; k++) {
          if (preds[k] === tokens[k + 1]) accepted++;
          else break;
        }
        const hBuf = await stage.commitVerify(accepted);
        if (accepted < M) {
          model.ple.restore(pleSnap);
          for (let j = 0; j < accepted; j++) {
            await model.ple.lookup(tokens[j], startPos + j);
          }
        }
        if (dflash) {
          await dflash.commitContext(accepted, startPos);
        } else if (mtp) {
          const rejectedExtra = Math.max(0, (M - 2) - Math.max(0, accepted - 2));
          mtp.position = Math.max(0, mtp.position - rejectedExtra);
        }
        const out = new Uint32Array(1 + accepted + K);
        out[0] = accepted;
        for (let j = 0; j < accepted; j++) out[1 + j] = preds[j];
        if (K > 0) {
          if (dflash) {
            const drafted = await dflash.draft(preds[accepted - 1], startPos + accepted, K, dflashHooks);
            for (let k = 0; k < K; k++) out[1 + accepted + k] = drafted[k];
          } else if (mtp) {
            let dTok = await mtp.step(preds[accepted - 1], hBuf, mtp.position, true);
            out[1 + accepted] = dTok;
            for (let k = 1; k < K; k++) {
              dTok = await mtp.step(dTok, mtp.res, mtp.position, true);
              out[1 + accepted + k] = dTok;
            }
          }
        }
        body = new Uint8Array(out.buffer);
        modelMs = performance.now() - started;
      } else if (stage.first === 0) {
        if (raw.byteLength < 12) throw Error("Invalid head verify payload");
        const prevCommit = view.getUint32(0, true);
        const M = view.getUint32(4, true);
        if (M < 2 || M > 8 || raw.byteLength !== (2 + M) * 4) {
          throw Error("Invalid head verify batch");
        }
        if (prevCommit > 0) {
          await stage.commitVerify(prevCommit);
          if (pleBeforeVerify && verifyHeadTokens && prevCommit < verifyHeadTokens.length) {
            model.ple.restore(pleBeforeVerify);
            for (let j = 0; j < prevCommit; j++) {
              await model.ple.lookup(verifyHeadTokens[j], verifyHeadStart + j);
            }
          }
          pleBeforeVerify = null;
          verifyHeadTokens = null;
        }
        if (position !== stage.position) throw Error("Invalid head verify position");
        const tokens = Uint32Array.from({ length: M }, (_, j) => view.getUint32((2 + j) * 4, true));
        pleBeforeVerify = model.ple.snapshot();
        verifyHeadTokens = tokens;
        verifyHeadStart = stage.position;
        const res = (await stage.verify(tokens)) as Float32Array<ArrayBuffer>;
        body = new Uint8Array(res.buffer);
        modelMs = performance.now() - started;
      } else {
        if ((!mtp && !dflash) || stage.last !== manifest.config.layers || raw.byteLength < 12) {
          throw Error("Invalid tail verify payload");
        }
        const K = view.getUint32(0, true);
        const M = view.getUint32(4, true);
        const floatBase = (2 + M) * 4;
        if (
          M < 2 || M > 8 || K > 7 ||
          raw.byteLength !== floatBase + M * width * 4 ||
          position !== stage.position
        ) {
          throw Error("Invalid tail verify batch");
        }
        const startPos = stage.position;
        const tokens = Uint32Array.from({ length: M }, (_, j) => view.getUint32((2 + j) * 4, true));
        const inputs = Array.from({ length: M }, (_, j) =>
          new Float32Array(raw.slice(floatBase + j * width * 4, floatBase + (j + 1) * width * 4)));
        const preds = (await stage.verify(tokens, inputs)) as Uint32Array;
        let accepted = 1;
        for (let k = 0; k < M - 1; k++) {
          if (preds[k] === tokens[k + 1]) accepted++;
          else break;
        }
        const hBuf = await stage.commitVerify(accepted);
        if (dflash) {
          await dflash.commitContext(accepted, startPos);
        } else if (mtp) {
          const rejectedExtra = Math.max(0, (M - 2) - Math.max(0, accepted - 2));
          mtp.position = Math.max(0, mtp.position - rejectedExtra);
        }
        const out = new Uint32Array(1 + accepted + K);
        out[0] = accepted;
        for (let j = 0; j < accepted; j++) out[1 + j] = preds[j];
        if (K > 0) {
          if (dflash) {
            const drafted = await dflash.draft(preds[accepted - 1], startPos + accepted, K, dflashHooks);
            for (let k = 0; k < K; k++) out[1 + accepted + k] = drafted[k];
          } else if (mtp) {
            let dTok = await mtp.step(preds[accepted - 1], hBuf, mtp.position, true);
            out[1 + accepted] = dTok;
            for (let k = 1; k < K; k++) {
              dTok = await mtp.step(dTok, mtp.res, mtp.position, true);
              out[1 + accepted + k] = dTok;
            }
          }
        }
        body = new Uint8Array(out.buffer);
        modelMs = performance.now() - started;
      }
    } else if (operation === "prefill-activations") {
      const width = manifest.config.hidden * manifest.config.hc;
      const count = raw.byteLength / (4 + width * 4);
      if (stage.first === 0 || stage.last !== manifest.config.layers ||
          position !== stage.position || !Number.isInteger(count) || count < 2 || count > 32 ||
          position + count > manifest.config.context)
        throw Error("Invalid prefill activation batch");
      const ids = new DataView(raw, 0, count * 4);
      const inputs = Array.from({length: count}, (_, j) =>
        new Float32Array(raw, (count + j * width) * 4, width));
      const tokens = Uint32Array.from(inputs, (_, j) => ids.getUint32(j * 4, true));
      const startPos = stage.position;
      if (count > 16 && stage.cpuExperts) {
        await stage.prefillResiduals(tokens, inputs);
        if (dflash) await dflash.commitContext(count, startPos);
      } else {
        for (let j = 0; j < count; j++) {
          await stage.advance(tokens[j], inputs[j]);
          if (dflash) await dflash.commitContext(1, startPos + j);
        }
      }
    } else if (operation === "prefill-batch") {
      if (position !== stage.position || !raw.byteLength || raw.byteLength % 4 || raw.byteLength > 128)
        throw Error("Invalid prefill positions or length");
      const view = new DataView(raw);
      const tokens = Uint32Array.from({ length: raw.byteLength / 4 }, (_, j) => view.getUint32(4 * j, true));
      const startPos = stage.position;
      body = new Uint8Array((await stage.prefill(tokens)).buffer);
      if (dflash) await dflash.commitContext(tokens.length, startPos);
      modelMs = performance.now() - started;
    } else if (
      (operation === "step" || operation === "step-token" ||
        operation === "prefill")
    ) {
      const expected = 4 +
        (stage.first === 0
          ? 0
          : manifest.config.hidden * manifest.config.hc * 4);
      if (raw.byteLength !== expected || position !== stage.position) {
        throw Error("Invalid token boundary or position");
      }
      const token = new DataView(raw).getUint32(0, true);
      const hidden = stage.first === 0
        ? undefined
        : new Float32Array(raw.slice(4));
      const startPos = stage.position;
      if (operation === "prefill") {
        if (stage.last !== manifest.config.layers) {
          throw Error("Prefill acknowledgement requires final stage");
        }
        await stage.advance(token, hidden);
        if (dflash) await dflash.commitContext(1, startPos);
        modelMs = performance.now() - started;
      } else if (operation === "step-token") {
        body = new Uint8Array(tokenBody(await model.runToken(token, hidden)));
        if (dflash) await dflash.commitContext(1, startPos);
        modelMs = performance.now() - started;
      } else {
        const result = await model.run(token, hidden);
        if (dflash) await dflash.commitContext(1, startPos);
        modelMs = performance.now() - started;
        if (stage.last === manifest.config.layers) {
          digest = Array.from(
            new Uint8Array(await crypto.subtle.digest("SHA-256", result)),
          )
            .map((x) => x.toString(16).padStart(2, "0")).join("");
          body = new Uint8Array(tokenBody(topToken(result)));
        } else body = new Uint8Array(result.buffer);
      }
    } else throw Error("Unknown work operation");
    seconds = (performance.now() - started) / 1000;
    if (
      before &&
      (operation === "step" || operation === "step-token" ||
        operation === "prefill")
    ) {
      const after = model.hostSnapshot();
      console.log(
        JSON.stringify({
          hostProfile: {
            position,
            modelMs,
            gpuPeakBytes: model.gpu.peak,
            peakDeferredBytes:
              model.stage.expertCache.snapshot().peakDeferredBytes,
            responseMs: seconds * 1000 - modelMs,
            ...Object.fromEntries(
              Object.entries(after).map(([k, v]) => [k, v - before[k]]),
            ),
          },
        }),
      );
    }
    task = next;
  }
} catch (error) {
  if (!stopped && !(error instanceof Error && error.message === "STOPPED_CLEAN")) {
    console.error(
      error instanceof Error ? error.message : "Contributor failed",
    );
    Deno.exitCode = 1;
  }
} finally {
  if (worker) {
    try {
      const response = await fetch(new URL("/qwen4/leave", base), {
        method: "POST",
        redirect: "error",
        headers: { authorization: `Bearer ${config.key}`, "X-Worker": worker },
        signal: AbortSignal.timeout(3000),
      });
      await response.body?.cancel();
    } catch { /* Coordinator may already be stopped. */ }
  }
  cpu?.close();
  metalMoe?.close();
  metalStage?.close();
  dflash?.destroy();
  mtp?.destroy();
  model?.close();
  for (const signal of ["SIGTERM", "SIGINT"] as const) {
    Deno.removeSignalListener(signal, stop);
  }
}
