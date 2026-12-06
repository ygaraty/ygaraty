// Qwen4 native session adapter. C/wgpu compute; TypeScript host scheduling.
// Local model paths and native library come only from the user's launcher.
import type { createCwgpu } from "./qwen4_cwgpu.ts";
import { cpuExperts } from "./qwen4_cpu_experts.ts";
import { Qwen4GpuMoe } from "./qwen4_gpu_moe.ts";
import { openStage } from "./qwen4_native.ts";
import { tokenBody, topToken } from "./qwen4_response.mjs";

interface Config {
  url: string;
  key: string;
  identity: string;
  slot: number;
  manifest: string;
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
if (
  base.protocol !== "https:" || base.username || base.password || base.search ||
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
let model: Awaited<ReturnType<typeof openStage>> | undefined;
try {
  const joined = await (await request(
    "/qwen4/join",
    new TextEncoder().encode(JSON.stringify({
      identity: config.identity,
      executor: "c-wgpu",
      slot: config.slot,
      decodeBatch: 4,
      prefixFork: true,
      activationBatch: true,
      activationBatchMax: 32,
      prefillBatch: config.slot === 0 && config.cpuExpertLibrary && Deno.build.os === "linux" ? 32 : 1,
    })),
  )).json();
  worker = joined.worker;
  if (
    typeof worker !== "string" || !/^[a-f0-9]{48}$/.test(worker) ||
    joined.identity !== config.identity ||
    !Number.isInteger(joined.first) || !Number.isInteger(joined.last)
  ) throw Error("Invalid assignment");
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
  const maxGpuLayers = Deno.build.os === "darwin" ? 20 : 10;
  const gpuFirst = Math.max(stage.first, stage.last - maxGpuLayers);
  if (gpuFirst < stage.last) {
    gpuMoe = new Qwen4GpuMoe(model.gpu, model.manifest, gpuFirst, stage.last);
    stage.gpuMoe = gpuMoe;
  }
  if (config.cpuExpertLibrary && stage.first < gpuFirst) {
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
  await (await request("/qwen4/ready", new Uint8Array())).arrayBuffer();
  console.log(
    JSON.stringify({
      ready: true,
      executor: "c-wgpu",
      routedExperts: cpu ? "cpu-repack" : "gpu",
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
      if (count > 16 && stage.cpuExperts)
        await stage.prefillResiduals(tokens, inputs);
      else
        for (let j = 0; j < count; j++) await stage.advance(tokens[j], inputs[j]);
    } else if (operation === "prefill-batch") {
      if (position !== stage.position || !raw.byteLength || raw.byteLength % 4 || raw.byteLength > 128)
        throw Error("Invalid prefill positions or length");
      const view = new DataView(raw);
      const tokens = Uint32Array.from({ length: raw.byteLength / 4 }, (_, j) => view.getUint32(4 * j, true));
      body = new Uint8Array((await stage.prefill(tokens)).buffer);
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
      if (operation === "prefill") {
        if (stage.last !== manifest.config.layers) {
          throw Error("Prefill acknowledgement requires final stage");
        }
        await stage.advance(token, hidden);
        modelMs = performance.now() - started;
      } else if (operation === "step-token") {
        body = new Uint8Array(tokenBody(await model.runToken(token, hidden)));
        modelMs = performance.now() - started;
      } else {
        const result = await model.run(token, hidden);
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
  if (!stopped) {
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
  model?.close();
  for (const signal of ["SIGTERM", "SIGINT"] as const) {
    Deno.removeSignalListener(signal, stop);
  }
}
