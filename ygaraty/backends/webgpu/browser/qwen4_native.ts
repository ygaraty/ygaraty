// Local model IO shared by the Qwen4 research probes. Never serves arbitrary paths.
import { Gpu } from "./qwen35_gpu.mjs";
import { Qwen4TokenStage } from "./qwen4_gpu.mjs";
import { Qwen4NgramLookup } from "./qwen4_host.mjs";
export async function openStage(
  manifestPath: string,
  first: number,
  last?: number,
  expertCacheBytes = 0,
  profileToken?: number | null,
  kernels: "reference" | "fast-q8" = "reference",
  nativeLibrary?: string,
  profileHost = false,
  tensorIO: "auto" | "async" | "sync" = "auto",
  moeBatchSize = 1,
  contextOverride?: number,
) {
  if (![1, 2, 4, 8].includes(moeBatchSize)) {
    throw Error("MoE batch size must be 1, 2, 4 or 8");
  }
  if (nativeLibrary && profileToken != null) {
    throw Error("GPU timestamp profiling is unavailable with the C executor");
  }
  if (!["auto", "async", "sync"].includes(tensorIO)) {
    throw Error("Unknown tensor IO mode");
  }
  const synchronous = tensorIO === "sync" ||
    tensorIO === "auto" && !!nativeLibrary;
  const manifest = JSON.parse(await Deno.readTextFile(manifestPath));
  if (contextOverride && Number.isSafeInteger(contextOverride) && contextOverride >= 1 && contextOverride <= 131072) {
    manifest.config.context = contextOverride;
  }
  const files = await Promise.all(
    manifest.paths.map((p: string) => Deno.open(p, { read: true })),
  );
  const gpu = nativeLibrary
    ? (await import("./qwen4_cwgpu.ts")).createCwgpu(nativeLibrary, profileHost)
    : (await Gpu.create()) as Gpu;
  gpu.defer = true;
  if (kernels !== "reference" && kernels !== "fast-q8") {
    throw Error("Unknown Qwen4 kernel mode");
  }
  // Q8_0 was taking the generic scalar decoder despite an existing packed matvec.
  gpu.fastQ8 = kernels === "fast-q8";
  const info = gpu.adapter!.info;
  // Adjacent lanes read adjacent Q8 words on the profiled Radeon 680M.
  const radeonKernels = Boolean(nativeLibrary) && gpu.fastQ8 && Deno.build.os === "linux" &&
    /\bRADV REMBRANDT\b/i.test(info.description);
  if (radeonKernels) {
    gpu.tiledDeltaPrefill = true;
    gpu.q8DecodeShape = { tpr: 32, lanes: 8 };
  }
  const adapter = {
    vendor: info.vendor,
    architecture: info.architecture,
    device: info.device,
    description: info.description,
    isFallbackAdapter: info.isFallbackAdapter,
  };
  if (adapter.isFallbackAdapter) {
    throw Error("Software adapter is not GPU validation");
  }
  const io = { ioMs: 0, ioCalls: 0, ioBytes: 0 };
  const read = async (name: string, offset: number, length: number) => {
    const t = manifest.tensors[name];
    if (
      !t || !Number.isSafeInteger(offset) || !Number.isSafeInteger(length) ||
      offset < 0 || length < 0 || offset + length > t.nbytes
    ) throw Error("Tensor read out of bounds");
    const started = profileHost ? performance.now() : 0;
    const file = files[t.shard];
    // This process owns a single serial stage. Cached local file reads do not
    // need two thread-pool round trips per tensor; GPU work remains asynchronous.
    if (synchronous) file.seekSync(t.offset + offset, Deno.SeekMode.Start);
    else await file.seek(t.offset + offset, Deno.SeekMode.Start);
    const data = new Uint8Array(length);
    let at = 0;
    while (at < length) {
      const n = synchronous
        ? file.readSync(data.subarray(at))
        : await file.read(data.subarray(at));
      if (n === null || n === 0) throw Error("Short tensor");
      at += n;
    }
    if (profileHost) {
      io.ioMs += performance.now() - started;
      io.ioCalls++;
      io.ioBytes += length;
    }
    return data;
  };
  const table = manifest.tensors["per_layer_token_embd.weight"];
  const makeLookup = () => new Qwen4NgramLookup(
    manifest.ngram,
    table.shape[1],
    (row: number) =>
      read(
        "per_layer_token_embd.weight",
        row * table.row_bytes,
        table.row_bytes,
      ),
    16 << 20,
    table.kind,
  );
  let ple = makeLookup();
  const lookups = [ple];
  const stage = new Qwen4TokenStage(
    gpu,
    manifest,
    read,
    (t: number, p: number) => ple.lookup(t, p),
    first,
    last ?? manifest.config.layers,
    expertCacheBytes,
    moeBatchSize,
  );
  stage.packedRecurrentInputs = radeonKernels;
  let profile: Record<string, unknown> | null = null;
  const run = async (token: number, hidden?: Float32Array<ArrayBuffer>) => {
    if (stage.position !== profileToken) return await stage.run(token, hidden);
    if (!gpu.device.features.has("timestamp-query")) {
      throw Error("GPU timestamp queries are unavailable");
    }
    gpu.takeProfile();
    const position = stage.position,
      started = performance.now(),
      before = { ...gpu.host };
    (gpu as unknown as { profiling: boolean | "detail" }).profiling = "detail";
    try {
      const result = await stage.run(token, hidden);
      const records = gpu.takeProfile(),
        kernelGpuMs: Record<string, number> = {},
        dispatches: Record<string, number> = {};
      for (const record of records) {
        for (const [name, ms] of Object.entries(record.gpuByName ?? {})) {
          kernelGpuMs[name] = (kernelGpuMs[name] ?? 0) + Number(ms);
        }
        for (const [name, count] of Object.entries(record.byName)) {
          dispatches[name] = (dispatches[name] ?? 0) + Number(count);
        }
      }
      profile = {
        position,
        wallSeconds: (performance.now() - started) / 1000,
        kernelGpuMs,
        dispatches,
        host: Object.fromEntries(
          Object.entries(gpu.host).map((
            [k, v],
          ) => [k, v - before[k as keyof typeof before]]),
        ),
      };
      return result;
    } finally {
      gpu.profiling = false;
    }
  };
  return {
    run,
    runToken: stage.runToken.bind(stage),
    tensorIO: synchronous ? "sync" : "async",
    moeBatchSize,
    hostSnapshot(): Record<string, number> {
      const cache = stage.expertCache.snapshot();
      return {
        ...io,
        submitMs: gpu.host.submit,
        mapMs: gpu.host.map,
        waitMs: gpu.host.wait,
        submits: gpu.host.submits,
        maps: gpu.host.maps,
        ...("nativeTiming" in gpu
          ? gpu.nativeTiming as Record<string, number>
          : {}),
        cacheMisses: cache.misses,
        cacheHits: cache.hits,
        expertUploadBytes: cache.uploadedBytes,
        expertEvictions: cache.evictions,
      };
    },
    get profile() {
      return profile;
    },
    stage,
    gpu,
    adapter,
    manifest,
    get ple() { return ple; },
    selectChat(id: number) {
      stage.selectChat(id);
      ple = lookups[id] ??= makeLookup();
    },
    async forkChat(source: number, position: number) {
      await stage.forkChat(source, position);
      ple.copyHistory(lookups[source]);
    },
    reset() {
      stage.reset();
      ple.reset();
    },
    close() {
      stage.destroy();
      gpu.device.destroy();
      for (const f of files) f.close();
    },
  };
}
