// Local model IO shared by the Qwen4 research probes. Never serves arbitrary paths.
import { Gpu } from "./qwen35_gpu.mjs";
import { Qwen4TokenStage } from "./qwen4_gpu.mjs";
import { Qwen4NgramLookup } from "./qwen4_host.mjs";
export async function openStage(
  manifestPath: string,
  first: number,
  last?: number,
  expertCacheBytes = 0,
  profileToken?: number,
  kernels: "reference" | "fast-q8" = "reference",
) {
  const manifest = JSON.parse(await Deno.readTextFile(manifestPath));
  const files = await Promise.all(
    manifest.paths.map((p: string) => Deno.open(p, { read: true })),
  );
  const gpu = await Gpu.create();
  gpu.defer = true;
  if (kernels !== "reference" && kernels !== "fast-q8") {
    throw Error("Unknown Qwen4 kernel mode");
  }
  // Q8_0 was taking the generic scalar decoder despite an existing packed matvec.
  gpu.fastQ8 = kernels === "fast-q8";
  const info = gpu.adapter!.info;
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
  const read = async (name: string, offset: number, length: number) => {
    const t = manifest.tensors[name];
    if (
      !t || !Number.isSafeInteger(offset) || !Number.isSafeInteger(length) ||
      offset < 0 || length < 0 || offset + length > t.nbytes
    ) throw Error("Tensor read out of bounds");
    const file = files[t.shard];
    await file.seek(t.offset + offset, Deno.SeekMode.Start);
    const data = new Uint8Array(length);
    let at = 0;
    while (at < length) {
      const n = await file.read(data.subarray(at));
      if (n === null) throw Error("Short tensor");
      at += n;
    }
    return data;
  };
  const table = manifest.tensors["per_layer_token_embd.weight"];
  const ple = new Qwen4NgramLookup(
    manifest.ngram,
    table.shape[1],
    (row: number) =>
      read(
        "per_layer_token_embd.weight",
        row * table.row_bytes,
        table.row_bytes,
      ),
  );
  const stage = new Qwen4TokenStage(
    gpu,
    manifest,
    read,
    (t: number, p: number) => ple.lookup(t, p),
    first,
    last ?? manifest.config.layers,
    expertCacheBytes,
  );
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
    get profile() {
      return profile;
    },
    stage,
    gpu,
    adapter,
    manifest,
    ple,
    close() {
      stage.destroy();
      gpu.device.destroy();
      for (const f of files) f.close();
    },
  };
}
