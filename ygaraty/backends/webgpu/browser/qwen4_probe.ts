// deno run --unstable-webgpu --allow-read --allow-write qwen4_probe.ts MANIFEST IDS OUTPUT [FIRST LAST]
// Private manifest contains local shard paths; do not publish it in research.
import { openStage } from "./qwen4_native.ts";
const [manifestPath, idsPath, output, firstArg, lastArg] = Deno.args;
const ids = JSON.parse(await Deno.readTextFile(idsPath));
if (!Array.isArray(ids) || !ids.length || !ids.every(Number.isSafeInteger)) {
  throw Error("Expected a nonempty token ID array");
}
const cacheFlag = Deno.args.indexOf("--expert-cache-mib");
const cacheBytes = cacheFlag < 0
  ? 0
  : Number(Deno.args[cacheFlag + 1]) * 2 ** 20;
const profileFlag = Deno.args.indexOf("--profile-token");
const profileToken = profileFlag < 0
  ? undefined
  : Number(Deno.args[profileFlag + 1]);
const kernelFlag = Deno.args.indexOf("--kernels");
const kernels = kernelFlag < 0 ? "reference" : Deno.args[kernelFlag + 1];
if (kernels !== "reference" && kernels !== "fast-q8") {
  throw Error("Unknown kernel mode");
}
const nativeFlag = Deno.args.indexOf("--native-library");
const nativeLibrary = nativeFlag < 0 ? undefined : Deno.args[nativeFlag + 1];
const ioFlag = Deno.args.indexOf("--tensor-io");
const tensorIO = ioFlag < 0 ? "auto" : Deno.args[ioFlag + 1];
if (tensorIO !== "auto" && tensorIO !== "async" && tensorIO !== "sync") {
  throw Error("Unknown tensor IO mode");
}
const batchFlag = Deno.args.indexOf("--moe-batch-size");
const moeBatchSize = batchFlag < 0 ? 1 : Number(Deno.args[batchFlag + 1]);
const model = await openStage(
  manifestPath,
  Number(firstArg ?? 0),
  lastArg === undefined ? undefined : Number(lastArg),
  cacheBytes,
  profileToken,
  kernels,
  nativeLibrary,
  false,
  tensorIO,
  moeBatchSize,
);
const { stage, gpu, ple } = model;
const info = gpu.adapter!.info;
if (Deno.args.includes("--trace")) {
  stage.onLayer = async (
    layer: number,
    position: number,
    hidden: Float32Array<ArrayBuffer>,
  ) => {
    await Deno.writeFile(
      `${output}.p${position}.l${layer}`,
      new Uint8Array(hidden.buffer),
    );
  };
}
try {
  const start = performance.now();
  const flag = Deno.args.indexOf("--generate");
  const generate = flag < 0 ? 0 : Number(Deno.args[flag + 1]);
  if (!Number.isSafeInteger(generate) || generate < 0 || generate > 64) {
    throw Error("Generate must be 0..64");
  }
  const tokens: number[] = [...ids], generated: number[] = [], samples = [];
  let result: Float32Array<ArrayBuffer> = new Float32Array();
  for (const token of tokens) {
    const before = performance.now();
    result = await model.run(token);
    let top = 0;
    for (let i = 1; i < result.length; i++) {
      if (result[i] > result[top]) top = i;
    }
    const logitsSha256 = Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", result)),
    )
      .map((x) => x.toString(16).padStart(2, "0")).join("");
    const sample = {
      logitsSha256,
      position: stage.position,
      top,
      stepSeconds: (performance.now() - before) / 1000,
      seconds: (performance.now() - start) / 1000,
      allocatedBytes: gpu.allocated,
    };
    samples.push(sample);
    console.log(JSON.stringify(sample));
    if (stage.position >= ids.length) {
      await Deno.writeFile(
        `${output}.step${stage.position - ids.length}`,
        new Uint8Array(result.buffer),
      );
      if (generated.length < generate) {
        generated.push(top);
        if (generated.length < generate && top !== 248046 && top !== 248044) {
          tokens.push(top);
        }
      }
    }
  }
  await Deno.writeFile(output, new Uint8Array(result.buffer));
  let top = 0;
  for (let i = 1; i < result.length; i++) if (result[i] > result[top]) top = i;
  const report = {
    adapter: {
      vendor: info.vendor,
      architecture: info.architecture,
      device: info.device,
      description: info.description,
      isFallbackAdapter: info.isFallbackAdapter,
    },
    top,
    promptTokens: ids.length,
    processedTokens: tokens,
    generated,
    samples,
    seconds: (performance.now() - start) / 1000,
    peakBytes: gpu.peak,
    expertCache: stage.expertCache.snapshot(),
    profile: model.profile,
    kernels,
    executor: nativeLibrary ? "c-wgpu" : "deno-webgpu",
    pleBytesRead: ple.bytesRead,
  };
  await Deno.writeTextFile(output + ".json", JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
} finally {
  model.close();
}
