// Qwen4 research transport: authenticated HTTPS, binary F32 stage boundaries.
// deno run --unstable-webgpu --allow-read --allow-write --allow-net qwen4_lan.ts CONFIG.json
// CONFIG is private: manifest, first, last, keyFile plus server {host,port,cert,key}
// or client {url,ids,output}. TLS is mandatory; clients pass --cert=PUBLIC_CERT.
// No product coordinator/session support is claimed by this numerical probe.
import { openStage } from "./qwen4_native.ts";
import {
  readResponse,
  responseFormat,
  tokenBody,
  topToken,
} from "./qwen4_response.mjs";
const config = JSON.parse(await Deno.readTextFile(Deno.args[0]));
const key = (await Deno.readTextFile(config.keyFile)).trim();
if (key.length < 32) {
  throw Error(
    "A random authentication key of at least 32 characters is required",
  );
}
const model = await openStage(
  config.manifest,
  config.first,
  config.last,
  config.expertCacheBytes ?? 0,
  config.profileToken,
  config.kernels ?? "reference",
  config.nativeLibrary,
  false,
  config.tensorIO,
  config.moeBatchSize,
);
const { stage, gpu, manifest } = model;
if (config.server) {
  let busy = false, failed = false;
  const server = Deno.serve({
    hostname: config.server.host,
    port: config.server.port,
    cert: await Deno.readTextFile(config.server.cert),
    key: await Deno.readTextFile(config.server.key),
    onListen: () =>
      console.log(
        JSON.stringify({
          ready: true,
          adapter: model.adapter,
          layers: [stage.first, stage.last],
        }),
      ),
  }, async (request) => {
    if (request.headers.get("authorization") !== `Bearer ${key}`) {
      return new Response("Unauthorized", { status: 401 });
    }
    if (
      new URL(request.url).pathname !== "/step" || request.method !== "POST"
    ) return new Response("Not found", { status: 404 });
    if (busy || failed) {
      return new Response("Worker unavailable; start a fresh run", {
        status: 409,
      });
    }
    const expected = 8 + manifest.config.hc * manifest.config.hidden * 4;
    if (request.headers.get("content-length") !== String(expected)) {
      return new Response("Wrong boundary size", { status: 400 });
    }
    let format;
    try {
      format = responseFormat(
        request.headers.get("x-response-format") ?? "logits",
      );
    } catch {
      return new Response("Invalid response format", { status: 400 });
    }
    busy = true;
    try {
      const raw = await request.arrayBuffer();
      if (raw.byteLength !== expected) {
        return new Response("Wrong body size", { status: 400 });
      }
      const view = new DataView(raw),
        token = view.getUint32(0, true),
        position = view.getUint32(4, true);
      if (position !== stage.position) {
        return new Response("Position mismatch", { status: 409 });
      }
      const hidden = new Float32Array(raw.slice(8));
      if (!hidden.every(Number.isFinite)) {
        return new Response("Invalid boundary", { status: 400 });
      }
      const started = performance.now(),
        result = await model.run(token, hidden);
      const top = topToken(result);
      const digest = request.headers.get("x-verify-logits") === "sha256"
        ? Array.from(
          new Uint8Array(await crypto.subtle.digest("SHA-256", result)),
        ).map((x) => x.toString(16).padStart(2, "0")).join("")
        : "";
      return new Response(format === "token" ? tokenBody(top) : result.buffer, {
        headers: {
          "content-type": "application/octet-stream",
          "x-worker-seconds": String((performance.now() - started) / 1000),
          "x-token": String(top),
          "x-response-format": format,
          "x-logits-sha256": digest,
          "x-expert-cache": JSON.stringify(stage.expertCache.snapshot()),
          "x-gpu-profile": model.profile ? JSON.stringify(model.profile) : "",
          "x-gpu-peak-bytes": String(gpu.peak),
          "x-position": String(stage.position),
        },
      });
    } catch (error) {
      failed = true;
      console.error(String(error));
      return new Response("Inference failed; start a fresh run", {
        status: 500,
      });
    } finally {
      busy = false;
    }
  });
  const stop = async () => {
    await server.shutdown();
    model.close();
  };
  Deno.addSignalListener("SIGTERM", stop);
  Deno.addSignalListener("SIGINT", stop);
  await server.finished;
} else {
  const url = new URL(config.client.url);
  if (url.protocol !== "https:") throw Error("HTTPS required");
  const tokens = JSON.parse(await Deno.readTextFile(config.client.ids));
  if (
    !Array.isArray(tokens) || !tokens.length ||
    !tokens.every(Number.isSafeInteger)
  ) {
    throw Error("Expected a nonempty token ID array");
  }
  const promptTokens = tokens.length;
  const generate = config.client.generate ?? 0;
  if (
    !Number.isSafeInteger(generate) || generate < 0 || generate > 64 ||
    tokens.length + Math.max(0, generate - 1) > manifest.config.context
  ) {
    throw Error("Invalid generation length or context capacity");
  }
  const format = responseFormat(config.client.responseFormat ?? "token");
  const verify = config.client.verifyLogits === true;
  const generated: number[] = [];
  let receivedBytes = 0,
    remoteExpertCache = null,
    remotePeakBytes = 0,
    remoteProfile = null;
  const samples = [];
  let result = new Float32Array();
  const start = performance.now();
  try {
    for (const token of tokens) {
      const at = performance.now(),
        position = stage.position,
        hidden = await model.run(token),
        firstSeconds = (performance.now() - at) / 1000;
      const frame = new ArrayBuffer(8 + hidden.byteLength),
        view = new DataView(frame);
      view.setUint32(0, token, true);
      view.setUint32(4, position, true);
      new Float32Array(frame, 8).set(hidden);
      const sent = performance.now();
      const response = await fetch(url, {
        method: "POST",
        headers: {
          authorization: `Bearer ${key}`,
          "content-type": "application/octet-stream",
          "x-response-format": format,
          "x-verify-logits": verify ? "sha256" : "",
        },
        body: frame,
        signal: AbortSignal.timeout(600000),
      });
      if (!response.ok) throw Error(`Worker returned HTTP ${response.status}`);
      const raw = await response.arrayBuffer();
      if (
        response.headers.get("x-response-format") !== format ||
        Number(response.headers.get("x-position")) !== stage.position
      ) {
        throw Error("Worker response format or position mismatch");
      }
      const decoded = readResponse(
        raw,
        format,
        manifest.tensors["output.weight"].shape[0],
      );
      result = decoded.logits ?? new Float32Array();
      receivedBytes += raw.byteLength;
      remoteExpertCache = JSON.parse(
        response.headers.get("x-expert-cache") ?? "null",
      );
      remotePeakBytes = Number(response.headers.get("x-gpu-peak-bytes"));
      if (response.headers.get("x-gpu-profile")) {
        remoteProfile = JSON.parse(response.headers.get("x-gpu-profile")!);
      }
      const digest = response.headers.get("x-logits-sha256");
      if (verify && !/^[0-9a-f]{64}$/.test(digest ?? "")) {
        throw Error("Missing logit verification hash");
      }
      const workerSeconds = Number(response.headers.get("x-worker-seconds"));
      const sample = {
        position: stage.position,
        top: decoded.top,
        ...(verify ? { logitsSha256: digest } : {}),
        firstSeconds,
        secondSeconds: workerSeconds,
        roundTripSeconds: (performance.now() - sent) / 1000,
        totalSeconds: (performance.now() - at) / 1000,
      };
      samples.push(sample);
      console.log(JSON.stringify(sample));
      if (stage.position >= promptTokens) {
        if (format === "logits") {
          await Deno.writeFile(
            `${config.client.output}.step${stage.position - promptTokens}`,
            new Uint8Array(result.buffer),
          );
        }
        if (generated.length < generate) {
          generated.push(sample.top);
          if (
            generated.length < generate && sample.top !== 248046 &&
            sample.top !== 248044
          ) {
            tokens.push(sample.top);
          }
        }
      }
    }
    if (format === "logits") {
      await Deno.writeFile(config.client.output, new Uint8Array(result.buffer));
    }
    await Deno.writeTextFile(
      config.client.output + ".json",
      JSON.stringify(
        {
          adapter: model.adapter,
          kernels: config.kernels ?? "reference",
          executor: config.nativeLibrary ? "c-wgpu" : "deno-webgpu",
          profile: model.profile,
          remoteProfile,
          responseFormat: format,
          receivedBytes,
          expertCache: stage.expertCache.snapshot(),
          remoteExpertCache,
          remotePeakBytes,
          promptTokens,
          processedTokens: tokens,
          generated,
          seconds: (performance.now() - start) / 1000,
          samples,
          peakBytes: gpu.peak,
          pleBytesRead: model.ple.bytesRead,
        },
        null,
        2,
      ),
    );
  } finally {
    model.close();
  }
}
