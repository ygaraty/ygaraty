import type { openStage } from "./qwen4_native.ts";

// Optional research backend. GPU continues to run routing, the shared expert,
// attention and the output head. The graph and repacked weights survive resets.
export function cpuExperts(
  model: Awaited<ReturnType<typeof openStage>>,
  path: string,
  threads = 4,
  endLayer?: number,
) {
  const { stage, manifest } = model;
  const last = endLayer ?? stage.last;
  if (
    stage.c.hidden !== 2048 || stage.c.top_k !== 8 || stage.c.experts !== 256
  ) throw Error("Unsupported CPU expert geometry");
  const lib = Deno.dlopen(path, {
    expert_open: { parameters: ["i32"], result: "pointer" },
    expert_layer: { parameters: ["pointer"], result: "i32" },
    expert_load: {
      parameters: ["pointer", "u32", "u32", "buffer", "u64"],
      result: "i32",
    },
    expert_run: {
      parameters: ["pointer", "u32", "buffer", "buffer", "buffer", "buffer"],
      result: "i32",
    },
    expert_max_batch: { parameters: [], result: "u32", optional: true },
    expert_run_batch: { parameters: ["pointer", "u32", "u32", "buffer", "buffer", "buffer", "buffer"],
      result: "i32", optional: true },
    expert_close: { parameters: ["pointer"], result: "void" },
  });
  const api = lib.symbols, state = api.expert_open(threads);
  if (!state) {
    lib.close();
    throw Error("CPU_REPACK unavailable");
  }
  try {
    const paths = manifest.paths.map((p: string) =>
      new TextEncoder().encode(Deno.realPathSync(p) + "\0")
    );
    for (let i = stage.first; i < last; i++) {
      if (api.expert_layer(state) !== i - stage.first) {
        throw Error("CPU expert allocation failed at layer " + i);
      }
      for (const [slot, kind] of ["gate", "up", "down"].entries()) {
        const t = manifest.tensors[`blk.${i}.ffn_${kind}_exps.weight`];
        const expected = slot === 2 ? [256, 2048, 512] : [256, 512, 2048];
        if (
          t?.kind !== "Q4_K" || String(t.shape) !== String(expected) ||
          t.nbytes !== 150994944 ||
          !Number.isSafeInteger(t.offset) || t.offset < 0 || !paths[t.shard]
        ) throw Error("Invalid packed expert " + kind);
        if (
          api.expert_load(
            state,
            i - stage.first,
            slot,
            paths[t.shard],
            BigInt(t.offset),
          )
        ) throw Error("Could not repack expert " + kind);
      }
    }
  } catch (e) {
    api.expert_close(state);
    lib.close();
    throw e;
  }
  const output = new Float32Array(2048);
  const run = (
    i: number,
    x: Float32Array,
    ids: Int32Array,
    weights: Float32Array,
    destination = output,
  ) => {
    if (
      destination.length !== 2048 || x.length !== 2048 || ids.length !== 8 ||
      weights.length !== 8 ||
      api.expert_run(state, i - stage.first, x, ids, weights, destination)
    ) throw Error("CPU expert compute failed");
    return destination;
  };
  stage.cpuExperts = run;
  const runBatch = api.expert_run_batch;
  if (runBatch) {
    const outputs = new Float32Array(32 * 2048);
    const width = api.expert_max_batch?.() === 32 ? 32 : 16;
    stage.cpuExpertBatch = (layer: number, x: Float32Array, ids: Int32Array, weights: Float32Array) => {
      const count = ids.length / 8;
      if (!Number.isInteger(count) || count < 2 || count > 32 ||
          weights.length !== ids.length || x.length !== count * 2048)
        throw Error("CPU expert batch failed");
      for (let t = 0; t < count; t += width) {
        const n = Math.min(width, count - t);
        const dst = outputs.subarray(t * 2048, (t + n) * 2048);
        if (n === 1) run(layer, x.subarray(t * 2048), ids.subarray(t * 8), weights.subarray(t * 8), dst);
        else if (runBatch(state, layer - stage.first, n, x.subarray(t * 2048), ids.subarray(t * 8),
                          weights.subarray(t * 8), dst)) throw Error("CPU expert batch failed");
      }
      return outputs.subarray(0, count * 2048);
    };
  }
  return {
    run,
    close() {
      stage.cpuExperts = undefined;
      stage.cpuExpertBatch = undefined;
      api.expert_close(state);
      lib.close();
    },
  };
}
