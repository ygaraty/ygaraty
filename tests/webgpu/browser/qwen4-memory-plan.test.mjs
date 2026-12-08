import assert from "node:assert/strict";
import test from "node:test";
import { planQwen4Memory } from "../../../ygaraty/backends/webgpu/browser/qwen4_memory_plan.mjs";

const MiB = 1024 * 1024;
const GiB = 1024 * MiB;

function fakeManifest(layerMoeMiB) {
  const layers = layerMoeMiB.length;
  const tensors = {
    "token_embd.weight": { nbytes: 300 * MiB },
    "output.weight": { nbytes: 300 * MiB },
    "output_norm.weight": { nbytes: 8192 },
  };
  for (let i = 0; i < layers; i++) {
    const p = `blk.${i}.`;
    tensors[p + "attn_qkv.weight"] = { nbytes: 32 * MiB };
    const each = Math.floor((layerMoeMiB[i] * MiB) / 3);
    tensors[p + "ffn_gate_exps.weight"] = { nbytes: each };
    tensors[p + "ffn_up_exps.weight"] = { nbytes: each };
    tensors[p + "ffn_down_exps.weight"] = { nbytes: layerMoeMiB[i] * MiB - 2 * each };
  }
  return {
    config: {
      layers,
      kv_heads: 2,
      head_dim: 256,
      kh: 16,
      vh: 32,
      dh: 128,
      kernel: 4,
      context: 32768,
      recurrent: Array.from({ length: layers }, (_, i) => (i + 1) % 4 !== 0),
    },
    tensors,
  };
}

test("memory planner prioritizes trunk -> experts -> extra KV slots", () => {
  // 40 layers matching real IQ2_S: 37 layers at 233 MiB (~8.42 GiB) and 3 heavy layers (20, 33, 39) at 330 MiB
  const sizes = Array.from({ length: 40 }, (_, i) => (i === 20 || i === 33 || i === 39 ? 330 : 233));
  const m = fakeManifest(sizes);

  const plan = planQwen4Memory(m, 0, 40, {
    totalGpuBudgetBytes: 12 * GiB,
    maxMoeBytes: 8.65 * GiB,
    drafterBytes: 350 * MiB,
    requestedSlots: 8,
    contiguousSuffix: false,
  });

  // Trunk + 1st KV + drafter protected first; 37 smallest MoE layers fit under 8.65 GiB
  assert.equal(plan.moeLayers.length, 37);
  assert.ok(!plan.moeLayers.includes(20));
  assert.ok(!plan.moeLayers.includes(33));
  assert.ok(!plan.moeLayers.includes(39));
  // Extra KV slots must be bounded by remaining headroom rather than evicting experts
  assert.ok(plan.plannedSlots >= 1 && plan.plannedSlots < 8);
  assert.equal(plan.extraKvTruncated, true);
});

test("memory planner packs contiguous suffix when CPU experts are enabled", () => {
  const sizes = Array.from({ length: 16 }, () => 430);
  const m = fakeManifest(sizes);
  const plan = planQwen4Memory(m, 0, 16, {
    totalGpuBudgetBytes: 6.2 * GiB,
    maxMoeBytes: 4.4 * GiB,
    requestedSlots: 4,
    contiguousSuffix: true,
  });

  assert.equal(plan.moeLayers.length, 10);
  assert.equal(plan.gpuFirst, 6);
  assert.deepEqual(plan.moeLayers, [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
});
