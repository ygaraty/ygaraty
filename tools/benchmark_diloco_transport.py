"""Benchmark DiLoCo transport (JSON vs YGT1 binary + compile-once plans).

Measures:
1. ConvNet DiLoCo (matching 450b147): per-round coordinator prep time and
   payload bytes for legacy JSON vs binary YGT1 + compile-once plan caching.
2. Real Transformer DiLoCo (1M / 10M / 30M parameters): wire payload sizes,
   serialization/deserialization latency (JSON vs YGT1 f64le vs YGT1 f32le),
   and compute-to-communication ratios across local-step counts H.
"""

import argparse
import json
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from ygaraty.models.transformer_translation import parameter_specs
from ygaraty.training import tensor_transport
from ygaraty.training.convnet_webgpu import ConvBatch, ConvNetRecipe
from ygaraty.training.coordinator import describe_tensors
from ygaraty.training.datasets import ImageDataset
from ygaraty.training.session import TrainingConfig, TrainingSession


@dataclass(frozen=True)
class TransformerTier:
    name: str
    vocab: int
    embedding: int
    hidden: int
    layers: int
    heads: int
    max_length: int
    seq_len: int
    batch_size: int


TIERS = (
    TransformerTier("1.4M-tiny", 2048, 128, 512, 4, 4, 128, 64, 8),
    TransformerTier("11M-small", 4096, 256, 1024, 6, 8, 256, 128, 8),
    TransformerTier("30.3M-paper", 8192, 384, 1536, 6, 6, 256, 128, 16),
    TransformerTier("85M-medium", 16384, 512, 2048, 12, 8, 512, 256, 16),
)


def bench_convnet_session(rounds=10, local_steps=8, batch_size=16, num_workers=4):
    rng = np.random.default_rng(2026)
    total = max(256, num_workers * rounds * local_steps * batch_size)
    dataset = ImageDataset(
        "synthetic-fashion-shape",
        rng.integers(0, 256, (total, 1, 28, 28), dtype=np.uint8),
        rng.integers(0, 10, (total,), dtype=np.uint8),
        rng.integers(0, 256, (64, 1, 28, 28), dtype=np.uint8),
        rng.integers(0, 10, (64,), dtype=np.uint8),
    )
    cfg = TrainingConfig(
        num_workers=num_workers,
        rounds=rounds,
        local_steps=local_steps,
        batch_size=batch_size,
        channels=(8, 16, 16),
        optimizer="muon",
        eval_examples=16,
        precision="float64",
    )
    with tempfile.TemporaryDirectory() as d_json, tempfile.TemporaryDirectory() as d_bin:
        s_json = TrainingSession(cfg, dataset, d_json)
        s_bin = TrainingSession(cfg, dataset, d_bin)
        c_json = [
            s_json.join(s_json.join_token, f"json-worker-{i:016}")
            for i in range(num_workers)
        ]
        c_bin = [
            s_bin.join(s_bin.join_token, f"bin-worker-{i:016}")
            for i in range(num_workers)
        ]

        # Measure legacy JSON assignment encoding (including uncached compile).
        json_bytes = 0
        t0 = time.perf_counter()
        for r in range(rounds):
            s_json.bundles.clear()
            s_json.encoded_bundles.clear()
            for c in c_json:
                raw = s_json.assignment_bytes(
                    c["worker"], c["token"], wait_seconds=0
                )
                json_bytes += len(raw)
        json_s = time.perf_counter() - t0

        # Measure binary YGT1 assignment encoding + one-time plan template fetch.
        bin_bytes = 0
        plan_bytes = 0
        seen_plans = set()
        t0 = time.perf_counter()
        for r in range(rounds):
            s_bin.encoded_binary_bundles.clear()
            for c in c_bin:
                _, raw = s_bin.assignment_frame(
                    c["worker"], c["token"], wait_seconds=0
                )
                bin_bytes += len(raw)
                if r == 0:
                    meta, _ = tensor_transport.decode(raw)
                    for step_meta in meta["steps"]:
                        pid = step_meta["plan_id"]
                        if pid not in seen_plans:
                            seen_plans.add(pid)
                            plan_bytes += len(
                                s_bin.plan_template_bytes(
                                    c["worker"], c["token"], pid
                                )
                            )
        bin_s = time.perf_counter() - t0

    return dict(
        rounds=rounds,
        num_workers=num_workers,
        local_steps=local_steps,
        batch_size=batch_size,
        json_prep_s=round(json_s, 4),
        binary_prep_s=round(bin_s, 4),
        prep_speedup=round(json_s / max(bin_s, 1e-9), 2),
        json_mb=round(json_bytes / (1024 * 1024), 3),
        binary_mb=round((bin_bytes + plan_bytes * num_workers) / (1024 * 1024), 3),
        plan_template_kb=round(plan_bytes / 1024, 1),
        wire_reduction=round(
            json_bytes / max(bin_bytes + plan_bytes * num_workers, 1), 2
        ),
    )


def bench_transformer_tiers(skip_large_json=False):
    results = []
    rng = np.random.default_rng(7)
    for tier in TIERS:
        cfg = dict(
            vocab=tier.vocab,
            embedding=tier.embedding,
            hidden=tier.hidden,
            layers=tier.layers,
            heads=tier.heads,
            max_length=tier.max_length,
        )
        specs = parameter_specs(cfg)
        param_count = sum(s["shape"][0] * s["shape"][1] for s in specs.values())
        weights = {
            name: rng.standard_normal(s["shape"], dtype=np.float64) * 0.02
            for name, s in specs.items()
        }
        # Only benchmark JSON on <= 15M params unless requested (30M+ JSON is >500MB).
        if not skip_large_json and param_count <= 15_000_000:
            t0 = time.perf_counter()
            raw_json = json.dumps(
                describe_tensors(weights),
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
            json_enc_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            _ = json.loads(raw_json)
            json_dec_s = time.perf_counter() - t0
            json_mb = len(raw_json) / (1024 * 1024)
        else:
            # Conservative estimate (~19 bytes/float64 in compact JSON).
            json_enc_s = None
            json_dec_s = None
            json_mb = (param_count * 19) / (1024 * 1024)

        # YGT1 f32le pseudo-gradient upload (exp 057: lossless upload-only float32).
        dtypes_f32 = {k: "f32le" for k in weights}
        # Note: YGT1 MAX_FRAME is 64 MiB; chunk large models across frames if needed.
        max_elems_f32 = (tensor_transport.MAX_FRAME - 1024 * 1024) // 4
        t0 = time.perf_counter()
        chunks, cur, cur_elems = [], {}, 0
        for name, arr in weights.items():
            if cur and cur_elems + arr.size > max_elems_f32:
                chunks.append(cur)
                cur, cur_elems = {}, 0
            cur[name] = arr
            cur_elems += arr.size
        if cur:
            chunks.append(cur)
        frames_f32 = [
            tensor_transport.encode(
                {"tier": tier.name, "chunk": i},
                chunk,
                dtypes={k: "f32le" for k in chunk},
            )
            for i, chunk in enumerate(chunks)
        ]
        f32_enc_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        for frame in frames_f32:
            tensor_transport.decode(frame)
        f32_dec_s = time.perf_counter() - t0
        f32_mb = sum(len(f) for f in frames_f32) / (1024 * 1024)

        # Compute-to-comm estimate: ~6 * N * tokens FLOPs per local step.
        tokens_per_step = tier.batch_size * tier.seq_len
        flops_per_step = 6 * param_count * tokens_per_step
        # 10 TFLOP/s effective GPU (e.g. RTX 3060 / M1-M4 class) vs 100 Mbps WAN.
        step_compute_s_10tflops = flops_per_step / 10e12
        # Upload f32 pseudo-grad + download f32/f64 weights (~2x f32_mb round-trip).
        wan_100mbps_s = (f32_mb * 2 * 8) / 100.0
        lan_1gbps_s = (f32_mb * 2 * 8) / 1000.0

        results.append(
            dict(
                tier=tier.name,
                params_m=round(param_count / 1e6, 2),
                json_mb=round(json_mb, 2),
                json_enc_s=None if json_enc_s is None else round(json_enc_s, 3),
                json_dec_s=None if json_dec_s is None else round(json_dec_s, 3),
                ygt1_f32_mb=round(f32_mb, 2),
                ygt1_f32_enc_s=round(f32_enc_s, 3),
                ygt1_f32_dec_s=round(f32_dec_s, 3),
                frames=len(frames_f32),
                step_compute_ms_10tf=round(step_compute_s_10tflops * 1000, 2),
                wan_100mbps_sync_s=round(wan_100mbps_s, 2),
                lan_1gbps_sync_s=round(lan_1gbps_s, 2),
                h_for_80pct_eff_wan=int(
                    np.ceil((4 * wan_100mbps_s) / max(step_compute_s_10tflops, 1e-9))
                ),
                h_for_80pct_eff_lan=int(
                    np.ceil((4 * lan_1gbps_s) / max(step_compute_s_10tflops, 1e-9))
                ),
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--skip-large-json", action="store_true")
    args = parser.parse_args()
    report = dict(
        convnet_session=bench_convnet_session(rounds=args.rounds),
        transformer_tiers=bench_transformer_tiers(
            skip_large_json=args.skip_large_json
        ),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
