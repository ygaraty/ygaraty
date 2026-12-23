"""Benchmark Alpa-style intra/inter-op + Hybrid Islands planner on real cluster topologies."""

import json

from ygaraty.compiler.training_planner import (
    GIB,
    DeviceMesh,
    TrainingModelSpec,
    plan_hybrid_islands,
    plan_inter_op_dp,
)


def summarize_hybrid(h):
    p = h.island_plan
    return dict(
        strategy=h.strategy,
        islands=h.num_islands,
        H=h.local_steps_h,
        stages=[
            dict(
                mesh=s.mesh_name,
                layers=f"{s.first_layer}..{s.last_layer}",
                tp=s.intra.tp,
                dp=s.intra.dp,
                zero=s.intra.zero_stage,
                ckpt=s.intra.checkpointing,
                vram_gb=round(s.intra.peak_vram_bytes / GIB, 2),
            )
            for s in p.stages
        ],
        microbatches=f"{p.num_microbatches}x{p.microbatch_size}",
        bubble_pct=round(p.bubble_fraction * 100, 1),
        outer_sync_s=round(h.outer_sync_s, 2),
        tokens_per_sec=round(h.tokens_per_sec, 1),
        comm_eff_pct=round(h.comm_efficiency * 100, 1),
    )


def main():
    # Scenario A: 125M Transformer across 2 WAN-separated 4x RTX 3060 hosts (100 Mbps WAN)
    gpt_125m = TrainingModelSpec(
        name="125M-Transformer",
        num_layers=12,
        hidden=768,
        ffn_hidden=3072,
        heads=12,
        vocab=32000,
        seq_len=512,
        global_batch=64,
        mixed_precision=True,
        optimizer="muon",
    )
    host_4x3060 = [
        DeviceMesh("4xRTX3060", num_devices=4, vram_bytes=12 * GIB, tflops=15.0, intra_bw_gb_s=16.0)
    ]
    scen_a = [
        summarize_hybrid(h)
        for h in plan_hybrid_islands(
            gpt_125m, host_4x3060, num_islands=2, local_steps_h=32, wan_bw_mbps=100.0
        )
    ]

    # Scenario B: 1.3B Transformer on heterogeneous home/LAN cluster (10 Gbps LAN)
    llm_1b = TrainingModelSpec(
        name="1.3B-Transformer",
        num_layers=24,
        hidden=2048,
        ffn_hidden=5504,
        heads=16,
        kv_heads=8,
        vocab=32000,
        seq_len=1024,
        global_batch=32,
        mixed_precision=True,
        optimizer="muon",
    )
    hetero_lan = [
        DeviceMesh("RTX4090-24G", num_devices=1, vram_bytes=24 * GIB, tflops=65.0),
        DeviceMesh("RTX3060-12G-A", num_devices=1, vram_bytes=12 * GIB, tflops=15.0),
        DeviceMesh("RTX3060-12G-B", num_devices=1, vram_bytes=12 * GIB, tflops=15.0),
        DeviceMesh("AppleM4-24G", num_devices=1, vram_bytes=24 * GIB, tflops=12.0),
    ]
    p_b = plan_inter_op_dp(llm_1b, hetero_lan, inter_stage_bw_gb_s=1.25, inter_stage_rtt_ms=0.5)
    scen_b = (
        dict(
            model=llm_1b.name,
            params_m=round(llm_1b.total_params / 1e6, 1),
            stages=[
                dict(
                    mesh=s.mesh_name,
                    layers=f"{s.first_layer}..{s.last_layer}",
                    ckpt=s.intra.checkpointing,
                    vram_gb=round(s.intra.peak_vram_bytes / GIB, 2),
                )
                for s in p_b.stages
            ],
            microbatches=f"{p_b.num_microbatches}x{p_b.microbatch_size}",
            bubble_pct=round(p_b.bubble_fraction * 100, 1),
            step_time_s=round(p_b.step_time_s, 3),
            tokens_per_sec=round(p_b.tokens_per_sec, 1),
        )
        if p_b
        else None
    )

    # Scenario C: 7B Transformer across 4 WAN islands of 4x 24GB GPUs each (100 Mbps WAN)
    llm_7b = TrainingModelSpec(
        name="7B-Transformer",
        num_layers=32,
        hidden=4096,
        ffn_hidden=11008,
        heads=32,
        kv_heads=8,
        vocab=32000,
        seq_len=1024,
        global_batch=64,
        mixed_precision=True,
        optimizer="muon",
    )
    island_4x24g = [
        DeviceMesh("2x24G-Stage0", num_devices=2, vram_bytes=24 * GIB, tflops=65.0, intra_bw_gb_s=32.0),
        DeviceMesh("2x24G-Stage1", num_devices=2, vram_bytes=24 * GIB, tflops=65.0, intra_bw_gb_s=32.0),
    ]
    scen_c = [
        summarize_hybrid(h)
        for h in plan_hybrid_islands(
            llm_7b,
            island_4x24g,
            num_islands=4,
            local_steps_h=64,
            inter_stage_bw_gb_s=16.0,
            wan_bw_mbps=100.0,
        )
    ]

    print(
        json.dumps(
            dict(
                scenario_a_125m_wan_islands=scen_a,
                scenario_b_1b_hetero_lan=scen_b,
                scenario_c_7b_4_wan_islands=scen_c,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
