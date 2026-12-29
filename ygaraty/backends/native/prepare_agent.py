"""Compile a trusted bundle into a portable C agent image on the preparation host."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from ygaraty.compiler import packed_matvec as kernels, packed_metal, packed_stage
from ygaraty.backends.webgpu.distribution import compile_distribution


def main(argv=None, *, assigned=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generic-query", action="store_true", help="Use generic single-token attention Q projection")
    parser.add_argument("--attention-group", action="store_true",
                        help="Compile the pruned 9B decode key/value and attention output projections")
    parser.add_argument("--prefill-gate-up", action="store_true",
                        help="Fuse multi-token Q4_0 MLP gate, up and SwiGLU in the pruned 9B C image")
    parser.add_argument("--prefill-down", action="store_true",
                        help="Compile the batched Q4_0 MLP down projection and residual add")
    parser.add_argument("--stage", type=int, default=0, help="Zero-based assignment in the prepared bundle")
    parser.add_argument("--target", choices=("wgpu", "metal", "vulkan"), default="wgpu")
    parser.add_argument("--metal-decode-down", action="store_true",
                        help="Lower the pruned 9B single-token MLP down projection to SIMD Metal")
    parser.add_argument("--metal-decode-gate-up", action="store_true",
                        help="Lower the pruned 9B single-token fused gate/up and SwiGLU to SIMD Metal")
    parser.add_argument("--metal-decode-delta", action="store_true",
                        help="Lower the four pruned 9B shared-input DeltaNet projections to SIMD Metal")
    parser.add_argument("--metal-decode-delta-out", action="store_true",
                        help="Lower the pruned 9B single-token DeltaNet output projection and residual add to SIMD Metal")
    parser.add_argument("--metal-s5-decode-head", action="store_true",
                        help="Compile the S5-nano single-token Q6_K vocabulary head to SIMD Metal")
    parser.add_argument("--metal-s5-decode-down", action="store_true",
                        help="Compile S5-nano one-token MLP down projections with a residual add")
    parser.add_argument("--metal-s5-decode-gate-up", action="store_true",
                        help="Fuse S5-nano single-token Q4_K gate/up projections and SwiGLU")
    args = parser.parse_args(argv)
    data = json.loads(args.bundle.read_text())
    stages = data["stages"]
    if not 0 <= args.stage < len(stages):
        parser.error(f"Stage {args.stage} is outside this bundle")
    s5_kernels = args.metal_s5_decode_head or args.metal_s5_decode_down or args.metal_s5_decode_gate_up
    if s5_kernels and (args.target != "metal" or
                                      stages[args.stage]["manifest"]["config"]["hidden"] != 2560):
        parser.error("S5 decode kernels require an S5-nano Metal stage")
    selections = []
    if args.metal_decode_down:
        selections.append(("down", "q4DownShader", kernels.render_q4_0_down()))
    if args.metal_decode_gate_up:
        selections.append(("gate-up", "q4GateUpShader", kernels.render_q4_0_gate_up()))
    if args.metal_decode_delta:
        selections.append(("delta", "q4DeltaShader", kernels.render_q4_0_delta()))
    if args.metal_decode_delta_out:
        selections.append(("delta-out", "q4DeltaOutShader", kernels.render_q4_0_residual(4096)))
    if selections and (args.target != "metal" or stages[args.stage]["manifest"]["config"]["layers"] != 32):
        parser.error("Native decode projections require the packed 9B Metal target")
    if args.target == "metal" and stages[args.stage]["manifest"]["config"]["layers"] == 24:
        if args.stage or args.generic_query or args.attention_group or args.prefill_gate_up or args.prefill_down:
            parser.error("Metal 0.8B expects one complete stage and its built-in kernel selection")
        from .legacy.metal_image import prepare
        args.output.write_text(json.dumps(prepare(args.bundle)))
        return
    # Match the coordinator when an older public bundle contains a legacy plan.
    if not assigned:
        compile_distribution(stages)
    shaders = kernels.pruned_qwen_kernels(stages[args.stage]["manifest"], attention_group=args.attention_group,
                                         prefill_gate_up=args.prefill_gate_up, prefill_down=args.prefill_down)
    if args.metal_s5_decode_head:
        if not stages[args.stage]["manifest"].get("head"):
            parser.error("S5 vocabulary projection requires an assigned head")
        shaders["s5_q6_head"] = "s5_q6_head"
    if args.metal_s5_decode_down:
        for layer in stages[args.stage]["manifest"]["layers"]:
            kind = layer["tensors"]["ffn_down.weight"]["kind"]
            entry = "s5_down_" + kind.lower()
            shaders[entry] = entry
    if args.metal_s5_decode_gate_up:
        if any(layer["tensors"][role]["kind"] != "Q4_K"
               for layer in stages[args.stage]["manifest"]["layers"]
               for role in ("ffn_gate.weight", "ffn_up.weight")):
            parser.error("S5 fused gate/up requires two Q4_K projections")
        shaders["s5_q4_gate_up"] = "s5_q4_gate_up"
    if args.generic_query:
        shaders.pop("q4QueryShader", None)
    recorder = Path(__file__).with_name("agent") / "compile.mjs"
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        image = Path(directory) / "stage.json"
        if packed_stage.supports(stages[args.stage], len(stages)):
            fixture = args.bundle.parent / data["test_files"][data["selftest"]["f16"]]
            stage = packed_stage.compile_stage(data, stages[args.stage]["manifest"], shaders, fixture.stat().st_size, args.stage)
            if args.target == "vulkan":
                from ygaraty.compiler.vulkan_library import link
                link(stage)
            if args.target == "metal":
                overrides = {}
                for name, field, source in selections:
                    if shaders.get(field) != source or source not in stage["shaders"]:
                        parser.error(f"The stage did not select the supported Q4_0 decode {name} kernel")
                    overrides[source] = name
                packed_metal.link(stage, overrides)
            image.write_text(json.dumps(stage, sort_keys=args.target != "wgpu", separators=(",", ":"), ensure_ascii=False))
        elif args.target != "wgpu":
            parser.error(f"Unsupported packed {args.target} assignment or tensor layout")
        else:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps(stages[args.stage]["manifest"]))
            subprocess.run(["node", recorder, args.bundle, image, str(args.stage), manifest],
                           input=json.dumps(shaders), text=True, check=True)
        image.replace(args.output)


if __name__ == "__main__":
    main()
