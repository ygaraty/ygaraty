"""Describe the local compiler inputs for an available Metal stage."""
from ..webgpu._legacy.join_capabilities import matching_stages


def stage_recipe(engine, backend="metal"):
    if backend not in ("metal", "wgpu", "vulkan"):
        raise ValueError("Unknown native stage backend")
    runtime = {"wgpu": "Linux wgpu-native", "vulkan": "Linux Vulkan", "metal": "direct Metal"}[backend]
    engine.expire_contributors()
    roster = engine.contributor_roster()
    with engine.lock, roster.lock:
        occupied = {r["slot"] for r in roster.records.values() if r["state"] != "former"}
        stages = engine.stages
        if engine.state != "waiting":
            raise ValueError("Session is not accepting contributors")
        reason = f"No free compatible {runtime} stage: all stages are occupied"
        for index, stage in enumerate(stages):
            if index in occupied:
                continue
            f, m = stage["fixture"], stage["manifest"]
            caps = dict(version=1, profile="image", layers=stage["layers"], stages=len(stages),
                        capacity=f["max_positions"], chunk=f["max_tokens"])
            reasons = {}
            if index not in matching_stages(stages, caps, "spaces" if engine.storage else "local", engine.files, reasons=reasons):
                reason = reasons[index]
                continue
            if m["plan"]["family"] != "qwen35":
                reason = f"{runtime} does not support model family {m['plan']['family']}"
                continue
            if f["max_tokens"] > 64:
                reason = f"{runtime} supports chunks up to 64 tokens; the session requires {f['max_tokens']}"
                continue
            config = m["config"]
            geometry = (config["layers"], config["hidden"], config["intermediate"])
            targets = {(24, 1024, 3584): ("dense", 4096), (32, 4096, 12288): ("packed", 512),
                       (32, 2560, 9216): ("packed", 16384)}
            if geometry not in targets:
                reason = f"Unsupported {runtime} model geometry {geometry}"
                continue
            target, capacity = targets[geometry]
            if f["max_positions"] > capacity:
                reason = f"This {runtime} runtime supports {capacity} positions; the session requires {f['max_positions']}"
                continue
            if target == "dense":
                if backend != "metal":
                    reason = "Linux standalone C supports packed 9B and S5 stages; use --runtime deno-native for dense stages"
                    continue
                if len(stages) != 1:
                    reason = "The dense Metal image requires all 24 layers on one worker"
                    continue
                if any(t["kind"] not in ("F32", "BF16") for layer in m["layers"] for t in layer["tensors"].values()):
                    reason = "The dense Metal stage requires F32 or BF16 weights"
                    continue
            half = engine.selftest["f16"]
            return dict(version=1, target=target, index=index, stages=len(stages),
                        stage=dict(manifest=m, layers=stage["layers"], fixture={k: f[k] for k in
                                   ("max_positions", "max_tokens", "kv", "wire")}),
                        files={n: dict(length=engine.files[n][2], sha256=engine.hashes[n]) for n in stage["names"]},
                        cases=engine.selftest["cases"], f16=half, half_bytes=len(engine.test_files[half]))
    raise ValueError(reason)
