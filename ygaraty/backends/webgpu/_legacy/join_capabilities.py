"""Match advertised inference capabilities before reserving a contributor slot."""
from ..memory import qwen_geometry


def matching_stages(stages, capabilities, delivery, files, *, reasons=None):
    if not isinstance(capabilities, dict) or type(capabilities.get("version")) is not int or capabilities["version"] != 1:
        raise ValueError("Unsupported join capabilities version")
    profile = capabilities.get("profile")
    if profile == "image":
        layers = capabilities.get("layers")
        if (not isinstance(layers, list) or len(layers) != 2 or any(type(n) is not int for n in layers)
                or not 0 <= layers[0] < layers[1]):
            raise ValueError("Invalid image layer range")
        for key in ("stages", "capacity", "chunk"):
            if type(capabilities.get(key)) is not int or capabilities[key] < 1:
                raise ValueError("Invalid image " + key)
        def mismatch(stage):
            f = stage["fixture"]
            if stage["layers"] != layers:
                return f"This image covers layers {layers}; this stage requires {stage['layers']}"
            if len(stages) != capabilities["stages"]:
                return f"This image supports {capabilities['stages']} stages; the session requires {len(stages)}"
            if f["max_positions"] != capabilities["capacity"]:
                return f"This image supports {capabilities['capacity']} positions; the session requires {f['max_positions']}"
            if f["max_tokens"] != capabilities["chunk"]:
                return f"This image uses a {capabilities['chunk']}-token chunk; the session requires {f['max_tokens']}"
            if delivery != "local" and not (
                    capabilities.get("metal_tape") is True or capabilities.get("native_tape") is True):
                return "This image requires coordinator-hosted weights"
            if f["route"] == "webrtc":
                if len(stages) > 1 and capabilities.get("webrtc") is not True:
                    return "This image requires libdatachannel for WebRTC routing"
            elif f["route"] != "relay":
                return "This image requires coordinator relay routing"
            if f["conversations"] != 1:
                return f"This image supports one chat slot; the session requires {f['conversations']}"
            if f["kv"] != "f16" and not (stage["manifest"]["plan"]["family"] == "inkling2" and f["kv"] == "f32"):
                return "This image requires an FP16 KV cache"
            if len(stages) > 1 and f["wire"] != "f32":
                return "Split images require FP32 activations between stages"
            for option in ("batch", "digests"):
                if f.get(option):
                    return f"This image cannot run the session option {option}"
            if f.get("draft") and capabilities.get("draft") is not True:
                return "This image cannot run the session option draft"
    elif profile == "webgpu":
        families = capabilities.get("families")
        if not isinstance(families, dict) or any(type(n) is not int or n < 1 for n in families.values()):
            raise ValueError("Invalid WebGPU family slot limits")
        for key in ("routes", "wire", "kv", "delivery", "plans", "contracts", "ops"):
            values = capabilities.get(key)
            elem = int if key in {"plans", "contracts"} else str
            if not isinstance(values, list) or any(type(x) is not elem for x in values):
                raise ValueError("Invalid WebGPU capability " + key)
        if type(capabilities.get("buffer_bytes")) is not int or capabilities["buffer_bytes"] < 1:
            raise ValueError("Invalid WebGPU buffer limit")
        def mismatch(stage):
            m, f = stage["manifest"], stage["fixture"]
            plan = m["plan"]
            family = plan["family"]
            if family not in families:
                return f"The worker does not support model family {family}"
            for capability, required in (("plans", plan["version"]), ("routes", f["route"]),
                                         ("kv", f["kv"]), ("wire", f.get("wire", "f16")), ("delivery", delivery)):
                if required not in capabilities[capability]:
                    return f"The worker does not support the required {capability} setting {required}"
            if f["conversations"] > families[family]:
                return f"The worker supports {families[family]} chat slots; the session requires {f['conversations']}"
            if "contract_version" in plan and plan["contract_version"] not in capabilities["contracts"]:
                return f"The worker does not support contract version {plan['contract_version']}"
            missing = set(plan.get("required_ops", ())).difference(capabilities["ops"])
            if missing:
                return f"The worker lacks the required operation {min(missing)}"
            if family == "qwen35":
                largest = max((files[n][2] for n in stage["names"]), default=0)
                if largest > capabilities["buffer_bytes"]:
                    return f"The worker supports {capabilities['buffer_bytes']}-byte buffers; a weight piece requires {largest}"
            # A worker binds each attention layer's K and V as separate contiguous buffers.
            kv_width = 0
            if plan["family"] == "qwen35" and any(layer["type"] == "full" for layer in m["layers"]):
                c = m.get("config", {})
                kv_width = qwen_geometry(c)["kv"]
            elif plan["family"] in {"dense", "kolibri1", "qwen3moe"}:
                c = m["config"]
                kv_width = c["kv_heads"] * c["head_dim"]
            size = f["max_positions"] * kv_width * (2 if f["kv"] == "f16" else 4)
            if size > capabilities["buffer_bytes"]:
                return f"The worker supports {capabilities['buffer_bytes']}-byte buffers; the KV cache requires {size}"
    else:
        raise ValueError("Unknown join capability profile")
    eligible = set()
    for i, stage in enumerate(stages):
        if stage["fixture"].get("metal_tape_only") and (
                profile != "image" or capabilities.get("metal_tape") is not True):
            reason = "This context window requires one native Metal Tape contributor"
        else:
            reason = mismatch(stage)
        if reason is None:
            eligible.add(i)
        elif reasons is not None:
            reasons[i] = reason
    return eligible
