"""Native Metal/Vulkan HTTP contributor client for transactional DiLoCo sessions.

Uses the exact same HTTP + binary YGT1 + compile-once plan template protocol as
training_client.mts, executing each H-step round in a single Metal/Vulkan
command buffer via MetalTrainingExecutor (zero Deno, zero PyTorch).
"""

from __future__ import annotations

import json
import secrets
import time
import urllib.error
import urllib.request

import numpy as np

from ygaraty.backends.native.metal_training import MetalTrainingExecutor
from ygaraty.compiler.tasks import Input, Task
from ygaraty.training import tensor_transport
from ygaraty.training.transformer import StepPlan


def _materialize_step_plan(template: dict, meta: dict, step_tensors: dict[str, np.ndarray]) -> StepPlan:
    targets = meta["targets"]
    step = meta["step"]
    tasks: list[Task] = []
    for raw in template["tasks"]:
        op = raw["op"]
        attrs = dict(raw.get("attrs", {}))
        if op in ("cross_entropy", "ce_backward"):
            attrs["targets"] = targets
            if "count" in attrs:
                ignore = attrs.get("ignore_index")
                attrs["count"] = sum(1 for x in targets if x != ignore)
        elif op in ("adam_update", "adam_step"):
            attrs["step"] = step
        inputs = [Input(inp["value"], inp.get("region")) for inp in raw["inputs"]]
        tasks.append(Task(raw["id"], op, inputs, tuple(raw["shape"]), attrs))
    constants = {
        k: np.asarray(v["data"], dtype=np.float64).reshape(v["shape"])
        for k, v in template["constants"].items()
    }
    constants.update(step_tensors)
    return StepPlan(
        tasks=tasks,
        constants=constants,
        parameters=template["parameters"],
        updates=template["updates"],
        loss=template["loss"],
        step=step,
        state_parameters=template.get("state_parameters"),
    )


def _http_call(
    url: str,
    *,
    method: str = "POST",
    token: str,
    body: bytes | None = None,
    content_type: str = "application/json",
    accept: str = "application/json",
    timeout: float = 30.0,
) -> tuple[str, bytes]:
    headers = {"Authorization": f"Bearer {token}", "Accept": accept}
    if body is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.headers.get("Content-Type", ""), resp.read()


def contribute_native(
    base_url: str,
    join_token: str,
    *,
    client_id: str | None = None,
    mixed_precision: bool = False,
    backend: str = "auto",
) -> dict:
    """Join a TrainingSession over HTTP and train until completion on Metal/Vulkan."""
    base = base_url.rstrip("/")
    cid = client_id or f"native-{secrets.token_hex(12)}"
    ex = MetalTrainingExecutor(mixed_precision=mixed_precision, backend=backend)
    plan_cache: dict[str, dict] = {}
    worker = None
    worker_token = None
    pending_frame: bytes | None = None
    rounds_completed = 0
    total_gpu_s = 0.0
    total_http_bytes = 0

    try:
        while True:
            if worker is None:
                _, raw = _http_call(
                    f"{base}/api/join",
                    token=join_token,
                    body=json.dumps({"client_id": cid}).encode(),
                )
                total_http_bytes += len(raw)
                joined = json.loads(raw)
                if "state" in joined:
                    return dict(
                        status=joined,
                        device=ex.device_name,
                        backend=ex.backend,
                        rounds=rounds_completed,
                        gpu_seconds=total_gpu_s,
                        http_bytes=total_http_bytes,
                    )
                worker = joined["worker"]
                worker_token = joined["token"]

            if pending_frame is not None:
                total_http_bytes += len(pending_frame)
                _, raw = _http_call(
                    f"{base}/api/workers/{worker}/result",
                    token=worker_token,
                    body=pending_frame,
                    content_type=tensor_transport.CONTENT_TYPE,
                )
                total_http_bytes += len(raw)
                receipt = json.loads(raw)
                if receipt.get("accepted") is not True:
                    raise RuntimeError(f"Result rejected: {receipt}")
                pending_frame = None
                rounds_completed += 1

            ctype, raw = _http_call(
                f"{base}/api/workers/{worker}/assignment",
                token=worker_token,
                body=b"{}",
                accept=f"{tensor_transport.CONTENT_TYPE}, application/json",
            )
            total_http_bytes += len(raw)
            if not ctype.startswith(tensor_transport.CONTENT_TYPE):
                status = json.loads(raw)
                if status.get("state") in ("complete", "failed"):
                    return dict(
                        status=status,
                        device=ex.device_name,
                        backend=ex.backend,
                        rounds=rounds_completed,
                        gpu_seconds=total_gpu_s,
                        http_bytes=total_http_bytes,
                    )
                time.sleep(0.05)
                continue

            meta, tensors = tensor_transport.decode(raw)
            a_meta = meta["assignment"]
            opt_meta = meta["optimizer"]
            weights = {k[2:]: v for k, v in tensors.items() if k.startswith("w/")}

            # Fetch any uncached plan template once per session.
            plans: list[StepPlan] = []
            for i, step_meta in enumerate(meta["steps"]):
                pid = step_meta["plan_id"]
                if pid not in plan_cache:
                    _, tpl_raw = _http_call(
                        f"{base}/api/workers/{worker}/plan/{pid}",
                        method="GET",
                        token=worker_token,
                    )
                    total_http_bytes += len(tpl_raw)
                    plan_cache[pid] = json.loads(tpl_raw)
                step_tensors = {
                    ckey: tensors[f"s/{i}/{ckey}"] for ckey in step_meta["constants"]
                }
                plans.append(_materialize_step_plan(plan_cache[pid], step_meta, step_tensors))

            # Build initial moments (zeros on step 0, or decoded from YGT1 frame).
            if opt_meta["moment_names"] is None:
                refs = plans[0].state_parameters or {
                    "m": {n: f"adam_m_{p}" for n, p in plans[0].parameters.items()},
                    "v": {n: f"adam_v_{p}" for n, p in plans[0].parameters.items()},
                }
                moments = {
                    kind: {n: np.zeros_like(weights[n]) for n in refs[kind]}
                    for kind in ("m", "v")
                }
            else:
                moments = {
                    kind: {n: tensors[f"{kind}/{n}"] for n in opt_meta["moment_names"][kind]}
                    for kind in ("m", "v")
                }

            t_round = time.perf_counter()
            w_after, m_after, losses, stats = ex.run_round(plans, weights, moments)
            round_s = time.perf_counter() - t_round
            total_gpu_s += stats["gpu_seconds"]

            out_tensors: dict[str, np.ndarray] = {}
            out_dtypes: dict[str, str] = {}
            grad_dtype = "f32le" if a_meta.get("wire_dtype") == "float32" else "f64le"
            for name in weights:
                out_tensors[f"g/{name}"] = weights[name] - w_after[name]
                out_dtypes[f"g/{name}"] = grad_dtype
            for kind in ("m", "v"):
                for name, arr in m_after[kind].items():
                    out_tensors[f"{kind}/{name}"] = arr

            pending_frame = tensor_transport.encode(
                dict(
                    result=dict(
                        round_id=a_meta["round_id"],
                        version=a_meta["version"],
                        worker=a_meta["worker"],
                        steps=a_meta["steps"],
                        losses=losses,
                    ),
                    optimizer=dict(step=opt_meta["step"] + a_meta["steps"]),
                    stats=dict(
                        cpu_tasks=0,
                        gpu_tasks=stats["gpu_tasks"],
                        matmul_tasks=stats["matmul_tasks"],
                        resident_rounds=1,
                        gpu_seconds=round(stats["gpu_seconds"], 6),
                        seconds=round(round_s, 6),
                        backend=ex.backend,
                        device=ex.device_name,
                    ),
                ),
                out_tensors,
                dtypes=out_dtypes,
            )
    finally:
        ex.close()
