"""Native Metal/Vulkan HTTP contributor client for transactional DiLoCo sessions.

Uses the exact same HTTP + binary YGT1 + compile-once plan template protocol as
training_client.mts, executing each H-step round in a single Metal/Vulkan
command buffer via MetalTrainingExecutor (zero Deno, zero PyTorch).
"""

from __future__ import annotations

import http.client
import json
import secrets
import time
import urllib.parse

import numpy as np

from ygaraty.backends.native.training.executor import open_training_executor
from ygaraty.compiler.tasks import Input, Task
from ygaraty.training import tensor_transport
from ygaraty.training.transformer import StepPlan


def _materialize_step_plan(template: dict, meta: dict, step_tensors: dict[str, np.ndarray]) -> StepPlan:
    targets = meta.get("targets", [])
    named_targets = meta.get("named_targets") or {}
    named_ids = meta.get("named_ids") or {}
    step = meta["step"]
    tasks: list[Task] = []
    for raw in template["tasks"]:
        op = raw["op"]
        attrs = dict(raw.get("attrs", {}))
        if op in ("cross_entropy", "ce_backward"):
            tname = attrs.get("target_name")
            tvals = named_targets[tname] if (tname and tname in named_targets) else targets
            attrs["targets"] = tvals
            if "count" in attrs:
                ignore = attrs.get("ignore_index")
                attrs["count"] = max(1, sum(1 for x in tvals if x != ignore))
        elif named_ids and ("ids" in attrs or "src_ids" in attrs):
            iname = attrs.get("input_name")
            if iname and iname in named_ids:
                if "ids" in attrs:
                    attrs["ids"] = named_ids[iname]
                if "src_ids" in attrs:
                    attrs["src_ids"] = named_ids[iname]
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


class _RetryingHttpClient:
    """Short-lived HTTP/1.1 client with automatic retries on transient drops.

    Uses `Connection: close` per request for Wi-Fi / LAN resilience.
    """

    def __init__(self, base_url: str, timeout: float = 5.0):
        parsed = urllib.parse.urlparse(base_url)
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.timeout = timeout
        self.conn: http.client.HTTPConnection | None = None

    def _open_conn(self) -> http.client.HTTPConnection:
        self.close()
        if self.scheme == "https":
            self.conn = http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout
            )
        else:
            self.conn = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout
            )
        return self.conn

    def request(
        self,
        path: str,
        *,
        method: str = "POST",
        token: str,
        body: bytes | None = None,
        content_type: str = "application/json",
        accept: str = "application/json",
    ) -> tuple[int, str, bytes]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": accept,
            "Connection": "close",
        }
        if body is not None:
            headers["Content-Type"] = content_type
        last_err: Exception | None = None
        for attempt in range(8):
            try:
                conn = self._open_conn()
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                status, ctype = resp.status, resp.getheader("Content-Type", "")
                self.close()
                return status, ctype, data
            except (OSError, http.client.HTTPException) as exc:
                last_err = exc
                self.close()
                time.sleep(0.1 * (attempt + 1))
        raise ConnectionError(f"HTTP {method} {path} failed: {last_err}")

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
            self.conn = None


_KeepAliveClient = _RetryingHttpClient


def contribute_native(
    base_url: str,
    join_token: str,
    *,
    client_id: str | None = None,
    mixed_precision: bool = False,
    backend: str = "auto",
) -> dict:
    """Join a TrainingSession over HTTP and train until completion on Metal/Vulkan."""
    cid = client_id or f"native-{secrets.token_hex(12)}"
    ex = open_training_executor(backend=backend, mixed_precision=mixed_precision)
    http_client = _RetryingHttpClient(base_url, timeout=5.0)
    plan_cache: dict[str, dict] = {}
    worker = None
    worker_token = None
    pending_frame: tuple[str, bytes] | None = None
    rounds_completed = 0
    total_gpu_s = 0.0
    total_http_bytes = 0

    try:
        while True:
            if worker is None:
                status_code, _, raw = http_client.request(
                    "/api/join",
                    token=join_token,
                    body=json.dumps({"client_id": cid}).encode(),
                )
                total_http_bytes += len(raw)
                if status_code >= 400:
                    raise RuntimeError(f"Join failed ({status_code}): {raw.decode(errors='replace')}")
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
                pending_ctype, pending_bytes = pending_frame
                total_http_bytes += len(pending_bytes)
                status_code, _, raw = http_client.request(
                    f"/api/workers/{worker}/result",
                    token=worker_token,
                    body=pending_bytes,
                    content_type=pending_ctype,
                )
                total_http_bytes += len(raw)
                if status_code == 401:
                    worker = None
                    pending_frame = None
                    continue
                if status_code == 409:
                    import sys
                    print(f"[native_client {worker}] 409 on result: {raw.decode(errors='replace')}", file=sys.stderr, flush=True)
                    pending_frame = None
                    continue
                if status_code >= 400:
                    raise RuntimeError(f"Result failed ({status_code}): {raw.decode(errors='replace')}")
                receipt = json.loads(raw)
                if receipt.get("accepted") is not True:
                    raise RuntimeError(f"Result rejected: {receipt}")
                pending_frame = None
                rounds_completed += 1

            status_code, ctype, raw = http_client.request(
                f"/api/workers/{worker}/assignment?wait=2",
                token=worker_token,
                body=b"{}",
                accept=(
                    f"{tensor_transport.CONTENT_TYPE}, "
                    f"{tensor_transport.CONTENT_TYPE_STREAM}, application/json"
                ),
            )
            total_http_bytes += len(raw)
            if status_code == 401:
                worker = None
                pending_frame = None
                continue
            if status_code >= 400:
                import sys
                print(f"[native_client {worker}] {status_code} on assignment: {raw.decode(errors='replace')}", file=sys.stderr, flush=True)
                time.sleep(0.2)
                continue
            if not (
                ctype.startswith(tensor_transport.CONTENT_TYPE)
                or ctype.startswith(tensor_transport.CONTENT_TYPE_STREAM)
            ):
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

            meta, tensors = tensor_transport.decode_http(ctype, raw)
            a_meta = meta["assignment"]
            opt_meta = meta["optimizer"]
            weights = {k[2:]: v for k, v in tensors.items() if k.startswith("w/")}

            # Fetch any uncached plan template once per session.
            plans: list[StepPlan] = []
            for i, step_meta in enumerate(meta["steps"]):
                pid = step_meta["plan_id"]
                if pid not in plan_cache:
                    st_code, _, tpl_raw = http_client.request(
                        f"/api/workers/{worker}/plan/{pid}",
                        method="GET",
                        token=worker_token,
                    )
                    if st_code >= 400:
                        raise RuntimeError(f"Plan fetch failed ({st_code})")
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

            pending_frame = tensor_transport.encode_http(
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
                        cpu_tasks=stats.get("cpu_tasks", 0),
                        gpu_tasks=stats["gpu_tasks"],
                        matmul_tasks=stats["matmul_tasks"],
                        resident_rounds=1 if ex.backend != "cpu" else 0,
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
        http_client.close()
        ex.close()


def main():
    import argparse

    p = argparse.ArgumentParser(description="Native Metal/Vulkan YGT1 DiLoCo contributor")
    p.add_argument("--url", required=True)
    p.add_argument("--token", required=True)
    p.add_argument("--client-id", default=None)
    p.add_argument(
        "--backend", choices=("auto", "metal", "vulkan", "hip", "cpu"), default="auto"
    )
    p.add_argument("--mixed-precision", action="store_true")
    args = p.parse_args()
    rep = contribute_native(
        args.url,
        args.token,
        client_id=args.client_id,
        mixed_precision=args.mixed_precision,
        backend=args.backend,
    )
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
