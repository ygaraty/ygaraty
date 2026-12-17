"""Experimental Qwen4 sessions with authenticated native contributors.

This deliberately does not advertise browser contributors or automatic
weight delivery. Contributors use verified local GGUF and C/wgpu compute.
"""

import codecs
import hashlib
import hmac
import json
import math
import os
import secrets
import socket
import ssl
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from ..webgpu.browser_assets import CHAT_VENDOR, chat_origin

CHAT_ASSETS = {
    **CHAT_VENDOR,
    "/sw.js": ("sw.js", "text/javascript"),
    "/chat": ("session_chat.html", "text/html"),
    "/public_chat.mjs": ("public_chat.mjs", "text/javascript"),
    "/session_stats_view.mjs": ("session_stats_view.mjs", "text/javascript"),
}
DEFAULT_REPLY_TOKENS = 2048
MAX_REPLY_TOKENS = 8192
MAX_BODY = 2 << 20
MAX_MULTIMODAL_BODY = 32 << 20


def model_identity(manifest):
    """Hash the actual local weights, not just filenames or tensor shapes."""
    hashes = []
    for name in manifest["paths"]:
        with open(name, "rb") as source:
            hashes.append(hashlib.file_digest(source, "sha256").hexdigest())
    return manifest_identity(manifest, hashes)


def manifest_identity(manifest, hashes):
    metadata = {k: v for k, v in manifest.items() if k != "paths"}
    metadata["shards"] = hashes
    return hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()


class Slot:
    def __init__(self, first, last):
        self.first, self.last = first, last
        self.worker = None
        self.ready = False
        self.condition = threading.Condition()
        self.pending = None
        self.inflight = None
        self.reply = None
        self.failed = False
        self.sequence = 0
        self.polling = False
        self.gpu_peak_bytes = 0
        self.activation_batch = False
        self.activation_batch_max = 4
        self.prefix_fork = False
        self.prefill_batch = 1
        self.prefill_hidden = False
        self.mtp_verify = False
        self.mtp_head = False
        self.capabilities = None
        self.seen = 0.0

    def call(self, operation, body=b"", position=0, timeout=120):
        with self.condition:
            if not self.worker or not self.ready or self.failed:
                raise RuntimeError("Contributor is not ready")
            if self.pending or self.inflight:
                raise RuntimeError("Contributor already has work")
            self.sequence += 1
            self.reply = None
            self.pending = (self.sequence, operation, position, body)
            self.condition.notify_all()
            if not self.condition.wait_for(
                lambda: self.reply is not None or self.failed, timeout
            ):
                self.failed = True
                self.condition.notify_all()
                raise TimeoutError(
                    "Contributor timed out; restart the session"
                )
            if self.failed:
                raise RuntimeError("Contributor failed; restart the session")
            return self.reply

    def exchange(self, task_id, body, elapsed, digest):
        with self.condition:
            if self.polling:
                raise ValueError("Duplicate worker poll")
            if self.failed:
                raise ValueError("Worker is retired")
            if task_id:
                if self.inflight is None or task_id != self.inflight[0]:
                    raise ValueError("Stale or duplicate result")
                operation = self.inflight[1]
                self.reply = (body, elapsed, digest, operation)
                self.inflight = None
                self.condition.notify_all()
            elif self.inflight:
                raise ValueError("Missing result")
            self.polling = True
            self.seen = time.monotonic()
            try:
                self.condition.wait_for(
                    lambda: self.pending is not None or self.failed, 15
                )
                if self.failed:
                    raise ValueError("Worker is retired")
                task = self.pending
                self.pending = None
                self.inflight = task
                return task
            finally:
                self.polling = False
                self.seen = time.monotonic()


class ChatSlot:
    """Serialize a worker's queue and combine ready decode rows across chats."""

    def __init__(self, slot, final, width):
        self.slot, self.final, self.width = slot, final, width
        self.condition = threading.Condition()
        self.pending = []
        self.busy = False

    def call(self, chat, operation, body=b"", position=0, decode=False):
        result = Future()
        ticket = (chat, operation, body, position, decode, result)
        max_batch = max(1, min(4, int(os.environ.get("YGARATY_DECODE_BATCH_MAX", "2"))))
        with self.condition:
            self.pending.append(ticket)
            self.condition.notify_all()
            self.condition.wait_for(lambda: result.done() or
                                    (not self.busy and self.pending[0] is ticket))
            if result.done():
                return result.result()
            self.busy = True
            if decode:
                self.condition.wait_for(lambda: len(self.pending) >= max_batch, timeout=0.004)
            group = [ticket]
            if decode:
                for t in self.pending[1:]:
                    if len(group) >= max_batch:
                        break
                    if t[4] and t[1] == operation:
                        group.append(t)
            self.pending = [t for t in self.pending if t not in group]
        try:
            if len(group) == 1:
                reply = self.slot.call("chat-" + operation, body, position * 4 + chat)
                result.set_result((*reply, 1))
            else:
                packet = b"".join(struct.pack("<II", t[0], t[3]) + t[2] for t in group)
                raw, seconds, _, _ = self.slot.call("decode-batch", packet, len(group))
                stride = 4 if self.final else self.width
                if len(raw) != len(group) * stride:
                    self.slot.failed = True
                    raise ValueError("Invalid decode batch response size")
                for i, t in enumerate(group):
                    t[5].set_result((raw[i*stride:(i+1)*stride], seconds, "", operation, len(group)))
        except Exception as error:
            for t in group:
                if not t[5].done():
                    t[5].set_exception(error)
        finally:
            with self.condition:
                self.busy = False
                self.condition.notify_all()
        return result.result()


class Session:
    def __init__(
        self,
        manifest,
        identity,
        tokenizer,
        workers,
        split,
        key,
        api_key,
        max_chats=1,
        *,
        warmup=False,
        mtp_drafts=1,
        no_auth=False,
        auto_plan=False,
        plan_timeout=30.0,
    ):
        c = manifest["config"]
        if isinstance(split, (list, tuple)):
            bounds = [int(x) for x in split]
            if (
                len(bounds) != workers + 1
                or bounds[0] != 0
                or bounds[-1] != c["layers"]
                or any(a >= b for a, b in zip(bounds, bounds[1:]))
            ):
                raise ValueError("Invalid layer placement")
        else:
            bounds = [0, c["layers"]] if workers == 1 else [0, split, c["layers"]]
            if workers not in (1, 2) or any(
                a >= b for a, b in zip(bounds, bounds[1:])
            ):
                raise ValueError("Invalid layer placement")
        self.manifest = manifest
        self.distributed_plan = None
        self.mmproj_path = None
        self.vision_encoder = None
        if manifest.get("paths"):
            try:
                from ygaraty.backends.webgpu.checkpoints.source import find_mmproj_gguf

                self.mmproj_path = find_mmproj_gguf(manifest["paths"][0])
            except Exception:
                self.mmproj_path = None
        try:
            from ygaraty.compiler.gguf_planner import extract_gguf_profile

            self.model_profile = (
                extract_gguf_profile(manifest)
                if "tensors" in manifest and "layers" in c
                else None
            )
        except Exception:
            self.model_profile = None
        self.slots = [Slot(a, b) for a, b in zip(bounds, bounds[1:])]
        self.config, self.identity, self.tokenizer = c, identity, tokenizer
        self.key, self.api_key = key, api_key
        self.vocab = manifest["tensors"]["token_embd.weight"]["shape"][0]
        self.join_lock, self.chat_lock = threading.Lock(), threading.Lock()
        self.plan_cond = threading.Condition(self.join_lock)
        self.auto_plan = bool(auto_plan) and len(self.slots) > 1
        self.plan_timeout = float(plan_timeout)
        self._plan_ready = not self.auto_plan

        if max_chats not in (1, 2, 4):
            raise ValueError("max_chats must be 1, 2 or 4")
        if not isinstance(mtp_drafts, int) or mtp_drafts < 0 or mtp_drafts > 7:
            raise ValueError("mtp_drafts must be between 0 and 7")
        self.generation_defaults = {}
        self.max_chats = max_chats
        self.mtp_drafts = mtp_drafts
        self.no_auth = bool(no_auth)
        self._last_sampling = (0.0, 1.0, 0, 0)
        self.total_tokens = 0
        self.completed_requests = 0
        self.last_tok_s = None
        self.tok_s_sum = 0.0
        self.tok_s_count = 0
        self.last_ttft_s = None
        self.ttft_sum = 0.0
        self.ttft_count = 0
        self.warmup_enabled = bool(warmup)
        self.warmed = not self.warmup_enabled
        self._warmup_started = False
        self.warmup_failed = False
        self.available = set(range(max_chats))
        self.prefix_flights = {}
        self.warm_slots = {}  # Idle slot -> (conversation, prefill settings, consumed IDs), oldest first.
        self.active_conversations = set()
        self.queues = [ChatSlot(slot, slot is self.slots[-1], c.get("hidden", 0) * c.get("hc", 0) * 4)
                       for slot in self.slots]

    def join(self, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if (
            data.get("identity") != self.identity
            or data.get("executor") != "c-wgpu"
        ):
            raise ValueError("Model identity or executor differs from session")
        with self.join_lock:
            requested = data.get("slot")
            if type(requested) is not int or not 0 <= requested < len(
                self.slots
            ):
                raise ValueError("Choose a valid contributor slot")
            slot = self.slots[requested]
            if slot.worker:
                raise ValueError("Contributor slot is occupied")
            size = data.get("prefillBatch", 1)
            if type(size) is not int or size not in (1, 4, 8, 16, 32):
                raise ValueError("Invalid contributor prefill batch")
            if self.max_chats > 1 and data.get("decodeBatch") != 4:
                raise ValueError("Multi-chat requires a native contributor with decode batching support")
            tail_width = data.get("activationBatchMax", 4)
            slot.activation_batch_max = tail_width if type(tail_width) is int and tail_width in (16, 32) else 4
            slot.activation_batch = data.get("activationBatch") is True
            slot.prefix_fork = data.get("prefixFork") is True
            slot.mtp_verify = data.get("mtpVerify") is True
            slot.mtp_head = data.get("mtpHead") is True
            slot.prefill_hidden = data.get("prefillHidden") is True
            slot.capabilities = (
                dict(data["capabilities"])
                if isinstance(data.get("capabilities"), dict)
                else None
            )
            slot.prefill_batch = size
            slot.worker = secrets.token_hex(24)
            slot.seen = time.monotonic()
            need_barrier = self.auto_plan or data.get("twoPhase") is True
            if need_barrier and len(self.slots) > 1 and self.model_profile is not None:
                if all(s.worker is not None for s in self.slots):
                    if not self._plan_ready:
                        plan = self.plan_splits(
                            [s.capabilities or {} for s in self.slots]
                        )
                        for s, st in zip(self.slots, plan.stages):
                            s.first = st.first
                            s.last = st.last
                        self.distributed_plan = plan
                        self._plan_ready = True
                        self.plan_cond.notify_all()
                else:
                    self._plan_ready = False
                    if not self.plan_cond.wait_for(
                        lambda: self._plan_ready, timeout=self.plan_timeout
                    ):
                        slot.worker = None
                        raise TimeoutError(
                            "Timed out waiting for peer workers to report capabilities"
                        )
            reply = dict(
                worker=slot.worker,
                first=slot.first,
                last=slot.last,
                slot=requested,
                slots=self.max_chats,
                context=self.config["context"],
                identity=self.identity,
            )
            if self.distributed_plan is not None:
                st = self.distributed_plan.stages[requested]
                reply["planStage"] = dict(
                    pleResident=st.ple_resident,
                    moeResidentLayers=list(st.moe_resident_layers),
                    moeOffloadedLayers=list(st.moe_offloaded_layers),
                    plannedSlots=st.planned_slots,
                    estimatedGpuBytes=st.estimated_gpu_bytes,
                )
            return reply

    def find(self, worker):
        for slot in self.slots:
            if slot.worker and hmac.compare_digest(slot.worker, worker):
                return slot
        raise ValueError("Unknown contributor")

    def plan_splits(self, workers):
        """Compute an optimal heterogeneous layer split from WorkerProfiles or capability dicts."""
        from ygaraty.compiler.gguf_planner import (
            WorkerProfile,
            plan_distributed_stages,
        )

        if self.model_profile is None:
            raise ValueError("Session manifest does not include tensor sizes for planning")
        profiles = [
            w
            if isinstance(w, WorkerProfile)
            else WorkerProfile.from_capabilities(w, name=f"slot-{i}")
            for i, w in enumerate(workers)
        ]
        if len(profiles) != len(self.slots):
            raise ValueError("Worker profile count must match session slots")
        return plan_distributed_stages(
            self.model_profile,
            profiles,
            requested_slots=self.max_chats,
        )

    def apply_plan(self, plan):
        """Apply a DistributedPlan before workers are ready/loaded."""
        with self.join_lock:
            if any(s.ready or s.inflight for s in self.slots):
                raise RuntimeError("Cannot apply a new layer plan while workers are active")
            if len(plan.stages) != len(self.slots):
                raise ValueError("Plan stage count does not match session slots")
            for slot, st in zip(self.slots, plan.stages):
                slot.first = st.first
                slot.last = st.last
            self.distributed_plan = plan
            self._plan_ready = True
            self.plan_cond.notify_all()
        return plan

    def stage_image(self, slot_index, *, target="portable"):
        """Compile (and optionally link) a format-2 Stage Image IR for a session slot."""
        from ygaraty.compiler.kernel_registry import link_stage_image
        from ygaraty.compiler.stage_ir import compile_qwen4_stage_ir

        if not 0 <= slot_index < len(self.slots):
            raise ValueError("Invalid slot index")
        slot = self.slots[slot_index]
        img = compile_qwen4_stage_ir(
            self.manifest,
            slot.first,
            slot.last,
            context=self.config.get("context"),
            slots=self.max_chats,
            mtp_drafts=self.mtp_drafts if slot_index == len(self.slots) - 1 else 0,
        )
        if target in ("metal", "vulkan"):
            return link_stage_image(img, target=target)
        if target != "portable":
            raise ValueError(f"Unsupported stage-image target: {target!r}")
        return img

    @property
    def modalities(self):
        return ["text", "image"] if self.mmproj_path is not None else ["text"]

    def _get_vision_encoder(self):
        if self.vision_encoder is not None:
            return self.vision_encoder
        if self.mmproj_path is None:
            raise ValueError("Image inputs require an mmproj-*.gguf sidecar beside the Qwen4 shards")
        import sys as _sys

        placement = os.environ.get("YGARATY_VISION_PLACEMENT", "auto").strip().lower()
        if _sys.platform == "darwin" and placement != "coordinator":
            try:
                from ygaraty.multimodal.metal_vision import NativeMetalVisionEncoder

                self.vision_encoder = NativeMetalVisionEncoder(self.mmproj_path)
                return self.vision_encoder
            except Exception:
                pass
        from ygaraty.multimodal import MmprojModel, QwenVisionEncoder

        self.vision_encoder = QwenVisionEncoder(MmprojModel.from_gguf(self.mmproj_path))
        return self.vision_encoder

    def _load_token_embeddings(self, token_ids):
        t = self.manifest["tensors"]["token_embd.weight"]
        paths = self.manifest.get("paths") or []
        shard_path = paths[int(t["shard"])]
        offset = int(t["offset"])
        row_bytes = int(t["row_bytes"])
        kind = str(t["kind"])
        hidden = int(t["shape"][1])
        out = np.empty((len(token_ids), hidden), dtype=np.float32)
        fd = os.open(shard_path, os.O_RDONLY)
        try:
            cache: dict[int, np.ndarray] = {}
            for i, tid in enumerate(token_ids):
                tid_int = int(tid)
                row = cache.get(tid_int)
                if row is None:
                    raw = os.pread(fd, row_bytes, offset + tid_int * row_bytes)
                    if kind == "BF16":
                        u16 = np.frombuffer(raw, dtype="<u2")
                        row = (u16.astype(np.uint32) << 16).view(np.float32)
                    elif kind == "F16":
                        row = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                    elif kind == "F32":
                        row = np.frombuffer(raw, dtype="<f4").copy()
                    else:
                        from ..webgpu.checkpoints.gguf_remote import decode_tensor_bytes

                        row = decode_tensor_bytes(raw, kind, (1, hidden)).reshape(hidden)
                    cache[tid_int] = row
                out[i] = row
        finally:
            os.close(fd)
        return out

    def status(self):
        out = dict(
            model="qwen4",
            modalities=self.modalities,
            workers=[
                dict(
                    slot=i,
                    layers=[s.first, s.last],
                    ready=s.ready
                    and not s.failed
                    and time.monotonic() - s.seen < 35,
                    failed=s.failed,
                    gpuPeakBytes=s.gpu_peak_bytes,
                )
                for i, s in enumerate(self.slots)
            ],
        )
        out["state"] = "ready" if self.warmed and all(w["ready"] for w in out["workers"]) else "unavailable"
        for worker in out["workers"]:
            worker["stage"] = chr(ord("A") + worker["slot"])
            worker["state"] = "failed" if worker["failed"] else "ready" if worker["ready"] else "waiting"
            caps = self.slots[worker["slot"]].capabilities or {}
            budget = caps.get("memory_budget_bytes")
            if type(budget) is int and 0 < budget < 2**53:
                worker["memory_budget_bytes"] = budget
            if caps.get("backend") in ("metal", "vulkan"):
                worker["backend"] = caps["backend"]
        if self.distributed_plan is not None:
            out["plan"] = self.distributed_plan.to_dict()
        return out

    def chat_status(self):
        workers = self.status()["workers"]
        ready = all(w["ready"] for w in workers) and self.warmed
        with self.chat_lock:
            active = self.max_chats - len(self.available)
            total_tokens = self.total_tokens
            completed = self.completed_requests
            avg_tps = (self.tok_s_sum / self.tok_s_count) if self.tok_s_count else None
            last_tps = self.last_tok_s
            avg_ttft = (self.ttft_sum / self.ttft_count) if self.ttft_count else None
            last_ttft = self.last_ttft_s
        return {
            "state": "ready" if ready else "unavailable",
            "network": "relay",
            "retain_length_limited_answers": True,
            "details": {
                "network": "relay",
                "modalities": self.modalities,
                "context_tokens": self.config["context"],
                "slots": self.max_chats,
                "warmed": self.warmed,
                "stats": {
                    "active_requests": active,
                    "total_tokens": total_tokens if completed else None,
                    "requests": {"completed": completed},
                    "tokens_per_s": {"last": last_tps, "average": avg_tps},
                    "ttft_s": {"last": last_ttft, "average": avg_ttft},
                },
                "workers": [
                    {"stage": chr(ord("A") + w["slot"]),
                     "state": w["state"],
                     "gpu_peak_bytes": w["gpuPeakBytes"], "layers": w["layers"],
                     "memory_budget_bytes": w.get("memory_budget_bytes"), "backend": w.get("backend")}
                    for w in workers
                ],
            },
        }

    def maybe_start_warmup(self):
        if not self.warmup_enabled:
            return
        with self.join_lock:
            if self._warmup_started or self.warmed:
                return
            if not all(s.ready and not s.failed for s in self.slots):
                return
            self._warmup_started = True

        def _run():
            try:
                # Wait briefly for contributors to enter their /qwen4/exchange poll loop.
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if all(s.polling for s in self.slots):
                        break
                    time.sleep(0.05)
                self.generate(
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 2,
                        "temperature": 0,
                    }
                )
                for slot in self.slots:
                    slot.call("reset")
                with self.chat_lock:
                    self.warm_slots.clear()
            except Exception as err:
                self.warmup_failed = True
                print(f"Qwen4 warmup error: {err}", flush=True)
            else:
                self.warmed = True

        threading.Thread(target=_run, name="qwen4-warmup", daemon=True).start()

    def generate(self, data, on_text=None):
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        data = self.generation_defaults | data
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Provide a nonempty messages array")
        allowed = {
            "model",
            "messages",
            "conversation_id",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "tools",
            "tool_choice",
            "stream",
            "stream_options",
            "prefill_pipeline",
            "prefill_batch_size",
            "verify_logits",
            "skip_prompt_projections",
            "shared_prefix_tokens",
            "batch_activations",
        }
        if set(data) - allowed or type(data.get("stream", False)) is not bool:
            raise ValueError("Unsupported chat option or invalid stream flag")
        if "conversation_id" in data and not isinstance(data["conversation_id"], str):
            raise ValueError("conversation_id must be a string")
        conversation = data.get("conversation_id") or None
        options = data.get("stream_options", {})
        if (not isinstance(options, dict) or set(options) - {"include_usage"} or
                type(options.get("include_usage", False)) is not bool):
            raise ValueError("Invalid stream_options")
        batch_activations = data.get("batch_activations", True)
        if type(batch_activations) is not bool:
            raise ValueError("batch_activations must be boolean")
        if str(data.get("model", "qwen4")).lower() not in ("qwen4", "qwen4-35b-a3b"):
            raise ValueError("Unsupported model; expected qwen4 or qwen4-35b-a3b")
        temperature = data.get("temperature", 0.0)
        top_p = data.get("top_p", 1.0)
        top_k = data.get("top_k", 0)
        seed = data.get("seed", 0)
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not 0.0 <= float(temperature) <= 2.0
        ):
            raise ValueError("temperature must be between 0.0 and 2.0")
        if (
            not isinstance(top_p, (int, float))
            or isinstance(top_p, bool)
            or not 0.0 < float(top_p) <= 1.0
        ):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if type(top_k) is not int or not 0 <= top_k <= 256:
            raise ValueError("top_k must be an integer between 0 and 256")
        if seed is None:
            seed = 0
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        temperature = float(temperature)
        top_p = float(top_p)
        sampling_cfg = (temperature, top_p, top_k, seed & 0xFFFFFFFFFFFFFFFF)
        tools = data.get("tools")
        tool_choice = data.get("tool_choice")
        if tools is not None and not isinstance(tools, list):
            raise ValueError("tools must be a list of tool definitions")
        pipeline = data.get("prefill_pipeline", False)
        verify = data.get("verify_logits", self.max_chats == 1)
        if type(pipeline) is not bool or type(verify) is not bool:
            raise ValueError(
                "prefill_pipeline and verify_logits must be booleans"
            )
        share = data.get("shared_prefix_tokens", 0)
        if type(share) is not int or share < 0:
            raise ValueError("shared_prefix_tokens must be a nonnegative integer")
        skip = data.get("skip_prompt_projections", bool(share))
        if type(skip) is not bool:
            raise ValueError("skip_prompt_projections must be boolean")
        batch_size = data.get("prefill_batch_size", 4 if share else 1)
        if type(batch_size) is not int or batch_size not in (1, 2, 3, 4, 8, 16, 32):
            raise ValueError("prefill_batch_size must be 1–4, 8, 16 or 32")
        req_max = data.get("max_completion_tokens")
        if req_max is None:
            req_max = data.get("max_tokens")
        maximum = DEFAULT_REPLY_TOKENS if req_max is None else req_max
        max_allowed = max(MAX_REPLY_TOKENS, self.config["context"])
        if type(maximum) is not int or not 1 <= maximum <= max_allowed:
            raise ValueError(f"max_tokens must be 1–{max_allowed}")
        from .qwen4_tools import parse_tool_calls, prepare_messages_with_tools

        norm_messages, media_parts = prepare_messages_with_tools(
            data.get("messages", []),
            tools=tools,
            tool_choice=tool_choice,
            return_media=True,
        )
        if any(m["type"] == "audio" for m in media_parts):
            raise ValueError("Audio inputs are not supported by Qwen4-35B-A3B")
        image_parts = [m for m in media_parts if m["type"] == "image"]
        prompt_embeddings = None
        if image_parts:
            if self.mmproj_path is None:
                raise ValueError(
                    "Image inputs require an mmproj-*.gguf sidecar beside the Qwen4 shards"
                )
            if not self.slots[0].prefill_hidden:
                raise RuntimeError(
                    "Stage-0 contributor does not advertise prefillHidden support for vision inputs"
                )
            if share:
                raise ValueError("shared_prefix_tokens cannot be combined with image inputs")
            from ygaraty.multimodal import merge_multimodal_embeddings

            encoder = self._get_vision_encoder()
            encoded_embeds = []
            for part in image_parts:
                emb, _grid = encoder.encode_image(part["url"])
                encoded_embeds.append(emb)
            ids = self.tokenizer.chat(
                norm_messages,
                image_token_counts=[int(e.shape[0]) for e in encoded_embeds],
            )
            image_pad_id = self.tokenizer.special["<|image_pad|>"]
            prompt_embeddings = merge_multimodal_embeddings(
                ids[:-1],
                self._load_token_embeddings,
                encoded_embeds,
                image_pad_id=image_pad_id,
            )
        else:
            ids = self.tokenizer.chat(norm_messages)
        maximum = min(maximum, self.config["context"] - len(ids))
        if not ids or maximum < 1:
            raise ValueError("Prompt leaves no room for a reply in the context window")
        if len(self.slots) == 2 and self.slots[1].activation_batch:
            batch_size = min(batch_size, self.slots[1].activation_batch_max)
        if share and (self.max_chats == 1 or not skip or share >= len(ids) or
                      min(batch_size, self.slots[0].prefill_batch) < 2 or
                      share % min(batch_size, self.slots[0].prefill_batch) or
                      not all(slot.prefix_fork for slot in self.slots)):
            raise ValueError("Prefix reuse requires multi-chat fork-capable workers and a "
                             "batch-aligned prefix shorter than the prompt with batched prefill")
        batch_size = min(self.slots[0].prefill_batch, batch_size)
        settings = (batch_size, skip, verify)
        resumed = 0
        retain = None
        with self.chat_lock:
            if conversation in self.active_conversations:
                raise RuntimeError("Another turn is running in this conversation")
            if not self.available:
                raise RuntimeError("Another conversation is running; all chat slots are occupied")
            chat = next((slot for slot, entry in self.warm_slots.items()
                         if entry[0] == conversation), None)
            if chat is None:
                free = self.available.difference(self.warm_slots)
                chat = min(free) if free else next(iter(self.warm_slots))
            entry = self.warm_slots.pop(chat, None)
            if entry and entry[:2] == (conversation, settings) and not share and prompt_embeddings is None:
                consumed = entry[2]
                if len(consumed) < len(ids) and ids[:len(consumed)] == consumed:
                    resumed = len(consumed)
            self.available.remove(chat)
            if conversation:
                self.active_conversations.add(conversation)

        def dispatch(slot, operation, body=b"", position=0, decode=False):
            if self.max_chats == 1:
                return (*slot.call(operation, body, position), 1)
            return self.queues[self.slots.index(slot)].call(chat, operation, body, position, decode)

        started = time.perf_counter()
        key = None
        flight = None
        leader = False
        reused = copies = 0
        executor = None
        future = None
        try:
            if not all(w["ready"] for w in self.status()["workers"]):
                raise RuntimeError("Waiting for contributors")
            if sampling_cfg != self._last_sampling:
                samp_body = struct.pack("<ffIQ", *sampling_cfg)
                dispatch(self.slots[-1], "sampling", samp_body)
                self._last_sampling = sampling_cfg
            if not resumed:
                for slot in self.slots:
                    body, _, _, _, _ = dispatch(slot, "reset")
                    if body:
                        raise ValueError("Invalid reset acknowledgement")
            decoder = codecs.getincrementaldecoder("utf-8")("replace") if on_text else None
            tokens, generated, samples = list(ids), [], []
            if prompt_embeddings is not None:
                batch_size = min(self.slots[0].prefill_batch, max(batch_size, 8))
                prefix = len(ids) - 1
            else:
                prefix = len(ids) - 1 if skip and batch_size > 1 else resumed
            if (pipeline and len(self.slots) == 2):
                executor = ThreadPoolExecutor(max_workers=1)
            first = self.slots[0]
            stride = self.config["hidden"] * self.config["hc"] * 4 if len(self.slots) == 2 else 0

            def count_at(start):
                count = min(batch_size, prefix - start)
                # Keep the wide mixer on its four-row tiles even for short turns.
                return count - count % 4 if batch_size >= 8 and count >= 8 else count

            def batch_at(start):
                end = start + count_at(start)
                chunk = ids[start:end]
                if prompt_embeddings is not None:
                    pkt = (
                        struct.pack(f"<{len(chunk)}I", *chunk)
                        + np.ascontiguousarray(prompt_embeddings[start:end], dtype="<f4").tobytes()
                    )
                    return dispatch(first, "prefill-hidden", pkt, start)
                return dispatch(first, "prefill-batch", struct.pack(f"<{len(chunk)}I", *chunk), start)

            if share:
                # Match exact templated token IDs and arithmetic batch width.
                key = (batch_size, tuple(ids[:share]))
                with self.chat_lock:
                    flight = self.prefix_flights.get(key)
                    if flight is None:
                        flight = (Future(), [])
                        self.prefix_flights[key] = flight
                        leader = True
                    else:
                        flight[1].append(chat)
                if not leader:
                    flight[0].result()
                    reused = share
                    samples.extend(dict(position=j+1, top=None, logitsSha256=None,
                                        reused=True, workerSeconds=[0.0]*len(self.slots),
                                        totalSeconds=0.0) for j in range(share))

            start = resumed or reused
            while start < prefix:
                before = time.perf_counter()
                count = count_at(start)
                payload, seconds, _, _, _ = future.result() if future else batch_at(start)
                future = None
                if len(payload) != count * stride or (stride and not np.isfinite(
                    np.frombuffer(payload, dtype="<f4")
                ).all()):
                    first.failed = True
                    raise ValueError("Invalid batch boundary")
                fork_boundary = leader and start + count == share
                if executor and start + count < prefix and not fork_boundary:
                    future = executor.submit(batch_at, start + count)
                batched_tail = stride and count > 1 and batch_activations and self.slots[1].activation_batch
                if batched_tail:
                    packet = struct.pack(f"<{count}I", *ids[start:start + count]) + payload
                    reply, tail_seconds, *_ = dispatch(self.slots[1], "prefill-activations", packet, start)
                    if reply:
                        self.slots[1].failed = True
                        raise ValueError("Invalid activation batch acknowledgement")
                for j in range(count):
                    times = [seconds / count]
                    if batched_tail:
                        times.append(tail_seconds / count)
                    elif stride:
                        pos = start + j
                        boundary = payload[j * stride:(j + 1) * stride]
                        reply, tail_seconds, _, _, _ = dispatch(self.slots[1],
                            "prefill", struct.pack("<I", ids[pos]) + boundary, pos)
                        if reply:
                            self.slots[1].failed = True
                            raise ValueError("Invalid prefill acknowledgement")
                        times.append(tail_seconds)
                    samples.append(dict(position=start+j+1, top=None, logitsSha256=None,
                                        workerSeconds=times, batchSize=count))
                elapsed = (time.perf_counter() - before) / count
                for sample in samples[-count:]:
                    sample["totalSeconds"] = elapsed
                if fork_boundary:
                    # No stage may advance the source while a destination is copying.
                    with self.chat_lock:
                        del self.prefix_flights[key]
                    for dest in flight[1]:
                        for queue in self.queues:
                            reply, *_ = queue.call(dest, "fork-prefix", struct.pack("<I", chat), share)
                            if reply:
                                raise ValueError("Invalid prefix fork acknowledgement")
                        copies += 1
                    flight[0].set_result(None)
                start += count
            if executor and prefix == resumed and not (skip and batch_size > 1):
                future = executor.submit(
                    dispatch, self.slots[0], "step", struct.pack("<I", ids[resumed]), resumed
                )
            tokens = tokens[prefix:]
            use_mtp = (
                self.mtp_drafts > 0
                and self.max_chats == 1
                and not verify
                and len(self.slots) in (1, 2)
                and all(s.mtp_verify for s in self.slots)
                and self.slots[-1].mtp_head
                and maximum >= 2
            )
            mtp_k = self.mtp_drafts if use_mtp else 0
            mtp_drafts = []
            for position, token in enumerate(tokens, start=prefix):
                before = time.perf_counter()
                omit = skip and position + 1 < len(ids)
                seed_mtp = use_mtp and position + 1 == len(ids)
                boundary = b""
                times = []
                batch_widths = []
                for slot in self.slots:
                    if seed_mtp and slot is self.slots[-1]:
                        payload = struct.pack("<II", mtp_k, token) + boundary
                        operation = "step-token-mtp"
                    else:
                        payload = struct.pack("<I", token) + boundary
                        operation = (
                            "step-token"
                            if slot is self.slots[-1] and not verify
                            else "step"
                        )
                        if omit and slot is self.slots[-1]:
                            operation = "prefill"
                    if slot is self.slots[0] and future is not None:
                        boundary, seconds, digest, _, batch = future.result()
                        future = None
                        if position + 1 < len(ids):
                            future = executor.submit(
                                dispatch, slot,
                                "step",
                                struct.pack("<I", ids[position + 1]),
                                position + 1,
                            )
                    else:
                        boundary, seconds, digest, _, batch = dispatch(
                            slot, operation, payload, position,
                            decode=not verify and position >= len(ids) and len(self.available) < self.max_chats - 1
                        )
                    times.append(seconds)
                    batch_widths.append(batch)
                    expected = (
                        ((1 + mtp_k) * 4 if seed_mtp else (0 if omit else 4))
                        if slot is self.slots[-1]
                        else self.config["hc"] * self.config["hidden"] * 4
                    )
                    if len(boundary) != expected:
                        slot.failed = True
                        raise ValueError("Invalid contributor boundary size")
                    if slot is not self.slots[-1] and not all(
                        math.isfinite(x[0])
                        for x in struct.iter_unpack("<f", boundary)
                    ):
                        slot.failed = True
                        raise ValueError("Non-finite contributor boundary")
                if seed_mtp:
                    unpacked = struct.unpack(f"<{1 + mtp_k}I", boundary)
                    top = unpacked[0]
                    mtp_drafts = list(unpacked[1:])
                else:
                    top = None if omit else struct.unpack("<I", boundary)[0]
                if not omit and (
                    top >= self.vocab or (verify and len(digest) != 64)
                ):
                    self.slots[-1].failed = True
                    raise ValueError("Invalid final token or logits digest")
                samples.append(
                    dict(
                        position=position + 1,
                        top=top,
                        logitsSha256=digest if verify and not omit else None,
                        workerSeconds=times,
                        decodeBatchSizes=batch_widths,
                        totalSeconds=time.perf_counter() - before,
                    )
                )
                if position + 1 >= len(ids):
                    if not generated:
                        ttft = time.perf_counter() - started
                    generated.append(top)
                    if decoder is not None and top not in (248044, 248046):
                        piece = decoder.decode(self.tokenizer.token_bytes(top))
                        if piece:
                            on_text(piece)
                    if seed_mtp:
                        break
                    if len(generated) < maximum and top not in (
                        248044,
                        248046,
                    ):
                        tokens.append(top)
            if use_mtp and generated and generated[-1] not in (248044, 248046):
                cur_pos = len(ids)
                prev_commit = 0
                try:
                    while (
                        len(generated) < maximum
                        and generated[-1] not in (248044, 248046)
                        and cur_pos + 2 <= self.config["context"]
                    ):
                        cand = [generated[-1], *mtp_drafts]
                        max_m = min(
                            len(cand),
                            self.config["context"] - cur_pos,
                            maximum - len(generated) + 1,
                        )
                        cand = cand[:max_m]
                        if len(cand) < 2:
                            if prev_commit > 0 and len(self.slots) == 2:
                                dispatch(
                                    self.slots[0],
                                    "commit-verify",
                                    struct.pack("<I", prev_commit),
                                    cur_pos,
                                )
                                prev_commit = 0
                            before = time.perf_counter()
                            if len(self.slots) == 1:
                                b1, s1, _, _, _ = dispatch(
                                    self.slots[0],
                                    "step-token",
                                    struct.pack("<I", cand[0]),
                                    cur_pos,
                                )
                                wtimes = [s1]
                            else:
                                b0, s0, _, _, _ = dispatch(
                                    self.slots[0], "step", struct.pack("<I", cand[0]), cur_pos
                                )
                                b1, s1, _, _, _ = dispatch(
                                    self.slots[1],
                                    "step-token",
                                    struct.pack("<I", cand[0]) + b0,
                                    cur_pos,
                                )
                                wtimes = [s0, s1]
                            top = struct.unpack("<I", b1)[0]
                            generated.append(top)
                            cur_pos += 1
                            samples.append(
                                dict(
                                    position=cur_pos,
                                    top=top,
                                    logitsSha256=None,
                                    workerSeconds=wtimes,
                                    totalSeconds=time.perf_counter() - before,
                                )
                            )
                            if decoder is not None and top not in (248044, 248046):
                                piece = decoder.decode(self.tokenizer.token_bytes(top))
                                if piece:
                                    on_text(piece)
                            break
                        before = time.perf_counter()
                        m = len(cand)
                        if len(self.slots) == 1:
                            pkt = struct.pack(f"<II{m}I", mtp_k, m, *cand)
                            b1, s1, _, _, _ = dispatch(self.slots[0], "verify", pkt, cur_pos)
                            s0 = None
                        else:
                            head_pkt = struct.pack(f"<II{m}I", prev_commit, m, *cand)
                            b0, s0, _, _, _ = dispatch(self.slots[0], "verify", head_pkt, cur_pos)
                            if len(b0) != m * stride:
                                self.slots[0].failed = True
                                raise ValueError("Invalid head verify boundary size")
                            tail_pkt = struct.pack(f"<II{m}I", mtp_k, m, *cand) + b0
                            b1, s1, _, _, _ = dispatch(self.slots[1], "verify", tail_pkt, cur_pos)
                        if len(b1) < 8 or len(b1) % 4:
                            self.slots[-1].failed = True
                            raise ValueError("Invalid tail verify reply")
                        vals = struct.unpack(f"<{len(b1) // 4}I", b1)
                        accepted = vals[0]
                        if not 1 <= accepted <= m or len(vals) != 1 + accepted + mtp_k:
                            self.slots[-1].failed = True
                            raise ValueError("Invalid tail verify counts")
                        acc_toks = list(vals[1 : 1 + accepted])
                        mtp_drafts = list(vals[1 + accepted :])
                        prev_commit = accepted if len(self.slots) == 2 else 0
                        step_elapsed = (time.perf_counter() - before) / accepted
                        wtimes = [s1 / accepted] if s0 is None else [s0 / accepted, s1 / accepted]
                        stopped = False
                        for tok in acc_toks:
                            cur_pos += 1
                            generated.append(tok)
                            samples.append(
                                dict(
                                    position=cur_pos,
                                    top=tok,
                                    logitsSha256=None,
                                    workerSeconds=wtimes,
                                    mtpAccepted=accepted,
                                    totalSeconds=step_elapsed,
                                )
                            )
                            if decoder is not None and tok not in (248044, 248046):
                                piece = decoder.decode(self.tokenizer.token_bytes(tok))
                                if piece:
                                    on_text(piece)
                            if tok in (248044, 248046) or len(generated) >= maximum:
                                stopped = True
                                break
                        if stopped:
                            break
                finally:
                    if prev_commit > 0:
                        dispatch(
                            self.slots[0],
                            "commit-verify",
                            struct.pack("<I", prev_commit),
                            cur_pos,
                        )
            if decoder is not None:
                final_piece = decoder.decode(b"", final=True)
                if final_piece:
                    on_text(final_piece)
            visible = (
                generated[:-1]
                if generated[-1] in (248044, 248046)
                else generated
            )
            text = self.tokenizer.decode(visible)
            clean_text, tool_calls = (
                parse_tool_calls(text) if tools else (text, [])
            )
            elapsed = time.perf_counter() - started
            decode = sum(s["totalSeconds"] for s in samples[len(ids) - resumed :])
            decode_tps = (len(generated) - 1) / decode if decode and len(generated) > 1 else None
            if self.warmed:
                with self.chat_lock:
                    self.total_tokens += len(generated)
                    self.completed_requests += 1
                    if decode_tps is not None:
                        self.last_tok_s = decode_tps
                        self.tok_s_sum += decode_tps
                        self.tok_s_count += 1
                    if ttft is not None:
                        self.last_ttft_s = ttft
                        self.ttft_sum += ttft
                        self.ttft_count += 1
            if conversation and prompt_embeddings is None:
                # The last sampled token has not been consumed by either worker.
                retain = (conversation, settings, ids + generated[:-1])
            msg_obj = dict(role="assistant", content=clean_text if not tool_calls else (clean_text or None))
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
            finish_reason = (
                "tool_calls"
                if tool_calls
                else ("stop" if generated[-1] in (248044, 248046) else "length")
            )
            return dict(
                id="chatcmpl-" + secrets.token_hex(8),
                object="chat.completion",
                created=int(time.time()),
                model="qwen4",
                choices=[
                    dict(
                        index=0,
                        message=msg_obj,
                        finish_reason=finish_reason,
                    )
                ],
                usage=dict(
                    prompt_tokens=len(ids),
                    completion_tokens=len(generated),
                    total_tokens=len(ids) + len(generated),
                ),
                ygaraty=dict(
                    generated=generated,
                    reusedPrefixTokens=reused,
                    prefixCopies=copies,
                    resumedConversationTokens=resumed,
                    samples=samples,
                    completionSeconds=elapsed,
                    timeToFirstTokenSeconds=ttft,
                    decodeTokensPerSecond=(len(generated) - 1) / decode
                    if decode
                    else None,
                ),
            )
        finally:
            if leader and not flight[0].done():
                with self.chat_lock:
                    if self.prefix_flights.get(key) is flight:
                        del self.prefix_flights[key]
                flight[0].set_exception(RuntimeError("Prefix prefill or fork failed"))
            if future is not None:
                slot = self.slots[0]
                with slot.condition:
                    slot.failed = True
                    slot.condition.notify_all()
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            try:
                if self.max_chats > 1 and retain is None:
                    for slot in self.slots:
                        if slot.ready and not slot.failed:
                            dispatch(slot, "reset")
            finally:
                with self.chat_lock:
                    if retain is not None:
                        self.warm_slots[chat] = retain
                    self.active_conversations.discard(conversation)
                    self.available.add(chat)


def handler(session):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass  # Never log invitation credentials or chat contents.

        def setup(self):
            super().setup()
            self.connection.settimeout(150)
            self.connection.setsockopt(
                socket.IPPROTO_TCP, socket.TCP_NODELAY, 1
            )

        def send(self, code, body=b"", headers=None):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def chat_cors(self):
            return not session.no_auth and chat_origin(
                urlsplit(self.path).path, self.headers.get("Origin")
            )

        def end_headers(self):
            if hasattr(self, "headers") and self.chat_cors():
                self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204 if self.chat_cors() else 403)
            self.end_headers()

        def do_GET(self):
            self.handle_request(False)

        def do_POST(self):
            self.handle_request(True)

        def stream_chat(self, data):
            completion_id = "chatcmpl-" + secrets.token_hex(8)
            created = int(time.time())
            def chunk(delta, reason=None):
                event = dict(id=completion_id, created=created, model="qwen4",
                             object="chat.completion.chunk",
                             choices=[dict(index=0, delta=delta, finish_reason=reason)])
                self.sse_event(json.dumps(event))
            def emit(text):
                if not self.streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.streaming = self.close_connection = True
                    chunk({"role": "assistant"})
                if text:
                    chunk({"content": text})
            result = session.generate(data, on_text=emit)
            emit("")
            tcs = result["choices"][0]["message"].get("tool_calls")
            if tcs:
                chunk({"tool_calls": [dict(index=i, **tc) for i, tc in enumerate(tcs)]})
            chunk({}, result["choices"][0]["finish_reason"])
            if data.get("stream_options", {}).get("include_usage"):
                stats = result["ygaraty"]
                self.sse_event(json.dumps(dict(id=completion_id, created=created, model="qwen4",
                    object="chat.completion.chunk", choices=[], usage=result["usage"],
                    ygaraty={k: stats[k] for k in ("generated", "resumedConversationTokens")})))
            self.sse_event("[DONE]")

        def sse_event(self, data):
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        def handle_request(self, post):
            self.streaming = False
            try:
                path = urlsplit(self.path).path
                if not post and path in CHAT_ASSETS:
                    from ..webgpu.browser_assets import BROWSER_ROOT

                    name, mime = CHAT_ASSETS[path]
                    return self.send(
                        200,
                        BROWSER_ROOT.joinpath(name).read_bytes(),
                        {
                            "Content-Type": mime if mime.startswith("font/") else mime + "; charset=utf-8",
                            "Referrer-Policy": "no-referrer",
                            "X-Content-Type-Options": "nosniff",
                            "X-Frame-Options": "DENY",
                        },
                    )
                is_worker = path.startswith("/qwen4/")
                if is_worker or not session.no_auth:
                    key = session.key if is_worker else session.api_key
                    if not hmac.compare_digest(
                        self.headers.get("Authorization", ""), "Bearer " + key
                    ):
                        self.close_connection = True
                        return self.send(401)
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("Chunked requests are unsupported")
                size = int(self.headers.get("Content-Length", "0"))
                max_body = (
                    MAX_MULTIMODAL_BODY
                    if post and path == "/v1/chat/completions" and session.mmproj_path is not None
                    else MAX_BODY
                )
                if not 0 <= size <= max_body:
                    raise ValueError("Request too large")
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Truncated body")
                if path == "/v1/local-sessions" and not post:
                    from ..webgpu import daemon

                    if session.no_auth:
                        return self.send(403)
                    result = daemon.local_sessions(self.headers.get("Host"), self.client_address[0])
                elif path == "/v1/status" and not post:
                    result = session.status()
                    details = session.chat_status()["details"]
                    result.update({k: details[k] for k in ("stats", "slots", "context_tokens", "network")})
                elif path == "/v1/session" and not post:
                    result = session.chat_status()
                elif path == "/v1/models" and not post:
                    result = dict(
                        object="list",
                        data=[
                            dict(
                                id="qwen4",
                                object="model",
                                owned_by="local",
                                modalities=session.modalities,
                            )
                        ],
                    )
                elif path == "/v1/chat/completions" and post:
                    data = json.loads(body)
                    if isinstance(data, dict) and data.get("stream") is True:
                        return self.stream_chat(data)
                    result = session.generate(data)
                elif path == "/qwen4/join" and post:
                    result = session.join(json.loads(body))
                elif path.startswith("/qwen4/stage-image/") and not post:
                    from urllib.parse import parse_qs

                    raw_slot = path[len("/qwen4/stage-image/") :]
                    if not raw_slot.isdigit():
                        raise ValueError("Invalid slot index")
                    qs = parse_qs(urlsplit(self.path).query)
                    target = (qs.get("target") or ["portable"])[0]
                    result = session.stage_image(int(raw_slot), target=target)
                elif (
                    path in ("/qwen4/ready", "/qwen4/leave", "/qwen4/exchange")
                    and post
                ):
                    slot = session.find(self.headers.get("X-Worker", ""))
                    if path == "/qwen4/ready":
                        slot.ready = True
                        session.maybe_start_warmup()
                        result = dict(ok=True)
                    elif path == "/qwen4/leave":
                        with slot.condition:
                            slot.failed = True
                            slot.condition.notify_all()
                        result = dict(ok=True)
                    else:
                        task_id = int(self.headers.get("X-Task", "0"))
                        elapsed = float(self.headers.get("X-Seconds", "0"))
                        digest = self.headers.get("X-Logits-SHA256", "")
                        if not math.isfinite(elapsed) or elapsed < 0:
                            raise ValueError("Invalid timing")
                        if digest and (
                            len(digest) != 64
                            or any(c not in "0123456789abcdef" for c in digest)
                        ):
                            raise ValueError("Invalid logits digest")
                        peak = int(self.headers.get("X-GPU-Peak-Bytes", "0"))
                        if not 0 <= peak < 2**53:
                            raise ValueError("Invalid GPU memory high-water mark")
                        slot.gpu_peak_bytes = max(slot.gpu_peak_bytes, peak)
                        task = slot.exchange(task_id, body, elapsed, digest)
                        if task is None:
                            return self.send(204)
                        number, operation, position, payload = task
                        return self.send(
                            200,
                            payload,
                            {
                                "X-Task": number,
                                "X-Operation": operation,
                                "X-Position": position,
                            },
                        )
                else:
                    return self.send(404)
                self.send(
                    200,
                    json.dumps(result).encode(),
                    {"Content-Type": "application/json"},
                )
            except (
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                TimeoutError,
            ) as error:
                self.close_connection = True
                if self.streaming:
                    self.sse_event(json.dumps(dict(error=dict(message=str(error)))))
                    return
                self.send(
                    409
                    if isinstance(error, (RuntimeError, TimeoutError))
                    else 400,
                    json.dumps(dict(error=dict(message=str(error)))).encode(),
                    {"Content-Type": "application/json"},
                )
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    return Handler


def add_parser(commands):
    p = commands.add_parser(
        "serve", help="Experimental Qwen4 native contributor session"
    )
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--num-workers", type=int, choices=(1, 2), required=True)
    p.add_argument("--max-chats", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--split", type=int, default=28)
    p.add_argument("--bind", required=True)
    p.add_argument("--port", type=int, default=18876)
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--auth-file", type=Path, required=True)
    p.add_argument("--api-key-file", type=Path, required=True)
    return p


def remote_inputs(metadata):
    """Decode a trusted SSH snapshot without opening any worker paths."""
    from ..webgpu.checkpoints.gguf_remote import Header
    from ..webgpu.checkpoints.qwen4_tokenizer import TextTokenizer

    try:
        manifest = metadata["manifest"]
        hashes = metadata["shards"]
        vocab = metadata["vocab"]
        if (metadata["version"] != 1
                or set(manifest) != {"config", "tensors", "ngram"}
                or manifest["config"]["layers"] != 40
                or manifest["tensors"]["token_embd.weight"]["shape"][0] != 248320
                or not isinstance(hashes, list) or not hashes
                or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in hashes)
                or not isinstance(vocab["tokenizer.ggml.tokens"], list)):
            raise ValueError
        tokenizer = TextTokenizer(Header(version=3, metadata=vocab))
        return manifest, manifest_identity(manifest, hashes), tokenizer
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid Qwen4 metadata from SSH worker") from error


def load_session(
    gguf,
    workers,
    split,
    key,
    api_key,
    max_chats,
    context=None,
    *,
    warmup=False,
    mtp_drafts=1,
    no_auth=False,
    auto_plan=False,
    metadata=None,
):
    from ..webgpu.checkpoints.qwen4_gguf import Model
    from ..webgpu.checkpoints.qwen4_tokenizer import TextTokenizer

    if min(len(key), len(api_key)) < 32 or key == api_key:
        raise ValueError(
            "Use distinct contributor and API keys of 32+ characters"
        )
    if metadata is not None:
        if gguf is not None or workers != 1:
            raise ValueError("SSH metadata requires one remote Qwen4 worker")
        manifest, identity, tokenizer = remote_inputs(metadata)
    else:
        with Model(gguf) as model:
            manifest = model.manifest()
        identity = model_identity(manifest)
        tokenizer = TextTokenizer.from_gguf(gguf)
    if context is not None:
        if not isinstance(context, int) or not 1 <= context <= 131072:
            raise ValueError("Context must be between 1 and 131072")
        manifest["config"]["context"] = context
    return Session(
        manifest,
        identity,
        tokenizer,
        workers,
        split,
        key,
        api_key,
        max_chats,
        warmup=warmup,
        mtp_drafts=mtp_drafts,
        no_auth=no_auth,
        auto_plan=auto_plan,
    )


def serve(args):
    key, api_key = (
        p.read_text().strip() for p in (args.auth_file, args.api_key_file)
    )
    session = load_session(args.gguf, args.num_workers, args.split, key, api_key, args.max_chats)
    server = ThreadingHTTPServer((args.bind, args.port), handler(session))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.cert, args.key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print(
        f"Qwen4 session: https://{args.bind}:{args.port}/qwen4#family=qwen4&key={key}",
        flush=True,
    )
    print(
        f"Up to {args.max_chats} concurrent chats, greedy text; contributors need local GGUF weights.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
