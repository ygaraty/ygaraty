"""Collectives, Megatron-style Tensor Parallelism, ZeRO-1, and 1F1B Pipeline.

Provides exact, deterministic multi-rank execution primitives with byte/call
accounting so TP, ZeRO-1, and 1F1B pipeline schedules can be numerically
verified against single-device training and plugged into distributed runners.
"""

from __future__ import annotations

import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ygaraty.training import tensor_transport


@dataclass
class CollectiveStats:
    bytes_transferred: int = 0
    all_reduce_calls: int = 0
    reduce_scatter_calls: int = 0
    all_gather_calls: int = 0
    p2p_calls: int = 0


class CollectiveGroup:
    """Deterministic multi-rank collective fabric with exact ring-volume accounting."""

    def __init__(self, world_size: int, *, dtype_bytes: int = 4):
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.world_size = world_size
        self.dtype_bytes = dtype_bytes
        self.stats = CollectiveStats()

    def all_reduce(self, shards: list[np.ndarray], *, op: str = "sum") -> list[np.ndarray]:
        if len(shards) != self.world_size:
            raise ValueError("Expected one tensor per rank")
        if self.world_size == 1:
            return [shards[0].copy()]
        total = np.zeros_like(shards[0], dtype=np.float64)
        for s in shards:
            total += s
        if op == "mean":
            total /= self.world_size
        elif op != "sum":
            raise ValueError(f"Unsupported all_reduce op: {op}")
        # Ring AllReduce transfers 2*(P-1)/P * size bytes per rank.
        ring_bytes = int(
            round(
                2.0
                * (self.world_size - 1)
                / self.world_size
                * total.size
                * self.dtype_bytes
            )
        )
        self.stats.bytes_transferred += ring_bytes * self.world_size
        self.stats.all_reduce_calls += 1
        return [total.copy() for _ in range(self.world_size)]

    def reduce_scatter(
        self, full_grads: list[np.ndarray], *, op: str = "mean"
    ) -> list[np.ndarray]:
        """Sum/mean full tensors across ranks and scatter equal row/flat slices."""
        if len(full_grads) != self.world_size:
            raise ValueError("Expected one tensor per rank")
        total = np.zeros_like(full_grads[0], dtype=np.float64)
        for g in full_grads:
            total += g
        if op == "mean":
            total /= self.world_size
        elif op != "sum":
            raise ValueError(f"Unsupported reduce_scatter op: {op}")
        flat = total.ravel()
        chunks = np.array_split(flat, self.world_size)
        if self.world_size > 1:
            ring_bytes = int(
                round(
                    (self.world_size - 1)
                    / self.world_size
                    * flat.size
                    * self.dtype_bytes
                )
            )
            self.stats.bytes_transferred += ring_bytes * self.world_size
            self.stats.reduce_scatter_calls += 1
        return [c.copy() for c in chunks]

    def all_gather(self, shards: list[np.ndarray], shape: tuple[int, ...]) -> list[np.ndarray]:
        if len(shards) != self.world_size:
            raise ValueError("Expected one shard per rank")
        full = np.concatenate([s.ravel() for s in shards]).reshape(shape)
        if self.world_size > 1:
            ring_bytes = int(
                round(
                    (self.world_size - 1)
                    / self.world_size
                    * full.size
                    * self.dtype_bytes
                )
            )
            self.stats.bytes_transferred += ring_bytes * self.world_size
            self.stats.all_gather_calls += 1
        return [full.copy() for _ in range(self.world_size)]

    def p2p_transfer(self, tensor: np.ndarray) -> np.ndarray:
        self.stats.bytes_transferred += tensor.size * self.dtype_bytes
        self.stats.p2p_calls += 1
        return tensor.copy()


class TensorParallelMLP:
    """Megatron-style 2-layer MLP: ColumnParallel W1 -> ReLU -> RowParallel W2.

    Forward requires 1 AllReduce (after W2); backward requires 1 AllReduce (after dX1).
    Zero communication occurs between W1 and W2.
    """

    def __init__(self, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, tp_group: CollectiveGroup):
        tp = tp_group.world_size
        if w1.shape[1] % tp != 0 or w2.shape[0] != w1.shape[1]:
            raise ValueError("Hidden dimension must be divisible by tp_size")
        self.tp_group = tp_group
        self.tp = tp
        self.shard_dim = w1.shape[1] // tp
        # Column-parallel split of W1 (D_in, D_hid/tp) and b1 (1, D_hid/tp)
        self.w1_shards = [
            w1[:, r * self.shard_dim : (r + 1) * self.shard_dim].copy()
            for r in range(tp)
        ]
        self.b1_shards = [
            b1[:, r * self.shard_dim : (r + 1) * self.shard_dim].copy()
            for r in range(tp)
        ]
        # Row-parallel split of W2 (D_hid/tp, D_out); b2 replicated and added once after AllReduce
        self.w2_shards = [
            w2[r * self.shard_dim : (r + 1) * self.shard_dim, :].copy()
            for r in range(tp)
        ]
        self.b2 = b2.copy()

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        # Each TP rank receives identical input x (replicated)
        h_pre_shards = []
        h_shards = []
        y_partial = []
        for r in range(self.tp):
            hp = x @ self.w1_shards[r] + self.b1_shards[r]
            h = np.maximum(hp, 0.0)
            h_pre_shards.append(hp)
            h_shards.append(h)
            y_partial.append(h @ self.w2_shards[r])
        # Single forward AllReduce across TP ranks
        y_sum = self.tp_group.all_reduce(y_partial, op="sum")[0]
        y = y_sum + self.b2
        return y, dict(x=x, h_pre=h_pre_shards, h=h_shards)

    def backward(self, dy: np.ndarray, cache: dict) -> tuple[np.ndarray, dict]:
        x = cache["x"]
        dx_partials = []
        dw1_shards, db1_shards, dw2_shards = [], [], []
        for r in range(self.tp):
            h = cache["h"][r]
            hp = cache["h_pre"][r]
            dw2_shards.append(h.T @ dy)
            dh = dy @ self.w2_shards[r].T
            dh_pre = dh * (hp > 0.0)
            dw1_shards.append(x.T @ dh_pre)
            db1_shards.append(dh_pre.sum(axis=0, keepdims=True))
            dx_partials.append(dh_pre @ self.w1_shards[r].T)
        # Single backward AllReduce across TP ranks
        dx = self.tp_group.all_reduce(dx_partials, op="sum")[0]
        db2 = dy.sum(axis=0, keepdims=True)
        return dx, dict(
            dw1_shards=dw1_shards,
            db1_shards=db1_shards,
            dw2_shards=dw2_shards,
            db2=db2,
        )

    def gather_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate(self.w1_shards, axis=1),
            np.concatenate(self.b1_shards, axis=1),
            np.concatenate(self.w2_shards, axis=0),
            self.b2.copy(),
        )


class ZeRO1Adam:
    """ZeRO Stage-1 Adam: optimizer moments (m, v) are partitioned across DP ranks.

    Each rank stores only 1/dp of (m, v). On step():
    1. ReduceScatter gradients across DP ranks (each rank gets mean grad for its shard).
    2. Local Adam update on each rank's 1/dp parameter shard.
    3. AllGather updated parameter shards back to full weights.
    """

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        dp_group: CollectiveGroup,
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.dp_group = dp_group
        self.dp = dp_group.world_size
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.step_count = 0
        self.shapes = {n: w.shape for n, w in weights.items()}
        # Partition each parameter's flattened vector into dp equal shards.
        self.m_shards: dict[str, list[np.ndarray]] = {}
        self.v_shards: dict[str, list[np.ndarray]] = {}
        self.w_shards: dict[str, list[np.ndarray]] = {}
        for name, w in weights.items():
            splits = [c.copy() for c in np.array_split(w.ravel(), self.dp)]
            self.w_shards[name] = splits
            self.m_shards[name] = [np.zeros_like(c) for c in splits]
            self.v_shards[name] = [np.zeros_like(c) for c in splits]

    def optimizer_state_bytes_per_rank(self, dtype_bytes: int = 4) -> int:
        # Each rank holds m + v for its shard only.
        return sum(
            (self.m_shards[n][0].size + self.v_shards[n][0].size) * dtype_bytes
            for n in self.shapes
        )

    def step(self, per_rank_grads: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        if len(per_rank_grads) != self.dp:
            raise ValueError("Expected one gradient dict per DP rank")
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        updated_full: dict[str, np.ndarray] = {}
        for name, shape in self.shapes.items():
            grad_shards = self.dp_group.reduce_scatter(
                [g[name] for g in per_rank_grads], op="mean"
            )
            for r in range(self.dp):
                g = grad_shards[r]
                m = self.beta1 * self.m_shards[name][r] + (1.0 - self.beta1) * g
                v = self.beta2 * self.v_shards[name][r] + (1.0 - self.beta2) * (g * g)
                self.m_shards[name][r] = m
                self.v_shards[name][r] = v
                self.w_shards[name][r] -= (
                    self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)
                )
            updated_full[name] = self.dp_group.all_gather(
                self.w_shards[name], shape
            )[0]
        return updated_full


@dataclass(frozen=True)
class PipelineAction:
    kind: str  # "F" or "B"
    microbatch: int


def schedule_1f1b(num_stages: int, num_microbatches: int) -> list[list[PipelineAction]]:
    """Build the standard non-interleaved 1F1B schedule for each stage.

    Stage s executes:
    - Warmup: min(num_microbatches, num_stages - 1 - s) forward passes
    - Steady state: alternating 1 forward + 1 backward
    - Cooldown: remaining backward passes
    """
    if num_stages < 1 or num_microbatches < 1:
        raise ValueError("num_stages and num_microbatches must be >= 1")
    schedules: list[list[PipelineAction]] = []
    for s in range(num_stages):
        warmup = min(num_microbatches, num_stages - 1 - s)
        steady = num_microbatches - warmup
        actions: list[PipelineAction] = []
        f_idx = 0
        b_idx = 0
        for _ in range(warmup):
            actions.append(PipelineAction("F", f_idx))
            f_idx += 1
        for _ in range(steady):
            actions.append(PipelineAction("F", f_idx))
            f_idx += 1
            actions.append(PipelineAction("B", b_idx))
            b_idx += 1
        while b_idx < num_microbatches:
            actions.append(PipelineAction("B", b_idx))
            b_idx += 1
        schedules.append(actions)
    return schedules


@dataclass
class PipelineStage:
    """One contiguous pipeline stage holding a slice of linear+ReLU layers."""

    stage_id: int
    weights: list[np.ndarray]
    biases: list[np.ndarray]
    is_last: bool = False

    def forward_microbatch(self, x: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        caches = []
        cur = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            pre = cur @ w + b
            caches.append((cur, pre))
            if self.is_last and i == len(self.weights) - 1:
                cur = pre
            else:
                cur = np.maximum(pre, 0.0)
        return cur, caches

    def backward_microbatch(
        self, dy: np.ndarray, caches: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        grad = dy
        dws = [None] * len(self.weights)
        dbs = [None] * len(self.biases)
        for i in range(len(self.weights) - 1, -1, -1):
            x_in, pre = caches[i]
            if not (self.is_last and i == len(self.weights) - 1):
                grad = grad * (pre > 0.0)
            dws[i] = x_in.T @ grad
            dbs[i] = grad.sum(axis=0, keepdims=True)
            grad = grad @ self.weights[i].T
        return grad, dws, dbs


def run_1f1b_step(
    stages: list[PipelineStage],
    microbatches: list[tuple[np.ndarray, np.ndarray]],
    loss_and_grad: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]],
    p2p_group: CollectiveGroup | None = None,
) -> dict:
    """Execute one full 1F1B step across P stages and M microbatches.

    Accumulates exact mean gradients across all M microbatches while bounding
    peak stored activations per stage to (P - stage_id) microbatches instead of M.
    """
    num_stages = len(stages)
    num_mb = len(microbatches)
    schedules = schedule_1f1b(num_stages, num_mb)
    fabric = p2p_group or CollectiveGroup(num_stages)

    # Track in-flight saved activations per stage to verify 1F1B memory bound.
    saved: list[dict[int, list]] = [{} for _ in range(num_stages)]
    peak_in_flight = [0] * num_stages
    # Inter-stage queues: fwd_buf[stage][mb], bwd_buf[stage][mb]
    fwd_buf: list[dict[int, np.ndarray]] = [{} for _ in range(num_stages)]
    bwd_buf: list[dict[int, np.ndarray]] = [{} for _ in range(num_stages)]
    for mb_idx, (x_mb, _) in enumerate(microbatches):
        fwd_buf[0][mb_idx] = x_mb

    acc_dw = [[np.zeros_like(w) for w in st.weights] for st in stages]
    acc_db = [[np.zeros_like(b) for b in st.biases] for st in stages]
    losses = [0.0] * num_mb

    # Event-driven execution respecting every stage's 1F1B schedule order.
    cursors = [0] * num_stages
    total_actions = sum(len(sc) for sc in schedules)
    executed = 0
    while executed < total_actions:
        progressed = False
        for s in range(num_stages):
            if cursors[s] >= len(schedules[s]):
                continue
            act = schedules[s][cursors[s]]
            mb = act.microbatch
            if act.kind == "F":
                if mb not in fwd_buf[s]:
                    continue
                x_in = fwd_buf[s].pop(mb)
                y_out, cache = stages[s].forward_microbatch(x_in)
                saved[s][mb] = cache
                peak_in_flight[s] = max(peak_in_flight[s], len(saved[s]))
                if s + 1 < num_stages:
                    fwd_buf[s + 1][mb] = fabric.p2p_transfer(y_out)
                else:
                    loss_val, dloss = loss_and_grad(y_out, microbatches[mb][1])
                    losses[mb] = loss_val
                    bwd_buf[s][mb] = dloss / num_mb
                cursors[s] += 1
                executed += 1
                progressed = True
            else:
                if mb not in bwd_buf[s]:
                    continue
                dy = bwd_buf[s].pop(mb)
                cache = saved[s].pop(mb)
                dx, dws, dbs = stages[s].backward_microbatch(dy, cache)
                for i in range(len(dws)):
                    acc_dw[s][i] += dws[i]
                    acc_db[s][i] += dbs[i]
                if s > 0:
                    bwd_buf[s - 1][mb] = fabric.p2p_transfer(dx)
                cursors[s] += 1
                executed += 1
                progressed = True
        if not progressed:
            raise RuntimeError("1F1B schedule deadlock")

    bubble_fraction = (num_stages - 1) / (num_mb + num_stages - 1)
    return dict(
        loss=float(np.mean(losses)),
        dw=acc_dw,
        db=acc_db,
        peak_in_flight=peak_in_flight,
        bubble_fraction=bubble_fraction,
        p2p_bytes=fabric.stats.bytes_transferred,
        p2p_calls=fabric.stats.p2p_calls,
    )


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise ConnectionError("Peer closed TCP collective socket")
        got += chunk
    return bytes(buf)


class P2PChannel:
    """Persistent TCP point-to-point channel carrying binary YGT1 tensor frames."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.comm_seconds = 0.0
        self._send_lock = threading.Lock()
        self._send_queue: queue.Queue | None = None
        self._send_thread: threading.Thread | None = None
        self._send_err: Exception | None = None

    def _ensure_async_sender(self) -> queue.Queue:
        if self._send_queue is None:
            q: queue.Queue = queue.Queue()
            self._send_queue = q

            def _worker() -> None:
                while True:
                    item = q.get()
                    if item is None:
                        q.task_done()
                        break
                    tensors, metadata, tag, dtype = item
                    try:
                        if self._send_err is None:
                            self._send_bundle_sync(
                                tensors, metadata, tag=tag, dtype=dtype
                            )
                    except Exception as exc:
                        self._send_err = exc
                    finally:
                        q.task_done()

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            self._send_thread = t
        return self._send_queue

    def flush_sends(self) -> None:
        """Wait for all queued async sends to hit the wire and raise any error."""
        if self._send_queue is not None:
            self._send_queue.join()
        if self._send_err is not None:
            err = self._send_err
            self._send_err = None
            raise err

    @classmethod
    def listen_accept(cls, host: str, port: int, *, timeout: float = 30.0) -> P2PChannel:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.settimeout(timeout)
        srv.bind((host, port))
        srv.listen(1)
        try:
            conn, _ = srv.accept()
            conn.settimeout(timeout)
            return cls(conn)
        finally:
            srv.close()

    @classmethod
    def connect(cls, host: str, port: int, *, timeout: float = 30.0, retries: int = 40) -> P2PChannel:
        deadline = time.monotonic() + timeout
        last_err: Exception | None = None
        for _ in range(retries):
            try:
                sock = socket.create_connection((host, port), timeout=min(5.0, timeout))
                sock.settimeout(timeout)
                return cls(sock)
            except OSError as exc:
                last_err = exc
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
        raise ConnectionError(f"Failed to connect to {host}:{port}: {last_err}")

    def _send_bundle_sync(
        self,
        tensors: dict[str, np.ndarray],
        metadata: dict | None = None,
        *,
        tag: int = 0,
        dtype: str = "f32le",
    ) -> None:
        t0 = time.perf_counter()
        orig_shapes: dict[str, list[int]] = {}
        payload: dict[str, np.ndarray] = {}
        dtypes: dict[str, str] = {}
        for k, arr_in in tensors.items():
            orig_shapes[k] = list(np.asarray(arr_in).shape)
            arr = np.asarray(arr_in, dtype=np.float64)
            if arr.ndim == 0:
                arr = arr.reshape(1, 1)
            elif arr.ndim == 1:
                arr = arr.reshape(1, -1)
            payload[k] = arr
            dtypes[k] = dtype
        meta = dict(metadata or {})
        meta["tag"] = int(tag)
        meta["orig_shapes"] = orig_shapes
        media_type, frame = tensor_transport.encode_http(
            meta, payload, dtypes=dtypes
        )
        is_stream = 1 if media_type == tensor_transport.CONTENT_TYPE_STREAM else 0
        with self._send_lock:
            self.sock.sendall(struct.pack("<BI", is_stream, len(frame)) + frame)
            self.bytes_sent += 5 + len(frame)
            self.comm_seconds += time.perf_counter() - t0

    def send_bundle(
        self,
        tensors: dict[str, np.ndarray],
        metadata: dict | None = None,
        *,
        tag: int = 0,
        dtype: str = "f32le",
        async_send: bool = False,
    ) -> None:
        """Send a named tensor dict + metadata in a single YGT1 frame (or chunked stream)."""
        if async_send:
            copied = {k: np.array(v, copy=True) for k, v in tensors.items()}
            self._ensure_async_sender().put(
                (copied, dict(metadata or {}), int(tag), str(dtype))
            )
            return
        self.flush_sends()
        self._send_bundle_sync(tensors, metadata, tag=tag, dtype=dtype)

    def recv_bundle(
        self, *, expected_tag: int | None = None
    ) -> tuple[dict, dict[str, np.ndarray]]:
        """Receive a named tensor dict + metadata sent by ``send_bundle``."""
        t0 = time.perf_counter()
        is_stream, length = struct.unpack("<BI", _recv_exact(self.sock, 5))
        frame = _recv_exact(self.sock, length)
        media_type = (
            tensor_transport.CONTENT_TYPE_STREAM
            if is_stream
            else tensor_transport.CONTENT_TYPE
        )
        meta, tensors = tensor_transport.decode_http(media_type, frame)
        if expected_tag is not None and meta.get("tag") != int(expected_tag):
            raise ValueError(f"Expected tag {expected_tag}, got {meta.get('tag')}")
        self.bytes_recv += 5 + length
        self.comm_seconds += time.perf_counter() - t0
        orig_shapes = meta.get("orig_shapes") or {}
        out: dict[str, np.ndarray] = {}
        for k, arr in tensors.items():
            sh = orig_shapes.get(k)
            out[k] = arr.reshape(sh) if sh is not None else arr
        return meta, out

    def send(self, tensor: np.ndarray, *, tag: int = 0, dtype: str = "f64le") -> None:
        self.flush_sends()
        t0 = time.perf_counter()
        arr = np.asarray(tensor, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        frame = tensor_transport.encode(
            {"tag": int(tag), "orig_shape": list(tensor.shape)},
            {"t": arr},
            dtypes={"t": dtype},
        )
        with self._send_lock:
            self.sock.sendall(struct.pack("<I", len(frame)) + frame)
            self.bytes_sent += 4 + len(frame)
            self.comm_seconds += time.perf_counter() - t0

    def recv(self, *, expected_tag: int | None = None) -> np.ndarray:
        t0 = time.perf_counter()
        length = struct.unpack("<I", _recv_exact(self.sock, 4))[0]
        frame = _recv_exact(self.sock, length)
        meta, tensors = tensor_transport.decode(frame)
        if expected_tag is not None and meta.get("tag") != int(expected_tag):
            raise ValueError(f"Expected tag {expected_tag}, got {meta.get('tag')}")
        self.bytes_recv += 4 + length
        self.comm_seconds += time.perf_counter() - t0
        arr = tensors["t"]
        orig_shape = meta.get("orig_shape")
        return arr.reshape(orig_shape) if orig_shape else arr

    def close(self) -> None:
        if self._send_queue is not None:
            try:
                self._send_queue.put(None)
                if self._send_thread is not None:
                    self._send_thread.join(timeout=5.0)
            except Exception:
                pass
        try:
            self.sock.close()
        except OSError:
            pass


class NetworkCollectiveGroup:
    """Real multi-process / LAN ring collectives over persistent TCP YGT1 sockets."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        left: P2PChannel | None,
        right: P2PChannel | None,
        *,
        dtype: str = "f64le",
    ):
        self.rank = rank
        self.world_size = world_size
        self.left = left
        self.right = right
        self.dtype = dtype
        self.stats = CollectiveStats()

    @classmethod
    def create_ring(
        cls,
        rank: int,
        peers: list[tuple[str, int]],
        *,
        bind_host: str = "0.0.0.0",
        dtype: str = "f64le",
        timeout: float = 30.0,
    ) -> NetworkCollectiveGroup:
        """Connect rank into a bidirectional ring: left=(r-1)%P, right=(r+1)%P."""
        world = len(peers)
        if world == 1:
            return cls(0, 1, None, None, dtype=dtype)
        my_port = peers[rank][1]
        right_host, right_port = peers[(rank + 1) % world]
        left_holder: list[P2PChannel] = []
        err_holder: list[Exception] = []

        def accept_left():
            try:
                left_holder.append(
                    P2PChannel.listen_accept(bind_host, my_port, timeout=timeout)
                )
            except Exception as exc:
                err_holder.append(exc)

        t = threading.Thread(target=accept_left, daemon=True)
        t.start()
        right = P2PChannel.connect(right_host, right_port, timeout=timeout)
        t.join(timeout)
        if err_holder:
            right.close()
            raise err_holder[0]
        if not left_holder:
            right.close()
            raise TimeoutError("Timed out accepting left ring peer")
        return cls(rank, world, left_holder[0], right, dtype=dtype)

    def _ring_exchange(self, send_arr: np.ndarray, tag: int) -> np.ndarray:
        """Simultaneously send to right neighbor and receive from left neighbor."""
        err_holder: list[Exception] = []

        def do_send():
            try:
                self.right.send(send_arr, tag=tag, dtype=self.dtype)
            except Exception as exc:
                err_holder.append(exc)

        t = threading.Thread(target=do_send, daemon=True)
        t.start()
        recv_arr = self.left.recv(expected_tag=tag)
        t.join()
        if err_holder:
            raise err_holder[0]
        return recv_arr

    def reduce_scatter(self, tensor: np.ndarray, *, op: str = "sum") -> np.ndarray:
        flat = np.asarray(tensor, dtype=np.float64).ravel()
        if self.world_size == 1:
            return flat.copy()
        chunks = [c.copy() for c in np.array_split(flat, self.world_size)]
        for step in range(self.world_size - 1):
            send_idx = (self.rank - step) % self.world_size
            recv_idx = (self.rank - step - 1) % self.world_size
            incoming = self._ring_exchange(chunks[send_idx], tag=1000 + step)
            chunks[recv_idx] = chunks[recv_idx] + incoming.ravel()
        out = chunks[(self.rank + 1) % self.world_size]
        if op == "mean":
            out = out / self.world_size
        self.stats.reduce_scatter_calls += 1
        self.stats.bytes_transferred = self.right.bytes_sent + self.left.bytes_recv
        return out

    def all_gather(self, shard: np.ndarray, full_shape: tuple[int, ...]) -> np.ndarray:
        if self.world_size == 1:
            return np.asarray(shard, dtype=np.float64).reshape(full_shape).copy()
        total = int(np.prod(full_shape))
        # Match np.array_split sizes for every rank
        dummy_splits = np.array_split(np.empty(total), self.world_size)
        chunks = [np.empty(len(s), dtype=np.float64) for s in dummy_splits]
        my_idx = (self.rank + 1) % self.world_size
        chunks[my_idx] = np.asarray(shard, dtype=np.float64).ravel().copy()
        for step in range(self.world_size - 1):
            send_idx = (my_idx - step) % self.world_size
            recv_idx = (my_idx - step - 1) % self.world_size
            incoming = self._ring_exchange(chunks[send_idx], tag=2000 + step)
            chunks[recv_idx] = incoming.ravel()
        self.stats.all_gather_calls += 1
        self.stats.bytes_transferred = self.right.bytes_sent + self.left.bytes_recv
        return np.concatenate(chunks).reshape(full_shape)

    def all_reduce(self, tensor: np.ndarray, *, op: str = "sum") -> np.ndarray:
        if self.world_size == 1:
            return np.asarray(tensor, dtype=np.float64).copy()
        shard = self.reduce_scatter(tensor, op=op)
        full = self.all_gather(shard, tensor.shape)
        self.stats.all_reduce_calls += 1
        return full

    def close(self) -> None:
        if self.left:
            self.left.close()
        if self.right:
            self.right.close()

