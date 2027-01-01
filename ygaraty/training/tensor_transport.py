"""Bounded YGT1 frames: JSON header and little-endian f64 tensors.

No pickle, base64 or JSON tensor arrays. SHA-256 covers the tensor payload;
authentication belongs to the private-LAN HTTP transport.
"""

import hashlib
import json
import struct

import numpy as np

MAX_FRAME = 64 * 1024 * 1024
MAX_STREAM = 512 * 1024 * 1024
MAX_HEADER = 4 * 1024 * 1024
CONTENT_TYPE = "application/vnd.ygaraty.tensor"
CONTENT_TYPE_STREAM = "application/vnd.ygaraty.tensor-stream"


_DTYPES = {"f64le": ("<f8", 8), "f32le": ("<f4", 4), "f16le": ("<f2", 2)}


def encode(metadata, tensors=None, *, dtypes=None):
    chunks, entries = [], []
    dtypes = dtypes or {}
    for name, value in (tensors or {}).items():
        dtype_name = dtypes.get(name, "f64le")
        if dtype_name not in _DTYPES:
            raise ValueError(f"Unsupported tensor dtype: {dtype_name}")
        np_dtype, _ = _DTYPES[dtype_name]
        array = np.asarray(value, dtype=np_dtype, order="C")
        if not isinstance(name, str) or not name or array.ndim != 2:
            raise ValueError("Expected named rank-two tensors")
        if min(array.shape) < 1 or not np.isfinite(array).all():
            raise ValueError("Invalid tensor shape or values")
        chunks.append(array.tobytes())
        entries.append(
            dict(name=name, shape=list(array.shape), dtype=dtype_name)
        )
    payload = b"".join(chunks)
    header = json.dumps(
        dict(
            metadata=metadata,
            tensors=entries,
            sha256=hashlib.sha256(payload).hexdigest(),
        ),
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(header) > MAX_HEADER or 8 + len(header) + len(payload) > MAX_FRAME:
        raise ValueError("Tensor frame too large")
    return b"YGT1" + struct.pack("<I", len(header)) + header + payload


def decode(frame):
    if not 8 <= len(frame) <= MAX_FRAME or frame[:4] != b"YGT1":
        raise ValueError("Invalid tensor frame")
    size = struct.unpack_from("<I", frame, 4)[0]
    if not 1 <= size <= MAX_HEADER or 8 + size > len(frame):
        raise ValueError("Invalid tensor header")
    header = json.loads(frame[8 : 8 + size])
    if not isinstance(header, dict):
        raise ValueError("Invalid tensor header")
    payload = memoryview(frame)[8 + size :]
    if hashlib.sha256(payload).hexdigest() != header.get("sha256"):
        raise ValueError("Tensor checksum mismatch")
    if not isinstance(header.get("metadata"), dict):
        raise ValueError("Invalid metadata")
    entries = header.get("tensors")
    if not isinstance(entries, list):
        raise ValueError("Invalid tensor index")
    tensors, offset = {}, 0
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Invalid tensor descriptor")
        name, shape = item.get("name"), item.get("shape")
        dtype_name = item.get("dtype")
        if (
            not isinstance(name, str)
            or not name
            or name in tensors
            or dtype_name not in _DTYPES
            or not isinstance(shape, list)
            or len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)
        ):
            raise ValueError("Invalid tensor descriptor")
        np_dtype, itemsize = _DTYPES[dtype_name]
        count = shape[0] * shape[1]
        end = offset + count * itemsize
        if end > len(payload):
            raise ValueError("Truncated tensor")
        value = (
            np.frombuffer(payload[offset:end], dtype=np_dtype)
            .reshape(shape)
            .astype(np.float64, copy=True)
        )
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite tensor")
        tensors[name], offset = value, end
    if offset != len(payload):
        raise ValueError("Trailing tensor bytes")
    return header["metadata"], tensors


def encode_chunked(metadata, tensors, *, dtypes=None, max_chunk_bytes=MAX_FRAME - 1024 * 1024):
    """Split large models (>64 MiB, e.g. 30M-100M+ params) into bounded YGT1 frames."""
    dtypes = dtypes or {}
    chunks, cur, cur_bytes = [], {}, 0
    for name, value in tensors.items():
        dtype_name = dtypes.get(name, "f64le")
        _, itemsize = _DTYPES[dtype_name]
        arr = np.asarray(value)
        nbytes = arr.size * itemsize
        if cur and cur_bytes + nbytes > max_chunk_bytes:
            chunks.append(cur)
            cur, cur_bytes = {}, 0
        cur[name] = value
        cur_bytes += nbytes
    if cur or not chunks:
        chunks.append(cur)
    total = len(chunks)
    return [
        encode(
            dict(metadata, _chunk=i, _chunks=total),
            chunk,
            dtypes={k: dtypes.get(k, "f64le") for k in chunk},
        )
        for i, chunk in enumerate(chunks)
    ]


def decode_chunked(frames):
    """Reassemble tensors from a list of chunked YGT1 frames."""
    merged = {}
    meta_out = None
    for idx, frame in enumerate(frames):
        meta, tensors = decode(frame)
        if meta.get("_chunk") != idx or meta.get("_chunks") != len(frames):
            raise ValueError("Chunked YGT1 frame index mismatch")
        if meta_out is None:
            meta_out = {k: v for k, v in meta.items() if k not in ("_chunk", "_chunks")}
        merged.update(tensors)
    return meta_out or {}, merged


def encode_stream(
    metadata,
    tensors=None,
    *,
    dtypes=None,
    max_chunk_bytes=MAX_FRAME - 1024 * 1024,
) -> bytes:
    """Encode arbitrarily large (>64 MiB) tensor payloads as a length-prefixed YGT1 stream."""
    frames = encode_chunked(
        metadata, tensors or {}, dtypes=dtypes, max_chunk_bytes=max_chunk_bytes
    )
    parts = [struct.pack("!I", len(frames))]
    total = 4
    for fr in frames:
        parts.append(struct.pack("!I", len(fr)))
        parts.append(fr)
        total += 4 + len(fr)
    if total > MAX_STREAM:
        raise ValueError("Tensor stream exceeds maximum size")
    return b"".join(parts)


def decode_stream(data: bytes):
    """Decode a length-prefixed YGT1 chunk stream produced by ``encode_stream``."""
    if not 4 <= len(data) <= MAX_STREAM:
        raise ValueError("Invalid tensor stream size")
    (n_frames,) = struct.unpack_from("!I", data, 0)
    if n_frames < 1 or n_frames > 1024:
        raise ValueError("Invalid tensor stream frame count")
    offset = 4
    frames = []
    for _ in range(n_frames):
        if offset + 4 > len(data):
            raise ValueError("Truncated tensor stream frame length")
        (flen,) = struct.unpack_from("!I", data, offset)
        offset += 4
        if flen < 8 or offset + flen > len(data):
            raise ValueError("Truncated tensor stream frame payload")
        frames.append(data[offset : offset + flen])
        offset += flen
    if offset != len(data):
        raise ValueError("Trailing bytes in tensor stream")
    return decode_chunked(frames)


def encode_http(
    metadata,
    tensors=None,
    *,
    dtypes=None,
    max_chunk_bytes=MAX_FRAME - 1024 * 1024,
) -> tuple[str, bytes]:
    """Encode as single YGT1 frame when <= MAX_FRAME, else chunked YGT1 stream."""
    tensors = tensors or {}
    dtypes = dtypes or {}
    est = sum(
        np.asarray(v).size * _DTYPES.get(dtypes.get(k, "f64le"), ("<f8", 8))[1]
        for k, v in tensors.items()
    )
    if est <= max_chunk_bytes:
        try:
            return CONTENT_TYPE, encode(metadata, tensors, dtypes=dtypes)
        except ValueError:
            pass
    return CONTENT_TYPE_STREAM, encode_stream(
        metadata, tensors, dtypes=dtypes, max_chunk_bytes=max_chunk_bytes
    )


def decode_http(content_type: str, data: bytes):
    """Decode either single-frame YGT1 or chunked YGT1 HTTP stream."""
    if content_type.startswith(CONTENT_TYPE_STREAM):
        return decode_stream(data)
    return decode(data)


def recv_exact(sock, n: int) -> bytes:
    """Read exactly `n` bytes from a blocking TCP socket."""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:], n - got)
        if chunk == 0:
            raise EOFError("Peer closed TCP socket")
        got += chunk
    return bytes(buf)


def send_chunked_msg(
    sock,
    meta: dict,
    tensors: dict[str, np.ndarray],
    *,
    wire_dtype: str = "f32le",
) -> int:
    """Send a chunked YGT1 message over TCP with big-endian length framing."""
    frames = encode_chunked(
        meta, tensors, dtypes={k: wire_dtype for k in tensors}
    )
    sock.sendall(struct.pack("!I", len(frames)))
    total = 4
    for fr in frames:
        sock.sendall(struct.pack("!I", len(fr)))
        sock.sendall(fr)
        total += 4 + len(fr)
    return total


def recv_chunked_msg(sock) -> tuple[dict, dict[str, np.ndarray], int]:
    """Receive a chunked YGT1 message sent by `send_chunked_msg`."""
    (n_frames,) = struct.unpack("!I", recv_exact(sock, 4))
    frames: list[bytes] = []
    total = 4
    for _ in range(n_frames):
        (flen,) = struct.unpack("!I", recv_exact(sock, 4))
        frames.append(recv_exact(sock, flen))
        total += 4 + flen
    meta, tensors = decode_chunked(frames)
    return meta, tensors, total


def rpc_call(
    host: str,
    port: int,
    req_meta: dict,
    req_tensors: dict[str, np.ndarray],
    *,
    wire_dtype: str = "f32le",
    timeout: float = 120.0,
    retries: int = 12,
) -> tuple[dict, dict[str, np.ndarray], int, int]:
    """Fresh-socket-per-RPC chunked YGT1 call (resilient to Wi-Fi idle stalls)."""
    import socket
    import time

    last_err: Exception | None = None
    for attempt in range(retries):
        sock = None
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(timeout)
            tx = send_chunked_msg(sock, req_meta, req_tensors, wire_dtype=wire_dtype)
            resp_meta, resp_tensors, rx = recv_chunked_msg(sock)
            return resp_meta, resp_tensors, tx, rx
        except (OSError, EOFError) as exc:
            last_err = exc
            time.sleep(min(5.0, 0.5 * (attempt + 1)))
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    raise ConnectionError(
        f"RPC {req_meta.get('type')} to {host}:{port} failed: {last_err}"
    )
