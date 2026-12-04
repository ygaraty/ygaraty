"""Qwen4's host-side n-gram lookup and residual math.

GGUF hash constants remain integers: conversion through float32 changes row
indices. The table is read with pread, never copied wholesale or sent to a GPU.
Each conversation owns its NgramHistory; the bounded row cache can be shared.
Equations follow llama.cpp 7a7142b20f012d06e9a351e3ab0bc9b6553b9475,
src/models/qwen4exp.cpp. No upstream source is vendored here.
"""

from collections import OrderedDict
from dataclasses import dataclass
import os
import threading

import numpy as np

from .moe_gguf import rms_norm


@dataclass(frozen=True)
class NgramConfig:
    multipliers: tuple[int, ...]
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]
    heads_per_ngram: int
    eos: int

    def __post_init__(self):
        n = len(self.multipliers)
        if n < 2 or self.heads_per_ngram < 1:
            raise ValueError("Invalid PLE n-gram geometry")
        if len(self.offsets) != (n - 1) * self.heads_per_ngram or len(
            self.sizes
        ) != len(self.offsets):
            raise ValueError("Incomplete PLE head metadata")
        if any(
            type(x) is not int or not 0 <= x < 2**64 for x in self.multipliers
        ):
            raise ValueError("PLE multipliers must be uint64 integers")
        if any(
            type(o) is not int
            or type(s) is not int
            or o < 0
            or s <= 0
            or o + s > 2**31
            for o, s in zip(self.offsets, self.sizes)
        ):
            raise ValueError("PLE row ranges must fit int32")

    @classmethod
    def from_header(cls, header):
        return cls(
            tuple(header.get("ple.layer_multipliers")),
            tuple(header.get("ple.head_offsets")),
            tuple(header.get("ple.head_vocab_sizes")),
            header.get("ple.heads_per_ngram"),
            header.get("ple.eos_token_id"),
        )


class NgramHistory:
    def __init__(self, config: NgramConfig):
        self.config = config
        self.reset()

    def reset(self):
        self.previous = []

    def rows(self, tokens):
        c = self.config
        tokens = list(tokens)
        if any(
            not isinstance(t, (int, np.integer)) or t < 0 or t >= 2**31
            for t in tokens
        ):
            raise ValueError("PLE requires nonnegative int32 token IDs")
        result = np.empty((len(tokens), len(c.offsets)), dtype=np.int32)
        for i, token in enumerate(tokens):
            context, cut = [int(token)], False
            for j in range(len(c.multipliers) - 1):
                t = self.previous[-1 - j] if j < len(self.previous) else c.eos
                cut = cut or t == c.eos
                context.append(c.eos if cut else t)
            mixed = (context[0] * c.multipliers[0]) & (2**64 - 1)
            for j in range(1, len(context)):
                mixed ^= (context[j] * c.multipliers[j]) & (2**64 - 1)
                for g in range(c.heads_per_ngram):
                    h = (j - 1) * c.heads_per_ngram + g
                    result[i, h] = mixed % c.sizes[h] + c.offsets[h]
            self.previous = (self.previous + [int(token)])[
                -(len(c.multipliers) - 1) :
            ]
        return result


class DiskRows:
    """Bounded, thread-safe decoded-row LRU backed by a packed GGUF tensor.

    Only requested rows are read. Cache accounting counts float32 payload bytes;
    Python container overhead is additional. close() releases the file and cache.
    """

    def __init__(self, path, tensor, *, cache_bytes=16 << 20):
        if len(tensor.shape) != 2 or cache_bytes < 0:
            raise ValueError(
                "A row table and nonnegative cache budget are required"
            )
        if tensor.shape[-1] <= 0 or tensor.row_bytes <= 0:
            raise ValueError("Invalid row width")
        self.tensor = tensor
        self.capacity = cache_bytes // (tensor.shape[-1] * 4)
        self.cache = OrderedDict()
        self.lock = threading.RLock()
        self.fd = os.open(path, os.O_RDONLY)
        self.bytes_read = 0
        if os.fstat(self.fd).st_size < tensor.offset + tensor.nbytes:
            self.close()
            raise ValueError("Truncated GGUF table")

    def close(self):
        with self.lock:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            self.cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def read(self, indices):
        from .qwen35_gguf import Tensor

        ids = np.asarray(indices)
        if (
            ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= self.tensor.shape[0])
        ):
            raise ValueError("PLE row outside table")
        width = self.tensor.shape[-1]
        output = np.empty((ids.size, width), np.float32)
        with self.lock:
            if self.fd is None:
                raise ValueError("Row table is closed")
            for i, index in enumerate(ids.flat):
                key = int(index)
                if key in self.cache:
                    value = self.cache[key]
                    self.cache.move_to_end(key)
                else:
                    raw = os.pread(
                        self.fd,
                        self.tensor.row_bytes,
                        self.tensor.offset + key * self.tensor.row_bytes,
                    )
                    if len(raw) != self.tensor.row_bytes:
                        raise ValueError("Truncated GGUF row")
                    self.bytes_read += len(raw)
                    value = Tensor(
                        self.tensor.name,
                        self.tensor.kind,
                        (1, width),
                        np.frombuffer(raw, np.uint8),
                    ).dequantize()[0]
                    if self.capacity:
                        self.cache[key] = value
                        if len(self.cache) > self.capacity:
                            self.cache.popitem(last=False)
                output[i] = value
        return output.reshape((*ids.shape, width))


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def hc_mix(x, norm, down, up, inject=None, *, eps=1e-6):
    """[tokens, streams, hidden] -> mixed stream and raw injection gates.

    down/up use [output, input] layout. For a merged down+inject matrix,
    callers split its rows before passing them here (no weight copy needed).
    """
    streams = x.shape[-2]
    normalized = rms_norm(x, norm, eps)
    flat = normalized.reshape(len(x), -1)
    low = (flat @ down.T) / streams
    gates = ((low * sigmoid(low)) @ up.T).reshape(x.shape)
    mixed = (normalized * sigmoid(gates)).mean(axis=-2)
    return mixed, None if inject is None else (flat @ inject.T) / streams


def hc_combine(residual, output, inject):
    return residual + output[:, None, :] * (2 * sigmoid(inject))[:, :, None]


def ple_forward(hidden, embeddings, weights, history, *, dilation=3, eps=1e-6):
    """PLE update and next convolution history; chunk boundaries preserve state."""
    t, streams, width = hidden.shape
    key = (embeddings @ weights["key"].T).reshape(t, streams, width)
    key = rms_norm(key, weights["norm_key"], eps)
    query = rms_norm(hidden, weights["norm_query"], eps)
    score = np.sum(key * query, axis=-1, keepdims=True) / np.sqrt(
        np.float32(width)
    )
    gate = sigmoid(np.sign(score) * np.sqrt(np.maximum(np.abs(score), 1e-6)))
    value = embeddings @ weights["value"].T
    gated = gate * value[:, None, :]
    normalized = rms_norm(gated, weights["norm_conv"], eps).reshape(t, -1)
    conv = weights["conv"].reshape(streams * width, -1)
    kernel = conv.shape[-1]
    length = (kernel - 1) * dilation
    if dilation < 1 or history.shape != (length, streams * width):
        raise ValueError("Invalid PLE convolution history")
    padded = np.concatenate((history, normalized))
    output = sum(
        padded[j * dilation : j * dilation + t] * conv[:, j]
        for j in range(kernel)
    )
    output = output * sigmoid(output)
    return hidden + gated + output.reshape(hidden.shape), padded[
        -length:
    ].copy() if length else padded[:0].copy()
