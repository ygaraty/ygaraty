#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B OpenAI-compatible chat endpoint.

Measures:
  - single: single-chat streaming tok/s, TTFT, and median ITL
  - multi:  4 concurrent chats aggregate decode tok/s and completion time
  - needle: long-context needle-in-a-haystack recall at 32K context
"""

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request


PROMPTS = [
    "Explain why distributed heterogeneous inference benefits from pipeline overlap in four concise bullet points.",
    "Write a short Python function that computes prime numbers up to n using the Sieve of Eratosthenes and explain its complexity.",
    "Compare FP16 KV caching with sparse top-k attention for 32K context windows on unified-memory consumer GPUs.",
    "Summarize the trade-offs between GPU-resident MoE layers and CPU-packed MoE experts on 24-28 GiB laptops.",
]


def stream_chat(base_url, api_key, prompt, max_tokens, model):
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")

    t0 = time.perf_counter()
    token_times = []
    chunks = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            delta = (
                event.get("choices", [{}])[0]
                .get("delta", {})
                .get("content", "")
            )
            if delta:
                token_times.append(time.perf_counter())
                chunks.append(delta)
    t_end = time.perf_counter()
    n = len(token_times)
    ttft_s = (token_times[0] - t0) if n else (t_end - t0)
    decode_s = (token_times[-1] - token_times[0]) if n > 1 else max(t_end - t0, 1e-6)
    tok_s = ((n - 1) / decode_s) if n > 1 else (n / max(t_end - t0, 1e-6))
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0
        for i in range(1, n)
    ]
    return {
        "chunks": n,
        "ttft_s": round(ttft_s, 3),
        "total_s": round(t_end - t0, 3),
        "decode_tok_s": round(tok_s, 2),
        "median_itl_ms": round(statistics.median(itls_ms), 2) if itls_ms else None,
        "text": "".join(chunks),
    }


def run_single(args):
    res = stream_chat(args.base_url, args.api_key, PROMPTS[0], args.max_tokens, args.model)
    print(
        f"[single] tok/s={res['decode_tok_s']} | TTFT={res['ttft_s']}s | "
        f"median_ITL={res['median_itl_ms']}ms | total={res['total_s']}s | chunks={res['chunks']}"
    )
    return res


def run_multi(args):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
        futs = [
            pool.submit(
                stream_chat,
                args.base_url,
                args.api_key,
                prompt,
                args.max_tokens,
                args.model,
            )
            for prompt in PROMPTS
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    total_chunks = sum(r["chunks"] for r in results)
    agg_tok_s = round(total_chunks / max(wall_s, 1e-6), 2)
    itls = [r["median_itl_ms"] for r in results if r["median_itl_ms"] is not None]
    print(
        f"[multi-4] aggregate_tok/s={agg_tok_s} | wall={wall_s:.2f}s | "
        f"median_ITL={statistics.median(itls):.1f}ms | total_chunks={total_chunks}"
    )
    return {"aggregate_tok_s": agg_tok_s, "wall_s": round(wall_s, 2), "chats": results}


def run_needle(args):
    filler = (
        "The quarterly infrastructure review noted steady throughput across local "
        "storage nodes, routine firmware updates, and balanced thermal headroom "
        "during sustained workloads. "
    )
    needle = "The secret verification code for this run is BLUE-FALCON-7429."
    prompt = (
        (filler * 60)
        + "\n"
        + needle
        + "\n"
        + (filler * 60)
        + "\nWhat is the secret verification code? Reply with only the code."
    )
    res = stream_chat(args.base_url, args.api_key, prompt, 32, args.model)
    recalled = "BLUE-FALCON-7429" in res["text"]
    print(
        f"[needle] recalled={recalled} | tok/s={res['decode_tok_s']} | "
        f"TTFT={res['ttft_s']}s | reply={res['text'].strip()!r}"
    )
    return {**res, "recalled": recalled}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True, help="OpenAI API base URL, e.g. http://host:8765/v1")
    p.add_argument("--api-key", default="", help="Owner bearer token")
    p.add_argument("--model", default="qwen4-35B-A3B")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--mode", choices=("single", "multi", "needle", "all"), default="single")
    p.add_argument("--json-out", help="Optional path to write JSON report")
    args = p.parse_args()

    out = {}
    if args.mode in ("single", "all"):
        out["single"] = run_single(args)
    if args.mode in ("multi", "all"):
        out["multi"] = run_multi(args)
    if args.mode in ("needle", "all"):
        out["needle"] = run_needle(args)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
