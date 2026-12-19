"""One loopback coordinator, ordered native stages and two-way SSH pipes."""

import contextlib
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import daemon, remotes
from .model_registry import load
from .split_peer import CHUNK, blocks
from .status_command import fetch_status

MODELS = ("qwen3.8-27b", "qwen3-coder-30b", "inkling-2-mini")


def validate(args):
    if getattr(args, "mode", "auto") == "vision":
        raise ValueError("Vision is unavailable for managed SSH splits")
    if args.model not in MODELS:
        raise ValueError("Native split runs support " + " and ".join(MODELS))
    record = load().models[args.model]
    count = len(args.remote)
    if count > 26 or len(set(args.remote)) != count:
        raise ValueError("Choose 2–26 distinct worker profiles in layer order")
    if (
        args.coordinator == "remote"
        or args.remote_model
        or args.bundle
        or args.bundle_url
        or args.checkpoint
        or args.workspace
        or args.lan
        or args.public
        or args.public_url
        or args.host != "127.0.0.1"
        or args.no_auth
        or args.save_config
        or args.prepare_only
        or args.contributors not in (1, count)
        or args.slots != 1
        or args.route not in ("auto", "relay")
        or args.backend != "auto"
        or args.speculative not in ("auto", "off")
    ):
        raise ValueError(
            "Use repeated --remote names with a local loopback coordinator, one chat slot and automatic native backends"
        )
    if args.quant not in (None, "auto", record.hf.quant):
        raise ValueError(
            f"Split runs require the registry quant {record.hf.quant}"
        )
    context = args.context if args.context is not None else 2048
    if not 1 <= args.port <= 65535 or not 1 <= context <= (
        32768 if record.family == "qwen3moe" else 16384
    ):
        raise ValueError("Invalid split context or port")
    tokens = args.generate if args.generate is not None else min(1024, context)
    if not 1 <= tokens <= context:
        raise ValueError("Output token limit must fit the context")
    bounds = None
    if args.splits and args.splits != "auto":
        bounds = [int(v) for v in args.splits.split(",")]
        if (
            len(bounds) != count + 1
            or bounds[0] != 0
            or bounds[-1] != record.layers
            or any(a >= b for a, b in zip(bounds, bounds[1:]))
        ):
            raise ValueError(
                f"Provide {count + 1} increasing --splits boundaries from 0 to {record.layers}"
            )
    if record.family == "inkling2":
        if count != 2 or bounds not in (None, [0, 18, 24]):
            raise ValueError(
                "Inkling-2-Mini requires two workers and --splits 0,18,24 to keep its loop together"
            )
        bounds = [0, 18, 24]
    return dict(
        model=args.model,
        workers=args.remote,
        context=context,
        tokens=tokens,
        repo=record.hf.repo,
        quant=record.hf.quant,
        size=record.hf.download_bytes,
        metadata=record.hf.metadata_repo,
        family=record.family,
        layers=record.layers,
        bounds=bounds,
    )


def source_index(reports, model):
    names = {model["repo"].lower(), model["repo"].split("/")[-1].lower()}
    for i, report in enumerate(reports):
        if any(
            row["name"].lower() in names
            and model["quant"] in row["quants"]
            and (
                row["quant_bytes"].get(model["quant"]) == model["size"]
                if "quant_bytes" in row
                else row["size_bytes"] >= model["size"]
            )
            for row in report["cached"]
        ):
            return i

    def capacity(i):
        report = reports[i]
        free = report["free_bytes"]
        cache = report.get("cache_free_bytes", free)
        # Keep space for metadata on the workspace volume.
        reserve = 256 << 20
        if report.get("shared_disk", True):
            return min(cache, free) - reserve
        return cache if free >= reserve else 0

    index = max(range(len(reports)), key=capacity)
    if capacity(index) < model["size"]:
        raise ValueError("No worker has space to fetch the source GGUF")
    return index


def budget(report, limit):
    gpu = report.get("gpu_gib")
    if not gpu and not limit:
        raise ValueError(
            "GPU memory unavailable. Specify --memory-gb per worker."
        )
    available = report.get("available_gib")
    small_apu = gpu and gpu <= 4 and report["backend"] == "vulkan"
    shared = report.get("shared_gib", 0)
    free = report.get("shared_free_gib")
    ram = report.get("available_ram_gib")
    if small_apu and shared > gpu and free is not None and ram is not None:
        # agent/vulkan_device.cpp allocates from the largest coherent heap.
        # Budget that heap alone. VRAM and GTT are not one contiguous pool.
        # Credit half of the shrinkable pool outside MemAvailable. This
        # increases only the host RAM allowance, never the GTT ceiling.
        if report.get("system") == "Linux":
            extra = report.get("gpu_reclaim_extra_gib") or 0
            ram += 0.5 * max(0, min(extra, report.get("gpu_reclaim_gib") or 0))
        gpu = min(free * 0.60, ram * 0.35)
    else:
        extra = shared / 8 if small_apu else 0
        if free is not None:
            extra = min(extra, free / 3)
        if ram is not None:
            extra = min(extra, ram / 4)
        if gpu:
            gpu += extra
            if available is not None:
                # The planner also reserves 12% and 256 MiB scratch.
                gpu = min(gpu, (available + extra) / 0.88)
    if limit is not None:
        if limit < 1:
            raise ValueError("--memory-gb must be positive")
        gpu = limit if gpu is None else min(gpu, limit)
    if not gpu:
        raise ValueError("No GPU memory available. Free GPU memory and retry.")
    return int(gpu * (1 << 30))


class PlacementError(ValueError):
    """The layer layout is valid but current worker budgets are too small."""


def resident_profile(header, model):
    from ygaraty.compiler.gguf_planner import extract_gguf_profile

    profile = extract_gguf_profile(header, context=model["context"])
    if profile.num_layers != model["layers"]:
        raise ValueError("Worker GGUF has unexpected geometry")
    if profile.family == "inkling2":
        cfg = header["config"]
        weights = header["tensors"]
        # Native Inkling uses one FP16 key/value pair per layer visit.
        kv = 4 * cfg["head_dim"] * cfg["kv_heads"] * model["context"]
        head = weights["output_res_query.weight"]["nbytes"]
        if "output.weight" not in weights:
            head += weights["token_embd.weight"]["nbytes"]
        profile = replace(
            profile,
            embed_bytes=profile.embed_bytes
            + weights["token_embd_norm.weight"]["nbytes"],
            head_bytes=profile.head_bytes + head,
            layers=tuple(
                replace(
                    layer,
                    kv_per_slot_bytes=kv
                    * (
                        cfg["passes"]
                        if cfg["loop_start"] <= layer.index < cfg["loop_end"]
                        else 1
                    ),
                )
                for layer in profile.layers
            ),
        )
    # Native split images keep all experts resident. Only active_weight_bytes
    # should scale with routed tokens, never the placement memory budget.
    if profile.experts > 1:
        profile = replace(
            profile,
            layers=tuple(
                replace(
                    layer,
                    trunk_bytes=layer.trunk_bytes + layer.moe_bytes,
                    moe_bytes=0,
                )
                for layer in profile.layers
            ),
        )
    return profile


def placement_error(header, model, budgets, stages):
    from ygaraty.compiler.gguf_planner import (
        WorkerProfile,
        plan_distributed_stages,
        usable_memory,
    )

    names = model.get("workers") or [chr(65 + i) for i in range(len(budgets))]
    details = []
    for stage, limit, name in zip(stages, budgets, names):
        details.append(
            f"{name} layers {stage.first}–{stage.last - 1} need "
            f"{stage.estimated_gpu_bytes / 2**30:.2f} GiB, "
            f"{usable_memory(limit) / 2**30:.2f} GiB usable"
        )
    workers = [WorkerProfile(value) for value in budgets]
    context = model["context"]
    hint = "Free GPU memory or add another --remote."
    if model.get("family") == "inkling2":
        return PlacementError(
            "Inkling split exceeds the GPU budget. "
            + ". ".join(details)
            + ". Free memory on the worker or reduce --context."
        )
    while context >= 64:
        if context != model["context"] or model["bounds"]:
            profile = resident_profile(header, dict(model, context=context))
            plan = plan_distributed_stages(profile, workers)
            if plan.fits_all:
                options = []
                if context != model["context"]:
                    options.append(f"--context {context}")
                    if model.get("tokens", 0) >= context:
                        options.append(f"--generate {context - 1}")
                if list(plan.bounds) != model["bounds"]:
                    options.append(
                        "--splits " + ",".join(map(str, plan.bounds))
                    )
                hint = "Try " + " ".join(options) + "."
                break
        context //= 2
    return PlacementError(
        (
            "Requested split exceeds the GPU budget. "
            if model["bounds"]
            else "No layer split fits the current GPU budgets. "
        )
        + ". ".join(details)
        + ". "
        + hint
    )


def placement(header, model, budgets, previous=None):
    from ygaraty.compiler.gguf_planner import (
        WorkerProfile,
        evaluate_stage,
        plan_distributed_stages,
    )

    profile = resident_profile(header, model)
    workers = [WorkerProfile(value) for value in budgets]
    bounds = model["bounds"]
    if bounds is None:
        # Keep cached stages on restart when they still fit current budgets.
        if previous and len(previous) == len(workers):
            candidate = [0]
            for i, pair in enumerate(previous):
                if not isinstance(pair, list) or len(pair) != 2:
                    break
                first, last = pair
                if not all(type(value) is int for value in pair):
                    break
                if (
                    first != candidate[-1]
                    or not first < last <= profile.num_layers
                ):
                    break
                stage = evaluate_stage(profile, workers[i], i, first, last)
                if not stage.fits_memory:
                    break
                candidate.append(last)
            else:
                if candidate[-1] == profile.num_layers:
                    return candidate
        plan = plan_distributed_stages(profile, workers)
        if not plan.fits_all:
            raise placement_error(header, model, budgets, plan.stages)
        return list(plan.bounds)
    stages = [
        evaluate_stage(profile, worker, i, bounds[i], bounds[i + 1])
        for i, worker in enumerate(workers)
    ]
    if not all(stage.fits_memory for stage in stages):
        raise placement_error(header, model, budgets, stages)
    return bounds


def ranges(header, first, last, size):
    tensors = header["tensors"]
    start = min(t["offset"] for t in tensors.values())
    result = [(0, start)]
    for name, t in tensors.items():
        match = re.match(r"blk\.(\d+)\.", name)
        if match:
            include = first <= int(match[1]) < last
        elif name == "token_embd_norm.weight":
            include = first == 0
        elif name == "token_embd.weight":
            include = first == 0 or (
                last == header["config"]["layers"]
                and "output.weight" not in tensors
            )
        else:
            include = last == header["config"]["layers"]
        if include:
            result.append((t["offset"], t["nbytes"]))
    result.sort()
    end = 0
    for offset, n in result:
        if offset < end or n <= 0 or offset + n > size:
            raise ValueError("Invalid GGUF tensor ranges")
        end = offset + n
    return result


@contextlib.contextmanager
def peer(profile, action, job):
    proc = subprocess.Popen(
        remotes.ssh(profile, split=True, downloads=action == "describe" and not job.get("preview")),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        proc.stdin.write(json.dumps(dict(job, action=action)).encode() + b"\n")
        proc.stdin.flush()
        if action != "receive":
            proc.stdin.close()
        yield proc
        code = proc.wait(timeout=30)
        if remotes.transport_lost(code):
            raise ConnectionError(f"SSH lost during {action}")
        if code:
            raise ValueError(
                f"Remote {action} failed. Check the worker log above."
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        proc.stdout.close()
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()


def query(profile, action, job, progress=None):
    with peer(profile, action, job) as proc:
        if progress:
            reply = bytearray()
            while chunk := proc.stdout.read1(65536):
                reply.extend(chunk)
                remotes.consume_downloads(reply, progress)
                if len(reply) > 16 << 20:
                    raise ValueError("Oversized worker response")
        else:
            reply = proc.stdout.read(16 << 20)
    if not reply:
        raise ValueError("Missing worker response")
    return json.loads(reply)


def prepare(profile, job, root):
    from .bundle_validation import validate_bundle
    from .distribution import compile_distribution

    with peer(profile, "prepare", job) as proc:
        files = json.loads(proc.stdout.readline(65536))
        if sum(files.values()) > 128 << 20:
            raise ValueError("Oversized metadata")
        for name, size in files.items():
            if (
                not re.fullmatch(
                    r"bundle\.json|tokenizer\.json|selftest/(?:input-\d+\.bin|expected-\d+\.npy)",
                    name,
                )
                or size < 0
            ):
                raise ValueError("Unexpected metadata file")
            path = root / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as out:
                for block in blocks(proc.stdout, size):
                    out.write(block)
    path = root / "bundle.json"
    data = json.loads(path.read_bytes())
    if [s["layers"] for s in data["stages"]] != [
        list(pair) for pair in zip(job["bounds"], job["bounds"][1:])
    ]:
        raise ValueError("Prepared stages do not match requested layer ranges")
    data["storage"] = {"backend": "worker"}
    for stage in data["stages"]:
        stage["fixture"]["wire"] = "f32"
        stage["manifest"].pop("plan", None)
    data["distribution_plan"] = compile_distribution(data["stages"])
    path.write_text(json.dumps(data))
    validate_bundle(path)
    return data


def preflight(profile, name, request, src):
    check = query(profile, "preflight", request)
    if check["path"]:
        return check["path"]
    candidate = check.get("candidate")
    if candidate and candidate["digest"] == query(src, "digest", request):
        return candidate["path"]
    request["skip"] = 0
    chunks = check.get("chunks")
    if chunks:
        expected = query(src, "chunks", dict(request, limit=len(chunks)))
        for saved, original in zip(chunks, expected):
            if saved != original:
                break
            request["skip"] += CHUNK
    required, free = check["space"]
    required -= request["skip"]
    if required > free:
        raise ValueError(
            f"{name} needs {required / 2**30:.2f} GiB for its stage, "
            f"{free / 2**30:.2f} GiB free. Free space or adjust --splits."
        )


def distribute(src, dst, job, progress):
    total = sum(n for _, n in job["ranges"])
    done = job.get("skip", 0)
    percent = done * 100 // total
    progress(
        f"transferring {percent}% · {(total - done) / 2**20:.1f} MiB remaining"
    )
    with (
        peer(dst, "receive", job) as receiver,
        peer(src, "send", job) as sender,
    ):
        last = time.monotonic()
        for data in blocks(sender.stdout, total - done):
            receiver.stdin.write(data)
            done += len(data)
            if (
                done * 100 // total >= percent + 5
                or time.monotonic() - last >= 15
            ):
                percent = done * 100 // total
                last = time.monotonic()
                progress(
                    f"transferring {percent}% · {(total - done) / 2**20:.1f} MiB remaining"
                )
        receiver.stdin.write(b"".join(blocks(sender.stdout, 32)))
        receiver.stdin.close()
        response = receiver.stdout.readline(8192)
    progress("transferred")
    return json.loads(response)


def transfer_stage(src, dst, name, job, progress):
    for attempt in range(4):
        try:
            if attempt:
                path = preflight(dst, name, job, src)
                if path:
                    progress("cached")
                    return path
            return distribute(src, dst, job, progress)
        except (ConnectionError, EOFError):
            if attempt == 3:
                raise ValueError(
                    f"{name} transfer interrupted. Retry with ygaraty restart."
                ) from None
            progress(f"transfer interrupted · retry {attempt + 1}/3")
            time.sleep(2 ** (attempt + 1))


def probe_workers(args, profiles):
    reports = []
    budgets = []
    for name, p in zip(args.remote, profiles):
        report = remotes.probe(p)
        if not args.dry_run:
            print(f"  {name} · {remotes.describe(report)}", flush=True)
        remotes.check_runtime(report, "join", split=True)
        if not report["native"] or report["backend"] not in (
            "metal",
            "vulkan",
        ):
            raise ValueError(f"{name} needs a native Metal or Vulkan toolchain")
        reports.append(report)
        budgets.append(budget(report, args.memory_gb))
        if not args.dry_run:
            print(
                f"    Placement budget · {budgets[-1] / 2**30:.2f} GiB",
                flush=True,
            )
    return reports, budgets


def live_preview(args, profiles, model, roles):
    from ygaraty.compiler.gguf_planner import (
        WorkerProfile,
        evaluate_stage,
        usable_memory,
    )

    reports, budgets = probe_workers(args, profiles)
    model = dict(model, preview=True)
    # Check the actual layouts in worker order. A read-only preview needs
    # no free space for a download, even if the cache inventory is stale.
    for src, worker in enumerate(profiles):
        model["internal_cache"] = bool(reports[src].get("offline_cache"))
        header = query(worker, "describe", model)
        if header:
            break
    else:
        raise ValueError(
            f"Live preview needs a cached {model['quant']} GGUF. "
            f"Run ygaraty pull {args.model} on a worker and retry."
        )
    bounds = placement(header, model, budgets)
    profile = resident_profile(header, model)
    rows = []
    for i, (name, limit) in enumerate(zip(args.remote, budgets)):
        first, last = bounds[i : i + 2]
        stage = evaluate_stage(profile, WorkerProfile(limit), i, first, last)
        parts = ranges(header, first, last, model["size"])
        request = dict(model, path=header["path"], ranges=parts, pins=[])
        hit = i == src or bool(
            preflight(profiles[i], name, request, profiles[src])
        )
        total = sum(size for _, size in parts)
        saved = request.get("skip", 0)
        rows.append(
            dict(
                name=name,
                layers=[first, last],
                backend=reports[i]["backend"],
                budget_bytes=limit,
                usable_bytes=usable_memory(limit),
                required_bytes=stage.estimated_gpu_bytes,
                headroom_bytes=usable_memory(limit) - stage.estimated_gpu_bytes,
                cache="hit" if hit else "partial" if saved else "miss",
                stage_bytes=total,
                transfer_bytes=0 if hit else total - saved,
            )
        )
    roles.update(splits=bounds, source=args.remote[src], stages=rows)
    if args.json:
        print(json.dumps(roles))
    else:
        print(
            f"{args.model} · local coordinator · FP32 relay · source {args.remote[src]}"
        )
        for row in rows:
            first, last = row["layers"]
            print(
                f"  {row['name']} · {row['backend']} · layers {first}–{last - 1} · "
                f"{row['required_bytes'] / 2**30:.2f} GiB required · "
                f"{row['headroom_bytes'] / 2**30:.2f} GiB headroom · "
                f"cache {row['cache']} · {row['transfer_bytes'] / 2**20:.1f} MiB to transfer"
            )
        print("Preview only. No weights transferred or workers started.")
    return 0


def start_split(argv, args):
    model = validate(args)
    if os.environ.get("YGARATY_REMOTE_JOB"):
        return supervise(
            args, model, json.loads(os.environ.pop("YGARATY_REMOTE_JOB"))
        )
    profiles = [remotes.lookup(name) for name in args.remote]
    if len({(p["destination"], p.get("port")) for p in profiles}) != len(
        profiles
    ):
        raise ValueError("Choose distinct SSH destinations for the split")
    args.coordinator = "local"
    if args.dry_run:
        roles = dict(
            model=args.model,
            coordinator="local",
            workers=args.remote,
            splits=model["bounds"] or "auto",
            wire="f32",
            context=model["context"],
            port=args.port,
        )
        if args.live:
            return live_preview(args, profiles, model, roles)
        print(
            json.dumps(roles)
            if args.json
            else f"{args.model} · local coordinator · {' → '.join(args.remote)} · splits {roles['splits']} · FP32 relay"
        )
        return 0
    if args.json:
        raise ValueError("Use --dry-run with --json")
    if not getattr(args, "preflight", False):
        with socket.socket() as test:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            test.bind(("127.0.0.1", args.port))
        if any(
            entry["port"] == args.port for entry in daemon.load_sessions().values()
        ):
            raise ValueError("Port already registered. Use another --port.")
    print(
        f"Coordinator · local · 127.0.0.1:{args.port} · FP32 relay", flush=True
    )
    reports, budgets = probe_workers(args, profiles)
    index = source_index(reports, model)
    internal = remotes.use_internal_cache(args, reports[index], args.remote[index], model["quant"])
    if getattr(args, "preflight", False):
        return 0
    args.planned_backends = [report["backend"] for report in reports]
    args.planned_quant = model["quant"]
    args.planned_context = model["context"]
    args.planned_tokens = model["tokens"]
    print(
        f"  Model source · {args.remote[index]} · {model['quant']}", flush=True
    )
    root = daemon.sessions_file().parent / "remote"
    restart = os.environ.pop("YGARATY_SPLIT_RESTART", None)
    args.workspace = Path(restart) if restart else root / secrets.token_hex(12)
    if args.workspace.parent != root:
        raise ValueError("Invalid split restart workspace")
    return daemon.start_background(
        argv,
        args,
        remote_job=dict(
            profiles=profiles,
            restarting=bool(restart),
            budgets=budgets,
            previous=(
                json.loads(os.environ.pop("YGARATY_SPLIT_RANGES", "null"))
                if restart
                else None
            ),
            source=index,
            internal_cache=internal,
            workspace=str(args.workspace),
        ),
    )


class Progress:
    def __init__(self, args, root):
        self.state = SimpleNamespace(
            keys=root / "keys",
            model_id=args.model,
            stages=[dict(name=n, state="waiting") for n in args.remote],
        )
        self.base = f"http://127.0.0.1:{args.port}"
        self.live = False
        self.last = None

    def publish(self, phase):
        links = (
            dict(chat=self.base + "/chat", api=self.base + "/v1")
            if self.live
            else {}
        )
        snapshot = phase, self.live, json.dumps(self.state.stages)
        if snapshot != self.last:
            daemon.publish_state(self.state, links, phase)
            self.last = snapshot

    def update(self, index, phase):
        stage = self.state.stages[index]
        if stage["state"] == phase:
            return
        stage["state"] = phase
        print(f"  {stage['name']} · {phase}", flush=True)
        if any(s["state"] == "reconnecting" for s in self.state.stages):
            self.publish("reconnecting")
        else:
            self.publish("loading" if self.live else "preparing")


def join(profile, path, port, invite):
    remote_port = 20000 + secrets.randbelow(40000)
    forward = f"127.0.0.1:{remote_port}:127.0.0.1:{port}"
    link = urlsplit(invite)._replace(netloc=f"127.0.0.1:{remote_port}").geturl()
    cmd = remotes.ssh(profile, "-R", forward)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL
    )
    job = dict(
        args=["join", "--runtime", "native"],
        invite=link,
        gguf=path,
        port=remote_port,
    )
    try:
        proc.stdin.write(json.dumps(job).encode() + b"\n")
        proc.stdin.flush()
    except BrokenPipeError:
        proc.wait()
    return proc


def close_workers(children):
    for proc in children:
        if proc:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
    for proc in children:
        if proc:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()


def host(args, model, root, profiles, paths, progress, bundle):
    from .history import Monitor

    monitor = Monitor(args)
    cmd = [
        sys.executable,
        "-m",
        "ygaraty",
        "launch",
        args.model,
        "--workers",
        str(len(paths)),
        "--bundle",
        str(bundle),
        "--workspace",
        str(root),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--context",
        str(model["context"]),
        "--route",
        "relay",
        "--no-terminal-chat",
    ]
    env = os.environ.copy()
    if "YGARATY_BACKGROUND_STATE" in env:
        env["YGARATY_DISCOVERY_STATE"] = env.pop("YGARATY_BACKGROUND_STATE")
    children = [None] * len(paths)
    from .recovery import requested

    retries = [0] * len(paths)
    retry_at = [0.0] * len(paths)
    healthy_since = None
    opened = False
    keys = root / "keys"
    coordinator = subprocess.Popen(cmd, env=env)
    try:
        deadline = time.monotonic() + 300
        while coordinator.poll() is None:
            if requested():
                progress.publish("reconnecting")
                close_workers(children)
                children = [None] * len(paths)
                retries = [0] * len(paths)
                retry_at = [0.0] * len(paths)
                healthy_since = None
                deadline = time.monotonic() + 180
                for index in range(len(paths)):
                    progress.update(index, "reconnecting")
            for i, proc in enumerate(children):
                if not proc:
                    continue
                if proc.poll() is not None:
                    with contextlib.suppress(BrokenPipeError):
                        proc.stdin.close()
                    if (
                        not remotes.transport_lost(proc.returncode)
                        or retries[i] >= 3
                    ):
                        raise ValueError(
                            f"{args.remote[i]} worker stopped (exit {proc.returncode})"
                        )
                    retries[i] += 1
                    retry_at[i] = time.monotonic() + 2 ** retries[i]
                    children[i] = None
                    progress.update(i, "reconnecting")
                    deadline = time.monotonic() + 180
                else:
                    with contextlib.suppress(BrokenPipeError):
                        proc.stdin.write(b".\n")
                        proc.stdin.flush()
            if time.monotonic() > deadline:
                raise ValueError("Timed out waiting for coordinator or workers")
            try:
                owner = (keys / "owner.key").read_text().strip()
                invite = (keys / "contributor.url").read_text().strip()
                info = fetch_status(progress.base, owner)
            except (OSError, ValueError):
                time.sleep(1)
                continue
            progress.live = True
            monitor.update(info)
            workers = info["workers"]
            # The native resolver assigns the first free range. Wait until
            # each previous range is occupied before requesting the next.
            for i, worker in enumerate(workers):
                if children[i] is None:
                    if (
                        worker["state"] == "waiting"
                        and time.monotonic() >= retry_at[i]
                    ):
                        progress.update(i, "joining")
                        children[i] = join(
                            profiles[i], paths[i], args.port, invite
                        )
                    break
                if worker["state"] == "waiting":
                    break
                if worker.get("layers") != model["bounds"][i : i + 2]:
                    raise ValueError(
                        "Coordinator returned an unexpected layer assignment"
                    )
                progress.update(i, worker["state"])
                if worker["state"] != "ready":
                    break
            ready = (
                info["state"] == "ready"
                and len(workers) == len(children)
                and all(children)
                and all(worker["state"] == "ready" for worker in workers)
            )
            if any(child is None for child in children) and any(retries):
                progress.publish("reconnecting")
            else:
                progress.publish("ready" if ready else "loading")
            if not ready:
                healthy_since = None
            if ready:
                healthy_since = healthy_since or time.monotonic()
                if time.monotonic() - healthy_since > 60:
                    retries = [0] * len(paths)
                retry_at = [0.0] * len(paths)
                deadline = time.monotonic() + 180
                if args.open_chat and not opened:
                    opened = True
                    webbrowser.open(
                        daemon.chat_link(
                            dict(
                                chat_url=progress.base + "/chat",
                                workspace=root,
                            )
                        )
                    )
            time.sleep(2)
        raise ValueError("Split coordinator exited")
    finally:
        close_workers(children)
        if coordinator.poll() is None:
            coordinator.send_signal(signal.SIGINT)
            try:
                coordinator.wait(timeout=5)
            except subprocess.TimeoutExpired:
                coordinator.kill()
                coordinator.wait()


def resolve_bounds(header, model, job, limit):
    budgets = job["budgets"]
    try:
        return placement(header, model, budgets, job.get("previous"))
    except PlacementError:
        if not job.get("restarting"):
            raise
    # SSH shutdown can return before the driver releases the prior allocations.
    print("  Waiting for GPU memory · rechecking worker budgets", flush=True)
    time.sleep(5)
    budgets = [budget(remotes.probe(p), limit) for p in job["profiles"]]
    return placement(header, model, budgets, job.get("previous"))


def supervise(args, model, job):
    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    root = Path(job["workspace"])
    profiles = job["profiles"]
    src = job["source"]
    if job.get("internal_cache"):
        model["internal_cache"] = True
    progress = Progress(args, root)
    progress.update(src, "resolving weights")
    header = query(profiles[src], "describe", model,
                   lambda label: progress.update(src, label))
    bounds = resolve_bounds(header, model, job, args.memory_gb)
    model.update(path=header["path"], bounds=bounds)
    for i, stage in enumerate(progress.state.stages):
        stage["layers"] = bounds[i : i + 2]
        print(
            f"  {stage['name']} · layers {bounds[i]}–{bounds[i + 1] - 1}",
            flush=True,
        )
    progress.update(src, "preparing metadata")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        bundle = Path(folder)
        data = prepare(profiles[src], model, bundle)
        paths = [None] * len(profiles)
        pending = {}
        for i, stage in enumerate(data["stages"]):
            if i == src:
                progress.update(i, "weights available")
                paths[i] = header["path"]
                continue
            progress.update(i, "checking cache")
            request = dict(
                model,
                pins=sorted(
                    data["files"][name]["sha256"] for name in stage["names"]
                ),
                ranges=ranges(header, *stage["layers"], model["size"]),
            )
            paths[i] = preflight(
                profiles[i], args.remote[i], request, profiles[src]
            )
            if paths[i]:
                progress.update(i, "cached")
            else:
                pending[i] = request
        for i, request in pending.items():
            paths[i] = transfer_stage(
                profiles[src],
                profiles[i],
                args.remote[i],
                request,
                lambda phase: progress.update(i, phase),
            )
        host(
            args,
            model,
            root,
            profiles,
            paths,
            progress,
            bundle / "bundle.json",
        )
