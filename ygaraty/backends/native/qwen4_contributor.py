"""Join Qwen4 sessions using verified local weights and C/wgpu."""

import argparse
import hmac
import json
import os
import shutil
import ssl
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .qwen4_session import model_identity


def invitation_details(value):
    url = urlsplit(value)
    fragment = parse_qs(url.fragment)
    loopback = url.hostname in ("127.0.0.1", "localhost", "::1")
    valid_scheme = url.scheme == "https" or (url.scheme == "http" and loopback)
    if (
        not valid_scheme
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.path != "/qwen4"
        or fragment.get("family") != ["qwen4"]
        or len(fragment.get("key", [])) != 1
        or len(fragment["key"][0]) < 32
    ):
        raise ValueError(
            "Expected an HTTPS Qwen4 contributor invitation (or HTTP on loopback)"
        )
    spki = (fragment.get("tls-spki") or [None])[0]
    hf_spec = (fragment.get("hf") or [None])[0]
    return url._replace(fragment="", path="").geturl(), fragment["key"][0], spki, hf_spec


def invitation(value):
    url, key, _, _ = invitation_details(value)
    return url, key


def detect_worker_capabilities(backend: str = "auto") -> dict:
    """Build a WorkerProfile-compatible capability payload for /qwen4/join."""
    import platform

    from ygaraty.serving.diagnostics import _system_ram_gib

    ram_gib = float(_system_ram_gib() or 16.0)
    sysname = platform.system()
    is_mac = sysname == "Darwin"
    resolved_backend = (
        ("metal" if is_mac else "vulkan") if backend == "auto" else backend
    )
    return {
        "memory_budget_bytes": int(ram_gib * (1024**3) * 0.75),
        "bandwidth_gb_s": 150.0 if is_mac else 100.0,
        "backend": resolved_backend,
        "device_name": f"{sysname}-{platform.machine()}",
    }


def fetch_pinned_cert(base_url: str, expected_spki: str, dest: Path) -> Path:
    """Fetch the LAN server's leaf certificate and verify its SPKI SHA-256 pin."""
    from ygaraty.serving.lan import certificate_pin

    parsed = urlsplit(base_url)
    host = parsed.hostname
    port = parsed.port or 443
    pem = ssl.get_server_certificate((host, port))
    dest.write_text(pem, encoding="utf-8")
    actual = certificate_pin(dest)
    if not hmac.compare_digest(actual, expected_spki):
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"TLS certificate pin mismatch for {host}:{port} "
            "(refusing to trust untrusted certificate)"
        )
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("--gguf", "--model", dest="gguf", default=None, help="Local .gguf, local HF folder, or HF repo (org/repo[:QUANT])")
    p.add_argument("--quant", help="Quantization selector for HF repos or multi-quant folders")
    p.add_argument(
        "--backend",
        choices=("auto", "metal", "vulkan", "webgpu", "c-wgpu"),
        default="auto",
        help="Compute backend (default: auto selects Native Metal or Native Vulkan)",
    )
    p.add_argument("--cpu-expert-layer-batch", action="store_true")
    p.add_argument("--cpu-expert-library", type=Path)
    p.add_argument("--cpu-expert-threads", type=int, choices=range(1, 65), metavar="N")
    p.add_argument("--native-library", type=Path, default=None)
    p.add_argument("--dflash", "--drafter", dest="dflash", type=Path, help="DFlash2 drafter directory")
    p.add_argument(
        "--profile-host",
        action="store_true",
        help="Print host timing counters per token",
    )
    p.add_argument(
        "--tensor-io",
        choices=("auto", "async", "sync"),
        default="auto",
        help="Local tensor reads; auto uses sync with C/wgpu",
    )
    p.add_argument(
        "--moe-batch-size",
        type=int,
        choices=(1, 2, 4, 8),
        default=1,
        help="Selected experts per GPU submission",
    )
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--expert-cache-mib", type=int, default=1024)
    p.add_argument(
        "--kernels", choices=("reference", "fast-q8"), default="fast-q8"
    )
    args = p.parse_args(argv)
    if args.cpu_expert_layer_batch and not args.cpu_expert_library:
        p.error("--cpu-expert-layer-batch requires --cpu-expert-library")
    if args.cpu_expert_threads is not None and not args.cpu_expert_library:
        p.error("--cpu-expert-threads requires --cpu-expert-library")
    url, key, tls_spki, hf_spec = invitation_details(args.url)
    if not args.gguf:
        if hf_spec:
            args.gguf = hf_spec
        else:
            p.error("--gguf/--model is required unless the invitation includes hf=...")
    if (
        (args.native_library and not args.native_library.is_file())
        or (args.cpu_expert_library and not args.cpu_expert_library.is_file())
        or not 0 <= args.expert_cache_mib <= 65536
        or args.slot not in (0, 1)
    ):
        p.error("Invalid native library, expert cache or slot")
    from ..webgpu.checkpoints import gguf_remote
    from ..webgpu.checkpoints.qwen4_gguf import Model
    from ..webgpu.checkpoints.source import resolve_model_source
    from .native_build import ensure_native_stage, find_c_webgpu_library

    layout = resolve_model_source(str(args.gguf), quant=args.quant)
    gguf_path = layout.gguf if layout is not None else Path(args.gguf).expanduser().resolve()
    if layout and layout.ngram_gguf and not os.environ.get("YGARATY_QWEN4_NGRAM_GGUF"):
        os.environ["YGARATY_QWEN4_NGRAM_GGUF"] = str(layout.ngram_gguf)

    compact = os.environ.get("YGARATY_COMPACT_RUN") == "1"
    artifact = ensure_native_stage(args.backend, quiet=compact)
    native_lib = args.native_library
    if native_lib is None:
        if artifact is not None:
            native_lib = artifact.library
        else:
            native_lib = find_c_webgpu_library()
    if native_lib is None or not native_lib.is_file():
        p.error(
            "No native stage library found. Install clang (macOS) or glslc+gcc+libvulkan (Linux), "
            "or pass --native-library /path/to/libygaraty.{dylib,so}"
        )

    with Model(gguf_path) as model:
        manifest = model.manifest()
    print("Verifying local Qwen4 shards…", flush=True)
    identity = model_identity(manifest)
    mtp_env = os.getenv("YGARATY_QWEN4_MTP_GGUF")
    mtp_gguf = (
        Path(mtp_env).expanduser()
        if mtp_env
        else (
            layout.mtp_gguf
            if (layout and layout.mtp_gguf)
            else gguf_path.parent / "mtp-Qwen4-35B-A3B-Q4_0.gguf"
        )
    )
    mtp_manifest = None
    if mtp_gguf.is_file():
        mtp_header = gguf_remote.read_split_headers([mtp_gguf])
        cfg = manifest["config"]
        mtp_manifest = dict(
            path=str(mtp_gguf.resolve()),
            config=dict(
                hidden=cfg["hidden"],
                hc=cfg["hc"],
                eps=cfg["eps"],
                heads=cfg["heads"],
                kv_heads=cfg["kv_heads"],
                head_dim=cfg["head_dim"],
                rope_dims=cfg["rope_dims"],
                rope_theta=cfg["rope_theta"],
                experts=cfg["experts"],
                top_k=cfg["top_k"],
                context=cfg["context"],
                layer=cfg["layers"],
            ),
            tensors={
                name: dict(
                    kind=t.kind,
                    shape=list(t.shape),
                    offset=t.offset,
                    nbytes=t.nbytes,
                    row_bytes=t.row_bytes,
                    shard=0,
                )
                for name, t in mtp_header.tensors.items()
            },
        )
    with tempfile.TemporaryDirectory(
        prefix="ygaraty-qwen4-contributor-"
    ) as temporary:
        root = Path(temporary)
        manifest_file = root / "manifest.json"
        manifest_file.write_text(json.dumps(manifest))
        mtp_manifest_file = None
        if mtp_manifest is not None:
            mtp_manifest_file = root / "mtp_manifest.json"
            mtp_manifest_file.write_text(json.dumps(mtp_manifest))
        dflash_arg = getattr(args, "dflash", None)
        dflash_env = os.getenv("YGARATY_QWEN4_DFLASH_DIR")
        dflash_dir = (
            dflash_arg.resolve()
            if dflash_arg
            else (
                Path(dflash_env).resolve()
                if dflash_env
                else (layout.dflash_dir if layout else None)
            )
        )
        metal_moe_env = os.getenv("YGARATY_QWEN4_METAL_MOE")
        metal_moe_lib = Path(metal_moe_env).resolve() if metal_moe_env else None
        metal_stage_env = os.getenv("YGARATY_QWEN4_METAL_STAGE")
        metal_stage_lib = (
            Path(metal_stage_env).resolve()
            if metal_stage_env
            else (artifact.library if (artifact and artifact.backend == "metal") else None)
        )
        metal_shader_dir = (
            artifact.shader_dir
            if (artifact and artifact.backend == "metal")
            else Path(__file__).resolve().parent
        )
        vulkan_stage_env = os.getenv("YGARATY_QWEN4_VULKAN_STAGE")
        vulkan_stage_lib = (
            Path(vulkan_stage_env).resolve()
            if vulkan_stage_env
            else (artifact.library if (artifact and artifact.backend == "vulkan") else None)
        )
        vulkan_spv_env = os.getenv("YGARATY_QWEN4_VULKAN_SPV_DIR")
        vulkan_spv_dir = (
            Path(vulkan_spv_env).resolve()
            if vulkan_spv_env
            else (
                artifact.shader_dir
                if (artifact and artifact.backend == "vulkan")
                else (vulkan_stage_lib.parent / "spv" if vulkan_stage_lib else None)
            )
        )
        gpu_budget_mib = int(os.getenv("YGARATY_GPU_BUDGET_MIB", "0") or "0")
        ca_file = None
        certificate = os.getenv("YGARATY_LAN_CERT")
        if certificate:
            ca_file = Path(certificate).resolve()
            if not ca_file.is_file():
                p.error("YGARATY_LAN_CERT must name an existing certificate")
        elif tls_spki and url.startswith("https://"):
            ca_file = fetch_pinned_cert(url, tls_spki, root / "pinned.pem")

        caps = detect_worker_capabilities(args.backend)
        host_mode = os.getenv("YGARATY_QWEN4_HOST", "auto").lower()
        use_native_stage = (
            host_mode != "deno"
            and args.backend in ("auto", "metal", "vulkan")
            and (
                (metal_stage_lib is not None and metal_shader_dir is not None)
                or (vulkan_stage_lib is not None and vulkan_spv_dir is not None)
            )
        )
        if use_native_stage:
            is_vulkan = vulkan_stage_lib is not None and (
                args.backend == "vulkan" or metal_stage_lib is None
            )
            stage_lib = vulkan_stage_lib if is_vulkan else metal_stage_lib
            stage_dir = vulkan_spv_dir if is_vulkan else metal_shader_dir
            stage_backend = "vulkan" if is_vulkan else "metal"

            if host_mode == "agent":
                from .native_build import ensure_agent_binary

                agent_bin = ensure_agent_binary(backend=stage_backend, quiet=compact)
                if agent_bin is not None:
                    cmd = [
                        str(agent_bin),
                        url,
                        key,
                        str(manifest_file),
                    ]
                    return subprocess.call(cmd)

            if host_mode in ("auto", "c"):
                from .native_build import ensure_qwen4_worker_binary

                worker_bin = ensure_qwen4_worker_binary(quiet=compact)
                if worker_bin is not None:
                    cmd = [
                        str(worker_bin),
                        "--url",
                        url,
                        "--key",
                        key,
                        "--identity",
                        identity,
                        "--slot",
                        str(args.slot),
                        "--manifest",
                        str(manifest_file),
                        "--lib",
                        str(stage_lib),
                        "--shader-dir",
                        str(stage_dir),
                        "--backend",
                        stage_backend,
                        "--capabilities",
                        json.dumps(caps),
                    ]
                    if mtp_manifest_file is not None and not is_vulkan:
                        cmd += ["--mtp-manifest", str(mtp_manifest_file)]
                    if dflash_dir is not None and not is_vulkan:
                        cmd += ["--dflash-dir", str(dflash_dir)]
                    if ca_file is not None:
                        cmd += ["--ca-cert", str(ca_file)]
                    if tls_spki and url.startswith("https://"):
                        cmd += ["--pin-spki", tls_spki]
                    return subprocess.call(cmd)

            from .qwen4_native_host import run_native_contributor

            return run_native_contributor(
                url=url,
                key=key,
                identity=identity,
                slot=args.slot,
                manifest_path=manifest_file,
                lib_path=stage_lib,
                shader_dir=stage_dir,
                backend=stage_backend,
                capabilities=caps,
                mtp_manifest_path=mtp_manifest_file,
                dflash_dir=dflash_dir,
                ca_file=ca_file,
            )

        deno = shutil.which("deno")
        if not deno:
            p.error("Deno 2 is required for c-wgpu/webgpu Qwen4 host scheduling")
        config = root / "contributor.json"
        config.write_text(
            json.dumps(
                dict(
                    url=url,
                    key=key,
                    identity=identity,
                    slot=args.slot,
                    manifest=str(manifest_file),
                    mtpManifest=str(mtp_manifest_file) if mtp_manifest_file else None,
                    dflashDir=str(dflash_dir) if dflash_dir else None,
                    metalMoeLibrary=str(metal_moe_lib) if metal_moe_lib else None,
                    metalMoeShaderDir=str(metal_shader_dir) if metal_moe_lib else None,
                    metalStageLibrary=str(metal_stage_lib) if metal_stage_lib else None,
                    metalStageShaderDir=str(metal_shader_dir) if metal_stage_lib else None,
                    vulkanStageLibrary=str(vulkan_stage_lib) if vulkan_stage_lib else None,
                    vulkanStageSpvDir=str(vulkan_spv_dir) if vulkan_stage_lib else None,
                    gpuBudgetMiB=gpu_budget_mib if gpu_budget_mib > 0 else None,
                    cpuExpertLayerBatch=args.cpu_expert_layer_batch,
                    cpuExpertThreads=args.cpu_expert_threads or 4,
                    cpuExpertLibrary=str(args.cpu_expert_library.resolve()) if args.cpu_expert_library else None,
                    nativeLibrary=str(native_lib.resolve()),
                    expertCacheBytes=args.expert_cache_mib * 2**20,
                    kernels=args.kernels,
                    profileHost=args.profile_host,
                    tensorIO=args.tensor_io,
                    moeBatchSize=args.moe_batch_size,
                    capabilities=caps,
                )
            )
        )
        config.chmod(0o600)
        script = (
            Path(__file__).parents[1] / "webgpu/browser/qwen4_contributor.ts"
        )
        host = urlsplit(url)
        hostname = (
            f"[{host.hostname}]" if ":" in host.hostname else host.hostname
        )
        libraries = [native_lib.resolve()]
        if args.cpu_expert_library:
            libraries.append(args.cpu_expert_library.resolve())
        if metal_moe_lib:
            libraries.append(metal_moe_lib)
        if metal_stage_lib:
            libraries.append(metal_stage_lib)
        if vulkan_stage_lib:
            libraries.append(vulkan_stage_lib)
        command = [
            deno,
            "run",
            "--unstable-webgpu",
            "--allow-read",
            f"--allow-net={hostname}:{host.port or 443}",
            "--allow-ffi=" + ",".join(map(str, libraries)),
        ]
        if ca_file is not None:
            command.append(f"--cert={ca_file}")
        return subprocess.call([*command, str(script), str(config)])


if __name__ == "__main__":
    raise SystemExit(main())
