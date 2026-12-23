"""Resolve an assignment and run the locally built standalone C contributor."""
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import ssl
import subprocess
import sys
import tempfile
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
MAX_RECIPE = 24 << 20


def resolve(link, backend="metal", role="llm"):
    url = urlsplit(link)
    keys = parse_qs(url.fragment).get("key", [])
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
            or url.query or len(keys) != 1):
        raise ValueError("Invalid contributor link")
    if url.scheme == "https":
        context = ssl.create_default_context(cafile=os.getenv("YGARATY_LAN_CERT"))
        connection = http.client.HTTPSConnection(url.hostname, url.port, timeout=30, context=context)
    else:
        connection = http.client.HTTPConnection(url.hostname, url.port, timeout=30)
    try:
        # Authenticate only to the invitation origin, with no automatic redirects.
        params = []
        if backend != "metal":
            params.append(f"backend={backend}")
        if role != "llm":
            params.append(f"role={role}")
        query = ("?" + "&".join(params)) if params else ""
        endpoint = "/api/native-stage" + query
        connection.request("GET", url.path.rstrip("/") + endpoint, headers={"X-Key": keys[0]})
        r = connection.getresponse()
        if r.status != 200:
            raise ValueError(f"Stage resolution returned HTTP {r.status}: " + r.read(256).decode(errors="replace"))
        raw = r.read(MAX_RECIPE + 1)
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) > MAX_RECIPE or digest != r.getheader("X-Recipe-SHA256"):
            raise ValueError("Stage recipe size or SHA-256 verification failed")
        return json.loads(raw), digest
    finally:
        connection.close()


def source_key(target, sdk=None):
    """Invalidate artifacts when their installed compiler or executor sources change."""
    package = ROOT.parents[1]
    paths = [*ROOT.glob("*"), *ROOT.joinpath("agent").glob("*"), *package.joinpath("compiler").glob("*.py")]
    if target in ("packed", "tape"):
        paths.append(package / "compiler/packed_stage.mjs")
        paths.append(package / "compiler/qwen9b_spirv.json.gz")
        paths.extend(package.joinpath("compiler/qwen9b_wgsl").glob("*.wgsl"))
        paths.extend(package.joinpath("compiler/metal_kernels").glob("*"))
        paths.extend(ROOT.parent.joinpath("webgpu/browser").glob("*.mjs"))
    if target == "tape":
        paths.extend(package.joinpath("models/qwen").glob("*.py"))
        paths.append(package / "models/bienenelfe_tape.py")
        paths.append(package / "models/inkling2_tape.py")
        paths.extend(package.joinpath("compiler/vulkan_kernels").glob("*"))
    h = hashlib.sha256(platform.machine().encode())
    if sdk is not None:
        h.update(os.fsencode(sdk))  # The executable contains the SDK library path.
        for header in sorted((sdk / "include").rglob("*.h")):
            h.update(header.read_bytes())
    for p in sorted(paths):
        if p.is_file():
            h.update(str(p.relative_to(package)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def cached(directory, name, build):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / name
    checksum = directory / (name + ".sha256")
    with (directory / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and checksum.is_file():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == checksum.read_text():
                    print(f"Verified cache hit: {name}", flush=True)
                    return path
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            candidate = Path(tmp) / name
            build(candidate)
            with candidate.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            record = Path(tmp) / "digest"
            record.write_text(digest)
            candidate.replace(path)
            record.replace(checksum)
        print(f"Built and cached: {name}", flush=True)
        return path


def supports_tensor_prefill(recipe, backend="metal"):
    cfg = recipe["stage"]["manifest"]["config"]
    if (cfg.get("layers"), cfg.get("hidden"), cfg.get("intermediate")) not in {
        (24, 1024, 3584),
        (24, 2048, 6144),
        (32, 2560, 9216),
        (32, 4096, 12288),
        (48, 2048, 12288),
        (64, 5120, 17408),
    }:
        return False
    if backend == "vulkan":
        return True
    if platform.system() != "Darwin" or int(platform.mac_ver()[0].split(".")[0]) < 26:
        return False
    chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                          capture_output=True, text=True, check=False)
    return chip.stdout.strip().startswith("Apple M5")


def build_image(recipe, output, backend="metal", *, tensor_prefill=False, local_gguf=None, verify_drafts=0):
    from .prepare_agent import main as compile_image
    from ..webgpu.distribution import _compile_assigned_stage, _inkling2_stage_plan

    i, n = recipe["index"], recipe["stages"]
    if type(n) != int or type(i) != int or not 0 <= i < n <= 26:
        raise ValueError("Invalid native stage range")
    stage = recipe["stage"]
    manifest = stage["manifest"]
    expected_plan = (
        _inkling2_stage_plan(manifest, i)
        if (manifest.get("config") or {}).get("family") == "inkling2"
        else _compile_assigned_stage(stage, i, n - 1)
    )
    if expected_plan != manifest["plan"]:
        raise ValueError("Stage plan differs from local compiler")
    # Only this stage is recorded. Other positions preserve owner indices.
    stages = [None] * n
    stages[i] = stage
    half = recipe["f16"]
    size = recipe["half_bytes"]
    if type(size) != int or not 0 < size <= 1 << 20 or not re.fullmatch(r"[A-Za-z0-9_.-]+", half):
        raise ValueError("Invalid admission fixture")
    if recipe["target"] == "tape":
        from .tape_stage import compile_session_image
        if backend not in ("metal", "vulkan"):
            raise ValueError("Format 2 Qwen3.5 sessions require a Metal or Vulkan contributor")
        output.write_text(json.dumps(compile_session_image(
            recipe, backend=backend, tensor_prefill=tensor_prefill, local_gguf=local_gguf,
            verify_drafts=verify_drafts)))
        return
    root = output.parent
    # The recorder needs the half-conversion fixture's size. The agent fetches its actual bytes at admission.
    (root / "half-size").write_bytes(bytes(size))
    bundle = root / "bundle.json"
    bundle.write_text(json.dumps(dict(stages=stages, files=recipe["files"], selftest=dict(cases=recipe["cases"], f16=half),
                                      test_files={half:"half-size"})))
    options = []
    if recipe["target"] == "packed":
        options = ["--attention-group", "--prefill-gate-up", "--prefill-down"]
    compile_image([str(bundle), str(output), "--target", backend, "--stage", str(i), *options], assigned=True)


def build_draft_image(gguf_path, capacity, output, backend="metal", *, tensor_prefill=False):
    from ygaraty.models.qwen import compile_qwen35_direct_stage, inspect_qwen35_gguf

    manifest = inspect_qwen35_gguf(gguf_path, context=capacity)
    layers = manifest["config"]["layers"]
    img = compile_qwen35_direct_stage(
        manifest,
        0,
        layers,
        target=backend,
        context=capacity,
        fuse_projections=True,
        fold_rms_norm=True,
        compile_spirv=(backend == "vulkan"),
        projection_tile=64 if tensor_prefill else None,
        tensor_prefill=tensor_prefill,
    )
    resolved = str(Path(gguf_path).expanduser().resolve())
    for buf in img["buffers"]:
        if "gguf" in buf:
            buf["gguf"]["path"] = resolved
    output.write_text(json.dumps(img))


def _find_local_gguf_for_recipe(recipe):
    """Auto-discover a locally cached GGUF on this worker matching the stage recipe by tensor SHA-256."""
    from ..webgpu.checkpoints.gguf_remote import read_header

    stage = recipe.get("stage") or {}
    manifest = stage.get("manifest") or {}
    files = recipe.get("files") or {}
    probe = None  # (tensor_name, expected_length, expected_sha256)
    for layer in manifest.get("layers") or []:
        li = layer.get("index")
        for tname, info in (layer.get("tensors") or {}).items():
            fname = info.get("file")
            spec = files.get(fname) if fname else None
            if not spec:
                continue
            length = int(spec.get("length", 0))
            sha = spec.get("sha256", "")
            if 0 < length <= 262144 and len(sha) == 64:
                probe = (f"blk.{li}.{tname}", length, sha)
                break
        if probe is not None:
            break
    if probe is None:
        return None
    probe_tensor, probe_len, probe_sha = probe

    cache_roots = [
        Path(os.getenv("YGARATY_HF_CACHE_DIR") or (Path.home() / ".cache/ygaraty/hf")).expanduser(),
        (Path.home() / ".cache/ygaraty/models").expanduser(),
    ]
    for root in cache_roots:
        if not root.is_dir():
            continue
        for candidate in sorted(root.rglob("*.gguf")):
            low = candidate.name.lower()
            if "mmproj" in low or low.endswith(".part"):
                continue
            try:
                hdr = read_header(candidate)
                t = hdr.tensors.get(probe_tensor)
                if t is None or int(t.nbytes) != probe_len:
                    continue
                with candidate.open("rb") as fh:
                    fh.seek(int(t.offset))
                    raw = fh.read(probe_len)
                if len(raw) == probe_len and hashlib.sha256(raw).hexdigest() == probe_sha:
                    return str(candidate.resolve())
            except Exception:
                continue
    return None


def main(link):
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "ygaraty/native"
    linux = platform.system() == "Linux"
    backend = os.getenv("YGARATY_LINUX_GPU", "vulkan") if linux else "metal"
    if linux and backend not in ("wgpu", "vulkan"):
        raise ValueError("YGARATY_LINUX_GPU expects vulkan or wgpu")
    sdk = None
    if backend == "wgpu":
        path = os.getenv("YGARATY_WGPU_SDK")
        if not path or not (Path(path).expanduser() / "lib/libwgpu_native.so").is_file():
            raise ValueError("Set YGARATY_WGPU_SDK to the extracted wgpu-native v29.0.1.1 SDK directory")
        sdk = Path(path).expanduser().resolve()
    last = None
    while True:
        if link == "--check":
            target = "packed" if linux else "dense"
        else:
            stage_role = os.getenv("YGARATY_STAGE_ROLE", "llm").strip().lower() or "llm"
            recipe, digest = resolve(link, backend, role=stage_role)
            target = recipe["target"]
            if recipe["version"] != 1 or target not in {"dense", "packed", "tape", "vision"}:
                raise ValueError("Unsupported native stage recipe")
            if linux and (target not in ("packed", "tape", "vision") or (target in ("tape", "vision") and backend != "vulkan")):
                raise ValueError("Linux standalone C supports packed 9B/S5 stages and Vulkan Tape stages; use --runtime deno-native for dense stages")
            if digest == last:
                raise ValueError("Stage reservation declined")
            last = digest
        build_target = "tape" if target == "vision" else target
        directory = cache / source_key(build_target, sdk) / (f"{backend}-{build_target}" if linux else build_target)
        script = "build_metal.sh" if build_target == "dense" else "build_packed_metal.sh"
        build = [ROOT/"agent"/"build.sh", sdk] if linux else [ROOT/"agent"/script]
        if backend == "vulkan":
            build = [ROOT/"agent"/"build_vulkan.sh"]
        exe = cached(directory, "ygaraty-agent", lambda out: subprocess.run(["sh", *build, out], check=True))
        if link == "--check":
            return subprocess.call([exe, "--check"])
        if target == "vision":
            image = cached(directory / digest, "stage-vision.json",
                           lambda out: out.write_text(json.dumps(recipe["image"])))
            cmd = [exe, "--image", str(image), link]
            print(f"Resolved vision {backend} stage ({Path(recipe.get('mmproj', '')).name})", flush=True)
            code = subprocess.call(cmd, env=dict(os.environ, YGARATY_AUTO_RESOLVE="1"))
            if code != 75:
                return code
            continue
        tensor_prefill = target == "tape" and supports_tensor_prefill(recipe, backend)
        local_gguf = os.getenv("YGARATY_GGUF") if target == "tape" else None
        if target == "tape" and not local_gguf:
            local_gguf = _find_local_gguf_for_recipe(recipe)
            if local_gguf:
                print(f"Using worker-local cached GGUF: {Path(local_gguf).name}", flush=True)
        draft_gguf = os.getenv("YGARATY_DRAFT_GGUF") if target == "tape" else None
        fixture_draft = (recipe["stage"]["fixture"].get("draft") or {}).get("k", 0)
        verify_drafts = int(os.getenv("YGARATY_VERIFY_DRAFTS") or fixture_draft or (4 if draft_gguf else 0))
        if local_gguf:
            gguf_tag = "-" + hashlib.sha256(str(Path(local_gguf).expanduser().resolve()).encode()).hexdigest()[:12]
        else:
            gguf_tag = ""
        v_tag = f"-v{verify_drafts}" if verify_drafts > 0 else ""
        filename = f"stage-tensor{v_tag}{gguf_tag}.json" if tensor_prefill else f"stage{v_tag}{gguf_tag}.json"
        image = cached(directory/digest, filename,
                       lambda out: build_image(recipe, out, backend, tensor_prefill=tensor_prefill,
                                               local_gguf=local_gguf, verify_drafts=verify_drafts))
        cmd = [exe]
        if draft_gguf and recipe["stage"]["layers"][0] == 0 and verify_drafts > 0:
            draft_path = Path(draft_gguf).expanduser().resolve()
            cap = int(recipe["stage"]["fixture"]["max_positions"])
            d_key = hashlib.sha256(f"{draft_path}:{cap}:{tensor_prefill}:{backend}".encode()).hexdigest()[:16]
            draft_img = cached(
                directory / "drafts",
                f"draft-{d_key}.json",
                lambda out: build_draft_image(draft_path, cap, out, backend, tensor_prefill=tensor_prefill),
            )
            cmd.extend(["--draft-image", str(draft_img)])
        cmd.extend(["--image", str(image), link])
        print(f"Resolved {target} {backend} stage {recipe['index']} layers {recipe['stage']['layers']}", flush=True)
        code = subprocess.call(cmd, env=dict(os.environ, YGARATY_AUTO_RESOLVE="1"))
        if code != 75:
            return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Native contributor: {error}")
