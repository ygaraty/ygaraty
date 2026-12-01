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


def resolve(link, backend="metal"):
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
        endpoint = "/api/native-stage" if backend == "metal" else f"/api/native-stage?backend={backend}"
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
    if target == "packed":
        paths.append(package / "compiler/packed_stage.mjs")
        paths.append(package / "compiler/qwen9b_spirv.json.gz")
        paths.extend(package.joinpath("compiler/qwen9b_wgsl").glob("*.wgsl"))
        paths.extend(package.joinpath("compiler/metal_kernels").glob("*"))
        paths.extend(ROOT.parent.joinpath("webgpu/browser").glob("*.mjs"))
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


def build_image(recipe, output, backend="metal"):
    from .prepare_agent import main as compile_image
    from ..webgpu.distribution import _compile_assigned_stage

    i, n = recipe["index"], recipe["stages"]
    if type(n) != int or type(i) != int or not 0 <= i < n <= 26:
        raise ValueError("Invalid native stage range")
    stage = recipe["stage"]
    manifest = stage["manifest"]
    if _compile_assigned_stage(stage, i, n-1) != manifest["plan"]:
        raise ValueError("Stage plan differs from local compiler")
    # Only this stage is recorded. Other positions preserve owner indices.
    stages = [None] * n
    stages[i] = stage
    half = recipe["f16"]
    size = recipe["half_bytes"]
    if type(size) != int or not 0 < size <= 1 << 20 or not re.fullmatch(r"[A-Za-z0-9_.-]+", half):
        raise ValueError("Invalid admission fixture")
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
            recipe, digest = resolve(link, backend)
            target = recipe["target"]
            if recipe["version"] != 1 or target not in {"dense", "packed"}:
                raise ValueError("Unsupported native stage recipe")
            if linux and target != "packed":
                raise ValueError("Linux standalone C supports packed 9B and S5 stages; use --runtime deno-native for dense stages")
            if digest == last:
                raise ValueError("Stage reservation declined")
            last = digest
        directory = cache / source_key(target, sdk) / (f"{backend}-{target}" if linux else target)
        script = "build_metal.sh" if target == "dense" else "build_packed_metal.sh"
        build = [ROOT/"agent"/"build.sh", sdk] if linux else [ROOT/"agent"/script]
        if backend == "vulkan":
            build = [ROOT/"agent"/"build_vulkan.sh"]
        exe = cached(directory, "ygaraty-agent", lambda out: subprocess.run(["sh", *build, out], check=True))
        if link == "--check":
            return subprocess.call([exe, "--check"])
        image = cached(directory/digest, "stage.json", lambda out: build_image(recipe, out, backend))
        print(f"Resolved {target} {backend} stage {recipe['index']} layers {recipe['stage']['layers']}", flush=True)
        code = subprocess.call([exe, "--image", image, link], env=dict(os.environ, YGARATY_AUTO_RESOLVE="1"))
        if code != 75:
            return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Native contributor: {error}")
