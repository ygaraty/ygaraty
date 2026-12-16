"""Transitive SDK implementation assets served alongside sdk.mjs."""

import re
from importlib.resources import files

CHAT_ORIGIN = r"http://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?"
CHAT_API = {"/v1/session", "/v1/models", "/v1/chat/completions"}


def chat_origin(path, origin):
    return path in CHAT_API and re.fullmatch(CHAT_ORIGIN, origin or "") is not None


SDK_ASSETS = (
    "webgpu_kernels.mjs",
    "inference_plan.mjs",
    "inference_schema.mjs",
    "inference_contracts.mjs",
    "inference_layout.mjs",
    "webgpu_contracts.mjs",
    "training_gpu.mjs",
    "factorization_gpu.mjs",
    "convolution.mjs",
    "sdk_capture.mjs",
    "sdk_tensor.mjs",
    "sdk_frames.mjs",
    "sdk_cpu.mjs",
    "sdk_admission.mjs",
    "sdk_compute.mjs",
    "sdk_cache.mjs",
    "sdk_relay.mjs",
    "sdk_worker.mjs",
    "sdk_capabilities.mjs",
)

BROWSER_ROOT = files("ygaraty.backends.webgpu").joinpath("browser")


# Only packaged chat assets are public. Never resolve a request path on disk.
CHAT_VENDOR = {
    "/vendor/ygaraty-symbol.svg": ("vendor/ygaraty-symbol.svg", "image/svg+xml"),
    "/vendor/favicon.png": ("vendor/favicon.png", "image/png"),
    "/vendor/chat.webmanifest": ("vendor/chat.webmanifest", "application/manifest+json"),
    "/vendor/chat192.png": ("vendor/chat192.png", "image/png"),
    "/vendor/chat512.png": ("vendor/chat512.png", "image/png"),
    "/vendor/ui.css": ("vendor/ui.css", "text/css"),
    "/vendor/katex.min.css": ("vendor/katex.min.css", "text/css"),
    "/vendor/katex.min.js": ("vendor/katex.min.js", "text/javascript"),
    **{
        f"/vendor/fonts/{font.name}": (f"vendor/fonts/{font.name}", "font/woff2")
        for font in BROWSER_ROOT.joinpath("vendor", "fonts").iterdir()
        if font.name.endswith(".woff2")
    },
}
