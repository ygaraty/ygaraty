# Contribute your GPU

1. Open the contributor link shared by the server owner in a WebGPU-capable
   browser. For another machine's server, the link must use HTTPS.
2. Click **Accept and contribute**. The link supplies your contributor key;
   no account or manual key entry is needed.
3. Wait while your assigned model stage downloads and passes device checks.
4. Keep the tab open while people use the model. Closing it stops your
   contribution and may make the model unavailable until capacity returns.

Contribution uses GPU memory, network bandwidth and power. The page shows
loading and serving status. The server owner chooses layer splits and weight
budgets; if your device cannot fit its assigned stage, ask the owner to adjust
those settings and prepare a new workspace.

A contributor link grants contributor access only. It cannot be used as a chat
API key. Ask the owner for authorized chat access separately.

The [relay wire protocol](relay-wire-protocol.md) describes worker admission, stage messages, cancellation, and slot reuse.

## Contributors from command line

For experimental **native training** workers with direct LAN peer reduction,
see [Native training contributors](native-training.md). The commands below are
for inference contributors.

After [installing Ygaraty](quickstart.md), choose a runtime and pass the exact
contributor link saved in `keys/contributor.url` or printed by `ygaraty launch --show-invite`. Run this on each machine that will
contribute GPU capacity:

```sh
ygaraty contribute 'CONTRIBUTOR_LINK' --runtime headless --num-workers 2
ygaraty contribute 'CONTRIBUTOR_LINK' --runtime deno --num-workers 1
ygaraty contribute 'CONTRIBUTOR_LINK' --runtime node --num-workers 1
ygaraty contribute 'CONTRIBUTOR_LINK' --runtime bun --num-workers 1
```

These commands accept participation automatically. Ctrl-C stops the processes
they started. Multiple workers on one GPU share that GPU's memory; more processes
do not create more capacity. A worker exiting stops the rest of its group.

| Runtime | GPU implementation | Setup | Transport |
| --- | --- | --- | --- |
| `c` (direct Metal build) | Apple Metal | Standalone C agent and matching Metal stage image on Apple Silicon | Coordinator relay |
| `native` (Apple Silicon) | Standalone C on direct Metal | Local native build tools and automatic stage-image cache | Coordinator relay |
| `native` (Linux) | Standalone C with direct Vulkan | Hardware Vulkan GPU, Vulkan headers and loader, C/C++ build tools and native libraries | Coordinator relay |
| `deno-native` | Ygaraty Metal, Linux Rusticl OpenCL, NumPy CPU or CuPy CUDA | Deno 2 with a WebGPU adapter for admission, Python/NumPy, Apple toolchain on Mac | Coordinator relay or opt-in WebRTC |
| `kyse` (reference) | Kyse Metal | Apple Silicon, local Kyse checkpoint and helper, Deno 2 | Coordinator relay |
| `headless` | Chromium WebGPU | Chromium; `CHROMIUM` can select its executable | WebRTC, TURN and relay fallback |
| `deno` or `wgpu` | Deno's built-in wgpu | Deno 2 with WebGPU | Coordinator relay |
| `node` | Dawn | Node and `webgpu@0.6.2` | Coordinator relay |
| `bun` | Dawn, experimental | Bun and `webgpu@0.6.2` | Coordinator relay |

Headless contributors must run as an **unprivileged user**; the launcher refuses
root execution so Chromium's sandbox stays enabled. For `launch --lan --show-invite`, copy
the complete, newly printed contributor link: its `tls-spki` fingerprint lets
the launcher trust only that coordinator's self-signed certificate. Old LAN
links without a fingerprint need to be copied again after restarting launch.
Do not edit the fingerprint or obtain it from an unverified network connection.
Public HTTPS links continue to use normal certificate validation. Interactive
browsers still require accepting the LAN certificate warning once.

On a server with an NVIDIA GPU and no display, `headless` needs Xvfb
(`apt install xvfb`). It then runs Chromium on a virtual display, because
NVIDIA's driver lacks the Vulkan extension headless mode needs; without it,
WebGPU runs on the CPU. Set `YGARATY_BROWSER_DISPLAY=headless` or `xvfb` to
choose.

`wgpu` is an alias for Deno, not a separate Rust executable. Deno, Node and Bun WebGPU contributors
reuse the browser contributor's admission, numerical self-test, verified weight
downloads and inference kernels. They currently download weights on each run;
Chromium retains its browser cache. The `deno`, `node` and `bun` runtimes use coordinator relay.

For Node or Bun, install the public Dawn binding in your working directory:

```sh
npm install webgpu@0.6.2
# Or: bun add webgpu@0.6.2
```

Run the contributor from that directory, or pass
`--webgpu-module /absolute/path/to/node_modules/webgpu/index.js`. Dawn options
can be passed repeatedly, for example `--dawn-option backend=vulkan`.
Deno needs no npm dependency. Its launcher permits network access for the
coordinator and weight downloads; it loads only local Ygaraty modules.

Check native GPU access before joining or downloading a model:

```sh
ygaraty contribute --runtime deno --check
ygaraty contribute --runtime node --check
ygaraty contribute --runtime bun --check
```

The probe runs a tiny compute shader and verifies its output. It does not prove
that a particular model fits or that its inference kernels pass admission.
Command-line WebGPU support is experimental: local compute probes and float16
admission against a localhost fixture passed on Deno, Node and Bun. Full
live-session model inference still needs runtime-specific validation. The
archived Deno/Dawn benchmark results are not live contributor acceptance tests.

From a checkout, separate scripts are also available:

```sh
./tools/headless-contributor.sh 'CONTRIBUTOR_LINK' 2
./tools/deno-contributor.sh 'CONTRIBUTOR_LINK' --num-workers 2
./tools/wgpu-contributor.sh 'CONTRIBUTOR_LINK' --num-workers 2
./tools/node-contributor.sh 'CONTRIBUTOR_LINK' --num-workers 2
./tools/bun-contributor.sh 'CONTRIBUTOR_LINK' --num-workers 2
```

These launcher scripts use `python3`; set `PYTHON` to your Ygaraty Python interpreter if
needed. Each supports `--help` and `--check`.

## Native contributor

On the coordinator, choose the model and the number of contributors. For a one-GPU LAN session, use one of these commands:

```sh
ygaraty launch --model qwen3.5-9b --num-workers 1 --lan
ygaraty launch --model s5-nano --num-workers 1 --lan
```

### Standalone C contributor on Linux

The default Linux contributor runs pruned Qwen3.5-9B and S5-nano directly through the Vulkan loader. Install a hardware Vulkan driver, Vulkan development headers and loader, C and C++ compilers, pkg-config and development headers for libcurl, json-c and OpenSSL. The initial implementation uses host-visible coherent Vulkan memory for resident model buffers. Hardware acceptance covers the integrated Radeon 680M.

```sh
ygaraty contribute --runtime native 'CONTRIBUTOR_LINK'
```

On a cold join, Ygaraty’s low-level compiler builds the stage image directly from the assigned manifest for S5-nano and pruned Qwen3.5-9B, including split assignments. The compiler allocates the stage’s buffers, selects portable SPIR-V modules from the package, and emits its dispatch programs and admission tests. The standalone C agent executes the image on Vulkan. Contributors need no Rust, Cargo, QuickJS, Node, or shader compiler for this path.

For a split assignment the first worker embeds token IDs, each intermediate boundary carries FP32 activations, and the final worker executes the vocabulary head. A reconnect verifies the cached C agent and image and reloads the weights through GPU admission. The cache root is `${XDG_CACHE_HOME:-~/.cache}/ygaraty/native`.

Maintainers can regenerate all 33 Vulkan kernel modules from the checked-in SPIR-V assembly using Python and the Khronos `spirv-as` and `spirv-val` tools. From the repository root run `PYTHONPATH=. python3 tools/webgpu/build_vulkan_library.py`. The library index records the WGSL digest and the descriptor layout for each corresponding native module. When changing a kernel, update its Vulkan assembly and its mapping, rebuild the library, then run the recorder comparison and hardware acceptance.

For the previous Linux C backend, set `YGARATY_LINUX_GPU=wgpu` and `YGARATY_WGPU_SDK` to the extracted v29.0.1.1 SDK. The two backends have separate image and executable caches. Use `--runtime deno-native` for the earlier Deno contributor, including dense 0.8B and its OpenCL path.

### Standalone C contributor on Apple Metal

The native Metal agent connects to the coordinator itself, keeps weights and caches on the GPU, and dispatches kernels directly through Apple’s Metal API. It runs without Dawn, Deno, WebGPU or wgpu-native. The coordinator assigns the stage. For packed models, the offline compiler prepares its Metal programs and buffer bindings before the worker joins.

Join on an Apple Silicon Mac with the normal contributor link:

```sh
ygaraty contribute --runtime native 'CONTRIBUTOR_LINK'
```

Install Ygaraty, the Xcode command-line tools, pkg-config, json-c, libcurl and libcrypto. The launcher resolves an available stage, verifies its recipe, and builds the C executable and stage image locally on the first join. The universal Python wheel includes the Metal Shading Language kernels for pruned 9B and S5-nano. On a cold join, the compiler uses the assigned manifest to build buffer bindings and dispatch programs. The C agent passes the selected MSL sources to Apple’s Metal compiler when it creates GPU pipelines. This path requires no Rust, Cargo, JavaScriptCore, QuickJS or Node. Dense 0.8B uses its own stage builder. On reconnect the launcher verifies the cached executable and image. The agent fetches and checks model weights on each join.

[Tested hardware, models and timings](../TESTED.md#native-contributors-2026-11-30)

The cache directory is `${XDG_CACHE_HOME:-~/.cache}/ygaraty/native`. Multiple processes share it with locked, atomic publication. A different stage, context, weight digest or installed compiler source selects a new image. Cache hits still pass the coordinator's admission checks. Automatic selection supports coordinator-hosted, single-slot Metal relay sessions. Dense 0.8B uses all 24 layers on one worker. Packed models can resolve an assigned contiguous stage.

For manual image selection, build the executable for your model below and prepare an image with `--target metal`. Launch the binary directly with `./ygaraty-agent --image IMAGE 'CONTRIBUTOR_LINK'`, or use the optional Ygaraty CLI wrapper with `--runtime c`. The executable you build determines the backend.

**Qwen3.5-0.8B on Apple Metal.** Prepare an image from a single-worker dense bundle, then build the agent on the Mac with Clang, Foundation, Metal, libcurl, json-c and libcrypto. The binary takes the normal session link. Put it on PATH as `ygaraty-agent` to use the CLI wrapper. Python is used during preparation. The running agent loads the weights from the coordinator and executes all 24 layers in-process.

```sh
python -m ygaraty.backends.native.prepare_agent --target metal /path/to/bundle.json metal-08b.json
sh ygaraty/backends/native/agent/build_metal.sh "$PWD/ygaraty-agent"
./ygaraty-agent --check
export PATH="$PWD:$PATH" YGARATY_AGENT_IMAGE="$PWD/metal-08b.json"
ygaraty contribute --runtime c
```

New direct Metal 0.8B images select the greedy token on the GPU and read back one 32-bit ID per emitted token. The agent acknowledges that token to the coordinator before the next decode step. Set `YGARATY_METAL_ARGMAX=host` to compare CPU selection with the same executable and image, or `gpu` to require the GPU path. Older images default to host selection.

For single-worker local feedback, the C agent defaults to `YGARATY_C_REPORT=async`. It sends one token while computing the next and waits for the acknowledgement before publishing that next token. A revoked turn discards its pending token. Set `YGARATY_C_REPORT=sync` to wait for each acknowledgement before decoding.

**English-pruned Qwen3.5-9B on direct Metal.** Prepare the stage from its bundle using the packaged MSL kernels.

```sh
python -m ygaraty.backends.native.prepare_agent --target metal --attention-group --prefill-gate-up --prefill-down /path/to/bundle.json metal-9b.json
```

For single-token decode, image preparation accepts `--metal-decode-down` and `--metal-decode-gate-up` for the MLP and `--metal-decode-delta` and `--metal-decode-delta-out` for DeltaNet. These SIMD kernels can be selected independently in the same image.

On the Mac, build the packed Metal agent using Clang, Metal, Foundation, json-c, libcurl and libcrypto. Give it the prepared image and the ordinary contributor link. It creates Metal pipelines, verifies the delivered weight pieces and executes all 32 layers with resident weights and caches. The agent requires neither the offline compiler nor the WebGPU SDK at runtime.

```sh
sh ygaraty/backends/native/agent/build_packed_metal.sh "$PWD/ygaraty-agent"
./ygaraty-agent --check
./ygaraty-agent --image metal-9b.json 'CONTRIBUTOR_LINK'
```

**S5-nano on direct Metal.** Use the packed Metal build above. Prepare the full model image, or select the stage assigned to this worker in a partitioned bundle. The head flag applies to a stage that owns the vocabulary projection.

```sh
python -m ygaraty.backends.native.prepare_agent bundle.json s5-metal.json --target metal --metal-s5-decode-head --metal-s5-decode-down
YGARATY_AGENT_IMAGE="$PWD/s5-metal.json" ygaraty contribute --runtime c
```

S5 supports single-worker inference and coordinator-relayed FP32 activations between Chrome WebGPU and Metal stages. The optional `--metal-s5-decode-gate-up` flag fuses both Q4_K projections and their activation for single-token decode.

### Optional standalone C build with wgpu-native

**English-pruned Qwen3.5-9B.** Build the WebGPU version as described below. It owns the coordinator connection, GPU admission tests, SHA-256 verification of delivered tensors, resident state, prefill, decode, reset and streamed token reports. The standalone C contributor serves English-pruned Qwen3.5-9B with one chat slot, coordinator-hosted weights, FP16 KV and relay transport. It supports the full model on one worker and stage-specific images on two workers with FP32 hidden activations. The agent checks the actual assigned manifest and weight hashes against its local image before becoming ready. The original Deno and browser contributors remain available for the other assignments and transports.

The following command prepares a portable WebGPU image. For direct Metal, add `--target metal` to link the manifest’s dispatch programs to the packaged Metal kernels. The image contains GPU programs, binding tables, model dimensions and weight hashes. The agent receives the weight bytes through the regular coordinator protocol.

```sh
python -m ygaraty.backends.native.prepare_agent /path/to/bundle.json model.json
```

For a distributed bundle, prepare one image per assigned stage and give each contributor its corresponding image.

```sh
python -m ygaraty.backends.native.prepare_agent two-worker/bundle.json stage-a.json --stage 0
python -m ygaraty.backends.native.prepare_agent two-worker/bundle.json stage-b.json --stage 1
```

Each worker verifies its assigned manifest and tensors. The first stage embeds the prompt, runs its layers and sends FP32 hidden activations through the coordinator. The last stage runs its layers and vocabulary head and returns the greedy token for the next decode step.

Opening the normal contributor link in Chrome enables the compiler’s five packed projections for eligible pruned 9B stages. The coordinator supplies generated WGSL with the stage assignment. Chrome selects and dispatches kernels through the same stage code used to prepare the C image. For a C contributor, prepare the image once and join with the corresponding bundle.

The image compiler specializes the eight single-token Q4_0 attention query projections in the English-pruned 9B model. Pass `--generic-query` to image preparation to build the reference image for the same C executable. Both images keep the four earlier projection optimizations.

For the pruned 9B decode attention group, pass `--attention-group` when preparing the C image. In each eligible full-attention layer the compiler emits one shared-input key/value dispatch and one output projection with a residual add. The C agent loads the selected image using its usual contributor command.

Add `--prefill-gate-up` to the same image-preparation command to compile batched gate, up and SwiGLU for contiguous pruned 9B prompt chunks of 2–64 tokens. The compiler keeps the single-token decode program selected by `--attention-group`.

Pass `--prefill-down` alongside `--prefill-gate-up --attention-group` to compile the batched Q4_0 MLP down projection into the C image. Its kernel adds the projection to the resident FP32 residual for contiguous prompt chunks of 2–64 tokens.

On the contributor, build the executable with a C compiler, pkg-config, libcurl, json-c, libcrypto and the extracted wgpu-native v29.0.1.1 SDK. Keep the SDK library directory at its build location. Copy the prepared image to this machine.

```sh
sh ygaraty/backends/native/agent/build.sh /path/to/wgpu-native "$PWD/ygaraty-agent"
./ygaraty-agent --check
./ygaraty-agent --image model.json 'CONTRIBUTOR_LINK'
```

The executable runs independently of Python, Deno, Node, Kyse and a browser. If Ygaraty is installed, its CLI can also launch the executable. It prompts for the session link when run in a terminal. Both forms honor `YGARATY_LAN_CERT` for a private LAN certificate.

```sh
export PATH="$PWD:$PATH" YGARATY_AGENT_IMAGE="$PWD/model.json"
ygaraty contribute --runtime c
```

For a single-slot pruned 9B session, `YGARATY_C_FEEDBACK=local` selects GPU token feedback and `YGARATY_C_FEEDBACK=relay` selects coordinator feedback in the same executable. With the variable unset, the agent uses local feedback when the coordinator advertises it and enables its local loop. Older coordinators use relay feedback. Explicit local selection requires an updated coordinator.

In local mode the agent copies a four-byte argmax token into the next input buffer and submits the next decode before reporting the preceding token. The coordinator still streams each token and acknowledges whether that turn is active. The agent checks the request limit and model stop IDs before submitting another decode. Cancellation can discard one submitted step, and the slot reset clears that state before reuse.

Local GPU feedback batches the token copy with the first decode dispatch. Set `YGARATY_C_FEEDBACK_COPY=separate` to select the earlier copy-only submission or `YGARATY_C_FEEDBACK_COPY=batched` to explicitly select the default. The same local stage image works with both.

### Deno-hosted contributor

Install Ygaraty and Deno 2 with WebGPU support. Start the contributor and paste the session link at the hidden prompt. The coordinator provides the model and layer assignment.

```sh
ygaraty contribute --runtime deno-native
```

For unattended runs, pass the quoted contributor link as the positional argument. To check the GPU before joining, use `ygaraty contribute --runtime deno-native --check`. This probes a Deno GPU dispatch and readback. Inference backend selection happens after the worker receives its assignment.

| Native backend | Execution |
| --- | --- |
| `--backend auto` (default) | Chooses the specialized helper for eligible dense Qwen3.5-0.8B assignments and the compiled GPU plan for larger or quantized models. |
| `--backend specialized` | Requires the 0.8B helper. On Apple Silicon it uses Metal. On Linux select Radeon OpenCL as described below, or use the existing CuPy/NumPy helper. |
| `--backend wgpu` | Executes Ygaraty’s compiled plan using Deno’s native WebGPU implementation. Supports packed weights and model-specific vocabulary sizes. |
| `--backend c-wgpu` (experimental) | Runs the lowered stage command stream through Ygaraty’s C executor and wgpu-native. Verified on Apple M5 with the English-pruned 9B bundle. |

#### Build and select the C stage executor on Apple Silicon

Download and extract the **macOS aarch64 release** of [wgpu-native v29.0.1.1](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1). The tested ZIP SHA-256 is `a5797a37b1adf720bcd5dcffb291edbbd5b7b14be0a3874c28e6393a655a7a3e`. With the Ygaraty checkout, Deno and a C compiler installed, set `sdk` to the extracted directory containing `include/` and `lib/`. Keep that directory in place after linking.

```sh
sdk=/absolute/path/to/wgpu-native
export YGARATY_C_WGPU_LIBRARY="$PWD/ygaraty-c-stage.dylib"
sh ygaraty/backends/native/build_c_webgpu.sh "$sdk" "$YGARATY_C_WGPU_LIBRARY"
ygaraty contribute --runtime deno-native --backend c-wgpu --check
ygaraty contribute --runtime deno-native --backend c-wgpu
```

The probe dispatches a kernel on the C device and reads back 42. The join command prompts for the contributor link. Deno handles the existing coordinator connection and shares the browser’s plan validation and WGSL selection. C owns device memory, pipelines, command encoding and queue submission. The browser contributor and the explicit Deno `--backend wgpu` remain available.

On Apple Silicon, a native worker with eligible pruned Qwen3.5-9B weights prints `fused Q4_0 gate/up`. For one-token decode the kernel compiler combines both packed projections and SwiGLU on the worker's Metal device through wgpu. The same worker uses a compiled Q4_0 down projection for eligible one-token residual updates. To compare down kernels with gate/up fusion enabled, set `YGARATY_Q4_GATE_UP=on` and launch once with `YGARATY_Q4_DOWN=off` and once with `YGARATY_Q4_DOWN=on`. For the DeltaNet comparison, keep both MLP switches on and set `YGARATY_Q4_DELTA=off` to disable the shared-input kernel. The default enables eligible QKV, gate, alpha and beta projections together on Apple Silicon. The DeltaNet output projection has a separate `YGARATY_Q4_DELTA_OUT` switch. Set it to `off` to compare the generic output projection while keeping the MLP and shared-input kernels active. Set all four switches to `off` to reproduce the original generic baseline.

The terminal reports the selected execution path and layer range. For private LAN HTTPS, set `YGARATY_LAN_CERT` to the session’s CA PEM file. A private checkpoint stays on the coordinator; workers receive their assigned tensors. Both native execution paths run independently of Kyse.

(qwen35-08b-native-inference-beta)=
### Qwen3.5-0.8B native inference beta

The specialized helper accepts the BF16-derived dense 0.8B layout with FP32 metadata, FP16 KV, one slot and up to 4096 positions. Its Metal implementation needs clang and the Metal and Foundation frameworks.

#### Native WebRTC on a LAN

Start the coordinator with `--route webrtc`. On each Deno-hosted `--runtime deno-native` contributor,
install the platform build of `node-datachannel@0.29.0`, then pass its
package directory to both the probe and the join command. For example,

```sh
ygaraty contribute --runtime deno-native --webrtc-package ./node_modules/node-datachannel --check
ygaraty contribute --runtime deno-native --webrtc-package ./node_modules/node-datachannel 'CONTRIBUTOR_LINK'
```

A working addon reports `"webrtcOffer":true` during the probe. Once
contributors join, the coordinator exchanges signaling messages and
reports the selected links. Each neighbouring pair can fall back to the
coordinator relay. The inference backend is selected independently of the transport.

For a multi-stage, single-slot Qwen session, set `YGARATY_RELAY_PREFILL=1`
on the coordinator and use `--route webrtc` with updated contributors. The
coordinator relays prompt activations and the first generated token. Later
token steps use the established peer channels, with the usual relay
fallback. The phase follows every prompt chunk, including a one-token chunk.

### Change the layer split between requests

With all specialized native workers ready on a single-slot Qwen3.5 relay, the owner can
send a JSON array of layer counts to `POST /v1/session/repartition` using
the session owner bearer credential. For three workers in M1, M5, Radeon
order, `[4,16,4]` assigns layers 0–3, 4–19 and 20–23 respectively.
The counts must cover the model and fit each contributor's memory budget.
An active request or an older worker returns HTTP 409.

The coordinator compiles new stage manifests and keeps each contributor's
reservation. Each native helper releases its old weights and caches, then
loads the assigned tensor pieces and starts with fresh GPU state in the same
process. Wait for all workers to report ready again before sending a prompt.
Weight loading time is separate from request latency.

## AMD Radeon on Linux

The Radeon backend runs the Qwen block kernels and vocabulary head directly
on an OpenCL GPU. Install the Ygaraty `radeon` extra in the contributor's
Python environment. On Omarchy, install Mesa's Rusticl ICD and the loader
with `sudo pacman -S --needed opencl-mesa ocl-icd clinfo`.
Check device visibility and launch one worker:

```sh
export RUSTICL_ENABLE=radeonsi
clinfo -l
python -m ygaraty.backends.native.opencl_stage
YGARATY_NATIVE_BACKEND=radeon ygaraty contribute --runtime deno-native 'CONTRIBUTOR_LINK'
```

Set `YGARATY_LAN_CERT` for a private LAN certificate as described above.
The helper selects an OpenCL GPU with AMD vendor ID or a Radeon device name
and prints the platform, device and layer interval after initialization.
Selecting `radeon` makes an unavailable GPU or shader build failure a worker
error. BF16 matrix weights, FP16 KV cache and FP32 recurrent state remain
in device buffers throughout a request.

## Legacy Kyse reference contributor

For this optional comparison, the host and each contributor need the same Kyse QW35 checkpoint directory
containing model.bin and tokenizer.bin. Prepare a fresh workspace so the
bundle includes the original files' SHA-256 hashes. Generic public GGUF
bundles lack these hashes. The host can invite one or two contributors.
Use a single chat slot, f16 KV cache and context up to 4096. For example:

```sh
ygaraty launch --model qwen3.5-0.8b --checkpoint "$CHECKPOINT" \
  --workspace ./runs/qwen-native-beta --num-workers 2 --slots 1 \
  --route relay --context 256 --generate 32 --memory-gb 4
```

On each Apple Silicon Mac install Deno 2 and the Apple command line tools.
Build the helper using a local checkout of [Kyse](https://github.com/ygaraty/kyse)
at revision 8388be375f7d04321262cb1c62db1aba1a0412c1. The build script applies
the layer-range extension to a temporary copy. In the Ygaraty environment:

```sh
native_dir=$(python -c 'from pathlib import Path; import ygaraty.backends.native as n; print(Path(n.__file__).parent)')
sh "$native_dir/build.sh" "$KYSE_DIR" "$PWD/ygaraty-kyse-stage"
export YGARATY_NATIVE_WORKER="$PWD/ygaraty-kyse-stage"
export YGARATY_NATIVE_CHECKPOINT="$CHECKPOINT"
ygaraty contribute --runtime kyse --check
ygaraty contribute --runtime kyse 'CONTRIBUTOR_LINK'
```

The check runs a real Kyse Metal forward pass. On join, Deno runs the normal
admission self-test; the checkpoint-bound helper runs inference. Each
process maps the full checkpoint and allocates its own Kyse state, even when
only half the layers are assigned. Ctrl-C stops the group. To test both
contributors on the same Mac, add `--num-workers 2` to the join command.
The beta was exercised on one M1 with the original BF16 export, two relay
stages and two sequential API chat completions. Multi-host operation and
mixed native/browser stages have not yet been verified for this CLI.

Rebuild the native helper to enable batched prompt submission. On a multi-token
stage call, the helper queues up to 64 positions before waiting for the
result. Intermediate stages return one hidden row per position. The client
also accepts older helpers and uses their single-token protocol.
