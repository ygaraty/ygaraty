# Kernel Profiler & Reproducible Benchmark Harness

Ygaraty includes a built-in GPU kernel profiler and reproducible benchmark harness under `ygaraty bench` (`ygaraty/bench/`).

## Quick Start

```sh
# List all registered kernel & vision fixtures
ygaraty bench list

# Run deterministic Metal GPU kernel microbenchmarks (zero model download)
ygaraty bench kernels
ygaraty bench kernels --tag vision --out baseline.json
ygaraty bench kernels --kernel vision_bidir_attn --markdown

# Profile NativeMetalVisionEncoder per-dispatch on a real mmproj-*.gguf
ygaraty bench vision qwen3.5-4b --fixture vision_128x128 --fixture vision_640x480 --out vision.json

# Compare two saved reports (speedups and % deltas)
ygaraty bench compare baseline.json candidate.json --markdown
```

The legacy single-model decode benchmark remains available via `ygaraty bench MODEL [--steps 30] [--context 4096] [--json]`.

## Architecture

- **`ygaraty/bench/fixtures.py` (`FIXTURE_REGISTRY`, `register_fixture`):** Deterministic, seeded benchmark fixtures for decode matvecs (`q4k_down_res`, `q6k_down_res`), prefill (`q35_prefill_q4k`), vision kernels (`vision_bf16_gemm`, `vision_bidir_attn`, `vision_layernorm`, `vision_gelu`, `vision_2d_rope`), and full vision stages (`vision_128x128`, `vision_384x384`, `vision_640x480`).
- **`ygaraty/backends/native/agent/packed_metal.m` (`yg_execute_profiled`):** Hardware GPU timing per dispatch (`MTLCommandBuffer` `GPUEndTime - GPUStartTime`) with zero overhead on the normal `yg_execute` hot path.
- **`ygaraty/bench/profiler.py` (`MetalKernelProfiler`, `profile_vision_mmproj`):** Compiles Metal kernels from `ygaraty/compiler/metal_kernels/`, runs warmup + timed iterations, computes effective bandwidth (`GB/s`) and compute (`GFLOP/s`), and records full environment metadata (GPU, chip, RAM, OS, Python, git SHA/dirty flag, UTC timestamp).
- **`ygaraty/bench/harness.py`:** Runs suites, exports JSON and GitHub-flavored Markdown tables, and diffs saved baseline/candidate reports.
