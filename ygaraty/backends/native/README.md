# Native GPU backends (Metal, Vulkan, ROCm/HIP)

Native C/Objective-C/C++/Metal/Vulkan/HIP build, execution, and contributor
infrastructure.

## Subpackages

- **`agent/`**: zero-Python standalone C contributor binaries (`ygaraty-agent`
  for Format-1/Format-2 `StageImageV2` + vision, and `ygaraty-qwen4-worker`)
  plus `packed_metal.m` and `vulkan_device.cpp` device drivers.
- **`training/`**: unified native GPU training executor
  (`NativeTrainingExecutor` / `MetalTrainingExecutor` in `executor.py`) with
  shared `yg_train_*` C ABI implementations for Apple Metal
  (`metal_training.{m,metal}`), Linux Vulkan (`vulkan_training.{c,comp}`), and
  AMD ROCm/HIP (`hip_training.hip`).
- **`engines/`**: specialized in-process native inference engines and launchers
  (`muse_glimmer_runner.py`, `muse_dflash2.py`, `muse_launch.py`,
  `pascal_runner.py`, `pascal_launch.py`) wired into
  `ygaraty.serving.native_http`.
- **`legacy/`**: quarantined hardcoded 0.8B F32/BF16 prototype stages
  (`qwen_model.*`, `attention_layer.*`, `delta_layer.*`, `array_stage.py`,
  `opencl_stage.py`, `contributor_worker.*`, `metal_image.py`, `client.py`),
  superseded by `StageImageV2`.

## Top-level modules

- `native_build.py`: centralized auto-detection, compilation, and caching for
  `libygaraty_packed_metal.dylib`, `libygaraty_packed_vulkan.so`, Qwen4 native
  stage libraries, and `ygaraty-qwen4-worker`.
- `resolution.py`, `tape_stage.py`, `auto_agent.py`, `prepare_agent.py`:
  native stage recipe resolution and C agent orchestration.
- `qwen4_*`: native Qwen4-35B-A3B Metal/Vulkan stage libraries, session, and
  contributor shell.
