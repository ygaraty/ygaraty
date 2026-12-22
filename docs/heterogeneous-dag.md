# Heterogeneous DAG Execution

Ygaraty generalizes distributed inference from a **linear LLM stage chain** (`Stage 0 → Stage 1 → …`) into a **typed Directed Acyclic Graph (`ExecutionDAG`)** where specialized roles — **vision encoders**, **audio encoders**, **speculative drafters**, and **LLM transformer stages** — can be placed independently across heterogeneous machines (e.g. Apple M1 + Apple M5 + Linux AMD Radeon 680M).

---

## Why a DAG Instead of a Linear Chain?

In a home or lab cluster, GPUs are asymmetric:
- A flagship machine (**Apple M5**, 24 GiB) + a Linux GPU (**AMD Radeon 680M**, 28 GiB) may spend nearly all of their VRAM holding a large model (`qwen4-35b-a3b` `Q4_K_M` or `qwen3.8-27b`).
- A smaller secondary machine (**Apple M1**, 16 GiB) sits idle or acts as the coordinator, yet has plenty of Metal GPU headroom to run a **~0.7–0.9 GB vision encoder** (`stageRole="vision"`), an **audio encoder** (`stageRole="audio"`), or a **0.5 GB `qwen3.5-0.8b` speculative drafter** (`role="drafter"`).

Modeling the session as an `ExecutionDAG` lets Ygaraty:
1. **Keep Stage 0 VRAM free** for large LLM layers by offloading `mmproj` / audio / drafter stages to a spare GPU.
2. **Execute independent encoder waves in parallel** (e.g. `vision-0` and `audio-0` run concurrently in Wave 0 before `llm-0` prefills in Wave 1).
3. **Reuse one unified `StageImageV2` runtime** (`agent.c` + `packed_stage.inc`) across every node role.

```mermaid
flowchart LR
    subgraph Wave0["Wave 0 (Parallel Encoders / Drafter)"]
        V["vision-0 (role=vision · Apple M1 Metal)"]
        A["audio-0 (role=audio · Spare GPU / CPU)"]
        D["drafter-0 (role=drafter · Apple M1 Metal)"]
    end
    subgraph Wave1["Wave 1 (Stage 0)"]
        L0["llm-0 (layers 0..19 · AMD 680M Vulkan)"]
    end
    subgraph Wave2["Wave 2 (Stage 1)"]
        L1["llm-1 (layers 20..39 · Apple M5 Metal)"]
    end
    V -- "vision_embeddings (prompt_hidden)" --> L0
    A -- "audio_embeddings (prompt_hidden)" --> L0
    D -- "draft_tokens (verify)" --> L0
    L0 -- "activations (FP32)" --> L1
```

---

## Planner API (`ygaraty/compiler/gguf_planner.py`)

`plan_execution_dag()` composes `plan_distributed_stages()` (LLM layer split) with `plan_vision_placement()` and optional `audio` / `drafter` nodes into a validated, acyclic `ExecutionDAG`:

- **`StageNode`**: `node_id`, `role` (`"vision" | "audio" | "drafter" | "llm"`), `worker_index`, `worker_name`, `backend` (`"metal" | "vulkan" | "webgpu" | "cpu"`), `layers`, `estimated_gpu_bytes`, `inputs`, `outputs`.
- **`StageEdge`**: `src`, `dst`, `tensor_kind` (`"vision_embeddings" | "audio_embeddings" | "draft_tokens" | "activations"`), `payload_bytes`.
- **`ExecutionDAG`**:
  - `dag.topological_order()` — deterministic Kahn topological sort (rejects cycles).
  - `dag.parallel_waves()` — groups independent nodes into concurrent execution waves (`[["vision-0", "audio-0"], ["llm-0"], ["llm-1"]]`).
  - `dag.to_dict()` — JSON-serializable topology for status endpoints, CLI inspection, and research logs.

### Example: Planning a 3-Node Cluster (M5 + AMD 680M + M1 Spare)

```python
from ygaraty.compiler.gguf_planner import GIB, MIB, WorkerProfile, plan_execution_dag

m5 = WorkerProfile(memory_budget_bytes=20 * GIB, bandwidth_gb_s=153.0, backend="metal", name="Apple M5")
amd = WorkerProfile(memory_budget_bytes=20 * GIB, bandwidth_gb_s=60.0, backend="vulkan", name="Radeon 680M")
m1 = WorkerProfile(memory_budget_bytes=12 * GIB, bandwidth_gb_s=68.0, backend="metal", name="Apple M1")

dag = plan_execution_dag(
    model_profile,
    workers=[amd, m5],
    spare_workers=[m1],
    vision_bytes=900 * MIB,
    vision_preference="worker",
    drafter_bytes=550 * MIB,
)
print(dag.to_dict()["waves"])
# [['vision-0', 'drafter-0'], ['llm-0'], ['llm-1']]
```

---

## Remote Vision Worker Protocol (`role="vision"`)

Dedicated vision contributors use the exact same authenticated invitation link and standalone C agent (`ygaraty-agent`) as LLM contributors:

1. **Stage Resolution (`GET /api/native-stage?role=vision&backend=metal|vulkan`):**
   - Handled in `ygaraty/backends/webgpu/server.py` → `vision_stage_recipe()` (`ygaraty/backends/native/resolution.py`).
   - Compiles `mmproj-*.gguf` via `compile_qwen_vision_stage(mmproj_path, target=backend)` into a `StageImageV2` with `stageRole="vision"` and returns it with an `X-Recipe-SHA256` integrity header.
2. **Joining as a Vision Worker:**
   - Run `auto_agent.py` with `YGARATY_STAGE_ROLE=vision`:
     ```sh
     YGARATY_STAGE_ROLE=vision python -m ygaraty.backends.native.auto_agent "<CONTRIBUTOR_URL>"
     ```
   - `auto_agent.py` resolves `/api/native-stage?role=vision`, caches `stage-vision.json`, and launches `ygaraty-agent --image stage-vision.json <URL>`.
3. **Wire Protocol (`vision_patches` → `prompt_hidden`):**
   - `RemoteVisionClient` (`ygaraty/multimodal/remote_vision.py`) packs preprocessed Qwen-VL patches with `pack_vision_patches_packet()`:
     - Header (`<4I`, 16 bytes): `(n_patches, grid_h, grid_w, patch_dim)`
     - Payload: contiguous little-endian `float32` frame-0 patch features `[n_patches, 3 * P * P]`
   - The remote `agent.c` worker executes `run_vision_step()` (`packed_stage.inc`) on its local Metal/Vulkan GPU and returns `[n_merged, projection_dim]` `float32` embeddings.
   - `unpack_vision_embeddings_reply()` decodes the embeddings, which the coordinator merges with text token embeddings and sends to `llm-0` via `"prompt_hidden"` (with 3D MRoPE positions).

### Vision Placement Modes (`--vision-placement`)

| Mode | Behavior |
|---|---|
| `auto` *(default)* | Co-locates on native Stage 0 if `mmproj + 512 MiB` fits; else offloads to a spare GPU worker; else falls back to coordinator CPU. |
| `stage0` | Forces co-location on native Stage 0 (`NativeMetalVisionEncoder`). |
| `worker` | Offloads to a dedicated `role="vision"` GPU worker (`RemoteVisionClient`). |
| `coordinator` | Runs the reference NumPy encoder on the coordinator CPU. |

---

## Roadmap for Audio & Cross-Device Drafting Nodes

- **`role="audio"` (`stageRole="audio"`):** Uses the same `ExecutionDAG` wave model as `vision-0` — a compact Whisper-turbo / Moonshine or Gemma 3n/4 audio encoder emits `audio_embeddings` into `llm-0` via `prompt_hidden`, running in parallel with `vision-0` in Wave 0.
- **`role="drafter"`:** Places a small `qwen3.5-0.8b` drafter on a spare GPU (e.g. M1) proposing `K = 4..6` candidate tokens to `llm-0` (`m5` / `680M`) for batched verification.
