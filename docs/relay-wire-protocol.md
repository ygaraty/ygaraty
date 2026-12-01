# Inference contributor relay protocol

This describes the HTTP protocol served by a Ygaraty inference coordinator with `--route relay`. Chrome WebGPU and the standalone C agent share it. The common profile below covers single-slot chat, including a model partitioned across workers. The coordinator assigns the stage and owns the turn lifecycle. The worker owns device buffers, execution, and reporting. A compiled C stage image has its own format number. The current HTTP handshake has no negotiated wire version.

## Join and admission

The session link carries the contributor credential in its fragment (`#key=…`). The client sends it in the `X-Key` header for contributor requests, including piece downloads. A missing or invalid contributor credential gets HTTP 401 on the public coordinator. Owner chat and cancellation use separate bearer authorization.

| Request | Worker and coordinator behavior |
| --- | --- |
| `POST /api/join` | Send JSON with adapter information, limits, and join capabilities. Image workers first verify an unreserved offer as described below. Check acceptance and read the assigned worker `id`, numerical `selftest` cases and supplied memory budget. Use this ID in subsequent routes. |
| `GET /f/{name}`, `POST /api/blob/{id}/{name}` | Fetch the named self-test inputs, execute the admission operations, and upload the requested binary results. |
| `POST /api/selftest/{id}` | Submit an empty JSON object when uploads finish. Continue on `ok: true` using the returned assignment. On failure inspect the reason. |
| `GET /f/{name}`, `POST /api/ready/{id}` | For coordinator-hosted delivery, fetch each assigned piece and verify length and SHA-256. Allocate stage state before reporting readiness and load metrics. The C agent also checks the manifest, image geometry, stage range and fixture options. |
| `POST /api/heartbeat/{id}` | Keep the reservation alive during loading and serving. The JSON body can include progress. HTTP 410 means the reservation ended. |
| `POST /api/leave/{id}` | Release the reservation when the worker exits. Expiry handles workers that disconnect without leaving. |

The assignment's fixture specifies stage count, routing, wire precision, KV precision, capacity, chunk size, and conversation count. The C agent currently accepts coordinator-hosted relay assignments matching its prepared image, with one slot and FP16 KV. Its split stages exchange FP32 activations.

## Capability negotiation at join

The Apple Silicon launcher calls `GET /api/native-stage` with `X-Key`. The Linux standalone launcher uses `GET /api/native-stage?backend=vulkan` to request a packed stage (the wgpu-native control uses `backend=wgpu`). Both use the same authenticated recipe and subsequent join handshake. The coordinator returns an unreserved, versioned recipe for a supported free stage and an `X-Recipe-SHA256` header covering the response bytes. The recipe contains the current manifest, layer range, geometry, admission descriptors, and tensor hashes. Only the installed local compiler supplies programs and executable code. The launcher revalidates its cached image before starting the normal C handshake. Resolution returns HTTP 409 when no compatible stage is available.

Chrome and the standalone C agent include a versioned `capabilities` object in `POST /api/join`. Version 1 describes admission capabilities only. The coordinator considers compatible free stages under the reservation lock. A cached `prefer` slot is a hint within that set. A host-pinned slot must itself match. A worker declined for incompatibility receives HTTP 200 with `accepted: false` and a reason, and occupies no roster slot. A malformed capability object or unsupported version receives HTTP 400.

| Profile | Worker advertises | Coordinator checks |
| --- | --- | --- |
| `webgpu` | Supported model families and maximum chat slots per family, plan versions, contract versions and operations, routes, delivery methods, wire and KV precisions, and `buffer_bytes` | Matches the configured stage and required operations. Uses the smaller of the worker's device storage binding and buffer limits for individual Qwen weight pieces and the attention KV buffers checked for Qwen, dense, Kolibri and Qwen3-MoE. |
| `image` | Half-open layer range `layers`, total `stages`, exact context `capacity` and prefill `chunk` | Matches the image geometry, relay route, local delivery, one slot, FP16 KV, and supported execution options. Split stages require FP32 boundaries. |

The C agent uses two join requests because identical geometry can describe different weights. The first response contains an **unreserved offer** (`offer`, admission `cases`, and opaque `confirm` fingerprint). The agent compares the manifest, required tensor lengths and SHA-256 values, admission cases, and fixture with its local image. It sends the same join body with `confirm` only after those checks pass. The coordinator recomputes the fingerprint and reserves the matching slot if it is still available. A changed offer or competing reservation can therefore decline the second request. Existing C stage images work with this exchange.

Clients that omit `capabilities` retain the earlier reservation and admission flow. New clients can also handle the original join reply from an older coordinator. Join filtering checks declared compatibility and known resource limits. Numerical self-tests, verified weight loading and actual device allocation still determine readiness, including whether enough memory is available at load time.

## Receive and send

Poll `GET /api/recv/{id}`. HTTP 204 means the poll expired with no work. HTTP 200 carries an octet-stream body, the message kind in `X-Kind`, and a JSON object in `X-Meta`. Chrome uses `?all=1&ack=N` to receive multiple messages. A bundled reply has `X-Kind: bundle`, an `X-Seq` number, and a JSON array of `[kind, metadata, byteLength]` triples in `X-Meta`. Slice the concatenated body in order. An acknowledgement below the last handed-out sequence causes redelivery. The C agent polls for one message at a time.

| Kind | Payload and action in the common relay profile |
| --- | --- |
| `go`, `reset` | Clear the affected execution state and adopt the supplied epoch. A chat reset can reuse the same slot and epoch with a new generation. |
| `prompt` | First stage receives packed little-endian uint32 token IDs. Prefill in model order. |
| `hidden` | A subsequent stage receives contiguous activation rows in the fixture's wire format. `tokens` gives the row count and `emit` indicates whether the last stage should report a token. |
| `token` | The token ID is in JSON metadata, with an empty body. The coordinator can feed it back to the first stage for the next decode step. |
| `stop` | Stop serving the session. Per-request cancellation uses turn invalidation and slot reset. |

Report output with `POST /api/send/{id}?kind=K&n=N&meta=M`. URL-encode the JSON metadata. Hidden reports carry binary activations. Token reports carry the token ID in metadata. Preserve the conversation and turn metadata across stage hops. The plan determines which stage may send hidden output or tokens. Browser extensions include `tokens` and `hiddens` with per-item metadata.

The optional monotonically increasing `n` is scoped to the sending worker. Serialize numbered sends. When retrying, reuse the original number. The coordinator drops already accepted numbers. A full downstream mailbox can return HTTP 429 with `Retry-After` before accepting the send. Chrome and the C agent retry this response. The C agent also retries a numbered send after a dropped connection, incomplete HTTP transfer, or transport timeout. It retains the same payload, metadata and sequence number across at most six attempts, honors Retry-After up to 30 seconds, and backs off when the delay is zero. The coordinator records the number after accepting the output. On a duplicate local-feedback token it checks whether that generation should still continue. A terminal send failure exits the agent and triggers a best-effort leave; heartbeat expiry handles a lost worker. Neither an HTTP 200 nor sequence acknowledgement alone proves a token entered a chat.

## Cancellation and slot reuse

For coordinator-managed chat, `conv` names the reusable slot, `generation` identifies its current use, and `epoch` fences older session resets. The prompt also carries a turn identifier and generation limit. Preserve these values and any supplied `chat_epoch`, `chat_lease`, and `chat_turn` fields. The single-slot chat path checks the active generation before appending a token. Duplicate-send suppression is a separate check.

The owner cancels with `POST /v1/requests/{request_id}/cancel`. A streaming caller observes the terminal cancellation event. Turn cleanup invalidates the generation, queues a reset, and releases the slot. A late report from that generation must contribute zero tokens to its successor, even when the worker ID, slot and epoch are identical. A replacement request can then start with fresh model state.

A normal stale token report may receive HTTP 200 with `{}`. For a single-token send with both `direct` and `local_feedback` set, the coordinator returns a boolean `continue`; false tells the worker to stop its local loop. Here `direct` describes token feedback inside one worker and is valid on a one-stage relay. A token already computed or in flight at cancellation can still reach the coordinator.

The [hardware acceptance test](../tests/webgpu/relay_acceptance/test_slot_reuse.py) exercises a delayed report while a new generation holds the same slot. The [HTTP handler](../ygaraty/backends/webgpu/_legacy/qwen_protocol.py) and [chat slot implementation](../ygaraty/backends/webgpu/_legacy/conversations.py) define the current behavior.


## Session screen and interrupted requests

The session screen reads `workers[].layers`, `workers[].backend`, `last_refusal`, and `last_interruption` from `/v1/status`. Layer ranges use an exclusive end. The C agent reports its compiled backend at join. The browser, Deno and the specialized helper report their execution backend when ready. Older contributors can appear as *Unreported*. The latest refusal remains visible after another worker joins. A refused image consumes no slot.

The session headline names any worker with a late heartbeat. Its row shows how long ago the coordinator heard from it. If a worker leaves or its heartbeat expires during decode, the active stream returns an `execution_failed` error naming the disconnected stage and advising a retry after a replacement is ready. The coordinator advances the epoch and waits for a replacement. A subsequent request starts with a fresh generation after all stages are ready. [Loopback C send test](../tests/webgpu/relay_acceptance/test_send_retry.py) · [Worker-loss and replacement test](../tests/webgpu/test_runtime.py)
