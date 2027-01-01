"""Fixed-membership network DiLoCo with durable, transactional round commits.

The service trusts admitted contributors' numerical results. Authentication and
shape checks prevent protocol mistakes; they do not prove correct computation.
"""

import copy
import hashlib
import json
import math
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import recovery, tensor_transport
from .convnet_webgpu import ConvNetRecipe
from .coordinator import (
    Coordinator,
    DiLoCoConfig,
    RoundResult,
    describe_tensors,
)
from .trainer import optimizer_state


class RecipeSessionAdapter:
    """Adapt any ``DiLoCoRecipeBundle`` to the HTTP ``TrainingSession`` contract."""

    def __init__(self, bundle, *, seed: int = 2026):
        from ygaraty.compiler.tasks import Task

        self.bundle = bundle
        self._Task = Task
        plan, weights, moments = bundle.step_plan_builder(seed)
        self._base_seed = seed
        self._init_weights = {
            k: np.asarray(v, dtype=np.float64) for k, v in weights.items()
        }
        self._parameters = dict(plan.parameters)
        self._updates = dict(plan.updates)
        self._loss = plan.loss
        self._state_parameters = (
            {
                "m": dict(plan.state_parameters.get("m", {})),
                "v": dict(plan.state_parameters.get("v", {})),
            }
            if getattr(plan, "state_parameters", None) is not None
            else {
                "m": {n: f"adam_m_{p}" for n, p in plan.parameters.items()},
                "v": {n: f"adam_v_{p}" for n, p in plan.parameters.items()},
            }
        )
        self._tasks = list(plan.tasks)
        self._input_const_keys = tuple(
            k for k in bundle.input_schema if k in plan.constants
        )
        self._static_constants = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in plan.constants.items()
            if k not in self._input_const_keys
        }
        self._ce_indices = tuple(
            i
            for i, t in enumerate(self._tasks)
            if t.op in ("cross_entropy", "ce_backward")
        )
        self._id_indices = tuple(
            i
            for i, t in enumerate(self._tasks)
            if "ids" in t.attrs or "src_ids" in t.attrs
        )
        self._step_indices = tuple(
            i
            for i, t in enumerate(self._tasks)
            if t.op in ("adam_update", "adam_step")
        )
        self._loss_task_count = next(
            (i + 1 for i, t in enumerate(self._tasks) if t.id == self._loss),
            len(self._tasks),
        )
        template_desc = dict(
            tasks=[t.describe() for t in self._tasks],
            constants={
                k: dict(shape=list(a.shape), data=a.ravel().tolist())
                for k, a in self._static_constants.items()
            },
            parameters=self._parameters,
            updates=self._updates,
            loss=self._loss,
            state_parameters=self._state_parameters,
        )
        self._template_bytes = json.dumps(
            template_desc, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
        self._template_id = hashlib.sha256(self._template_bytes).hexdigest()

    def initial_weights(self, seed=2026):
        if seed == self._base_seed:
            return {k: v.copy() for k, v in self._init_weights.items()}
        _, weights, _ = self.bundle.step_plan_builder(seed)
        return {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}

    def moment_names(self):
        return {
            "m": list(self._state_parameters["m"]),
            "v": list(self._state_parameters["v"]),
        }

    def plan_template_bytes(self, plan_id):
        if plan_id != self._template_id:
            raise KeyError(f"Unknown plan template: {plan_id}")
        return self._template_bytes

    def _extract_step_bindings(self, batch: dict[str, np.ndarray]):
        named_targets: dict[str, list[int]] = {}
        default_targets: list[int] = []
        for idx in self._ce_indices:
            t = self._tasks[idx]
            tname = t.attrs.get("target_name")
            key = tname if (tname and tname in batch) else "targets"
            if key in batch:
                vals = [int(x) for x in np.asarray(batch[key], dtype=np.int64).ravel()]
                if tname:
                    named_targets[str(tname)] = vals
                if not default_targets:
                    default_targets = vals
        named_ids: dict[str, list[int]] = {}
        for idx in self._id_indices:
            t = self._tasks[idx]
            iname = t.attrs.get("input_name")
            if iname and iname in batch:
                named_ids[str(iname)] = [
                    int(x) for x in np.asarray(batch[iname], dtype=np.int64).ravel()
                ]
        step_constants = {
            k: np.asarray(batch[k], dtype=np.float64)
            for k in self._input_const_keys
            if k in batch
        }
        return default_targets, named_targets, named_ids, step_constants

    def compile(self, batch: dict[str, np.ndarray], step: int):
        from ygaraty.training.transformer import StepPlan

        default_targets, named_targets, named_ids, step_constants = (
            self._extract_step_bindings(batch)
        )
        Task = self._Task
        tasks = list(self._tasks)
        for idx in self._ce_indices:
            t = tasks[idx]
            tname = t.attrs.get("target_name")
            tvals = (
                named_targets[tname]
                if (tname and tname in named_targets)
                else default_targets
            )
            attrs = dict(t.attrs, targets=tvals)
            if "count" in attrs:
                ignore = attrs.get("ignore_index")
                attrs["count"] = max(1, sum(1 for x in tvals if x != ignore))
            tasks[idx] = Task(t.id, t.op, t.inputs, t.shape, attrs)
        for idx in self._id_indices:
            t = tasks[idx]
            iname = t.attrs.get("input_name")
            if iname and iname in named_ids:
                attrs = dict(t.attrs)
                if "ids" in attrs:
                    attrs["ids"] = named_ids[iname]
                if "src_ids" in attrs:
                    attrs["src_ids"] = named_ids[iname]
                tasks[idx] = Task(t.id, t.op, t.inputs, t.shape, attrs)
        for idx in self._step_indices:
            t = tasks[idx]
            tasks[idx] = Task(t.id, t.op, t.inputs, t.shape, dict(t.attrs, step=step))
        constants = dict(self._static_constants)
        constants.update(step_constants)
        return StepPlan(
            tasks,
            constants,
            self._parameters,
            self._updates,
            self._loss,
            step,
            self._state_parameters,
        )

    def round_bundle(self, assignment, batches, *, start_step=0):
        plans = [
            self.compile(batch, start_step + i + 1).describe()
            for i, batch in enumerate(batches)
        ]
        if len(plans) != assignment.steps:
            raise ValueError("Expected one batch per local step")
        return dict(
            format="ygaraty-diloco-round-v1",
            assignment=dict(
                round_id=assignment.round_id,
                version=assignment.version,
                worker=assignment.worker,
                steps=assignment.steps,
                weights={
                    n: dict(shape=list(a.shape), data=a.ravel().tolist())
                    for n, a in assignment.weights.items()
                },
            ),
            plans=plans,
        )

    def round_binary(self, assignment, batches, *, start_step=0):
        steps_meta = []
        tensors = {}
        for i, batch in enumerate(batches):
            step = start_step + i + 1
            default_targets, named_targets, named_ids, step_constants = (
                self._extract_step_bindings(batch)
            )
            s_meta: dict = dict(
                step=step,
                plan_id=self._template_id,
                targets=default_targets,
                constants=list(step_constants),
            )
            if named_targets:
                s_meta["named_targets"] = named_targets
            if named_ids:
                s_meta["named_ids"] = named_ids
            steps_meta.append(s_meta)
            for ckey, arr in step_constants.items():
                tensors[f"s/{i}/{ckey}"] = arr
        if len(steps_meta) != assignment.steps:
            raise ValueError("Expected one batch per local step")
        return dict(
            format="ygaraty-diloco-round-v2",
            assignment=dict(
                round_id=assignment.round_id,
                version=assignment.version,
                worker=assignment.worker,
                steps=assignment.steps,
            ),
            steps=steps_meta,
        ), tensors

    def evaluate_batches(self, weights, val_batches):
        from ygaraty.runtime.local import execute_plan

        losses = []
        for batch in val_batches:
            plan = self.compile(batch, 1)
            env = {k: np.asarray(v, dtype=np.float64) for k, v in plan.constants.items()}
            for name, pid in plan.parameters.items():
                env[pid] = np.asarray(weights[name], dtype=np.float64)
            # Disable dropout during evaluation
            fwd_tasks = []
            for t in plan.tasks[: self._loss_task_count]:
                if t.op == "dropout":
                    fwd_tasks.append(
                        self._Task(
                            t.id,
                            t.op,
                            t.inputs,
                            t.shape,
                            dict(t.attrs, prob=0.0, seed=0),
                        )
                    )
                else:
                    fwd_tasks.append(t)
            out = execute_plan(fwd_tasks, env, [plan.loss])
            losses.append(float(out[plan.loss].item()))
        return dict(
            loss=float(np.mean(losses)) if losses else 0.0,
            examples=len(val_batches) * int(self.bundle.batch_size),
        )


class GenericDatasetAdapter:
    """Deterministic, replayable dataset wrapper for any ``DiLoCoRecipeBundle``."""

    def __init__(self, bundle, resolved_data: dict, *, seed: int = 2026):
        self.bundle = bundle
        self.train_tokens = resolved_data.get("train_tokens")
        self.val_tokens = resolved_data.get("val_tokens")
        self.train_arrays = resolved_data.get("train_arrays")
        self.val_arrays = resolved_data.get("val_arrays")
        self.source = str(resolved_data.get("source", "synthetic"))
        self.name = f"{bundle.name}:{self.source}"
        self._seed = seed

        digest = hashlib.sha256(self.name.encode())
        digest.update(
            json.dumps(bundle.input_schema, sort_keys=True, separators=(",", ":")).encode()
        )
        if self.train_tokens is not None:
            digest.update(str(self.train_tokens.shape).encode())
            digest.update(np.asarray(self.train_tokens[:4096]).tobytes())
        if self.train_arrays:
            for k in sorted(self.train_arrays):
                arr = np.asarray(self.train_arrays[k])
                digest.update(k.encode())
                digest.update(str(arr.shape).encode())
                digest.update(arr[:64].tobytes())
        self.sha256 = digest.hexdigest()

    def batches(self, worker, workers, step, steps, batch_size, seed):
        from .lan_diloco_transformer import (
            sample_batch_from_arrays,
            sample_schema_batch,
            sample_token_schema_batch,
        )

        # Slice deterministic per-worker shard if backed by arrays or tokens
        worker_arrays = None
        if self.train_arrays:
            n_total = int(next(iter(self.train_arrays.values())).shape[0])
            if n_total >= workers:
                shard_len = n_total // workers
                lo = worker * shard_len
                hi = n_total if worker == workers - 1 else (worker + 1) * shard_len
                worker_arrays = {k: v[lo:hi] for k, v in self.train_arrays.items()}
            else:
                worker_arrays = self.train_arrays
        worker_tokens = None
        if self.train_tokens is not None and len(self.train_tokens) > 0:
            shard_len = len(self.train_tokens) // max(1, workers)
            if shard_len > 0:
                worker_tokens = self.train_tokens[
                    worker * shard_len : (worker + 1) * shard_len
                ]
            else:
                worker_tokens = self.train_tokens

        for offset in range(steps):
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), int(worker), int(step + offset)])
            )
            if worker_arrays is not None:
                yield sample_batch_from_arrays(
                    worker_arrays,
                    self.bundle.input_schema,
                    rng,
                    input_vocabs=self.bundle.input_vocabs,
                    target_classes=self.bundle.target_classes,
                )
            elif worker_tokens is not None:
                yield sample_token_schema_batch(
                    worker_tokens,
                    self.bundle.input_schema,
                    self.bundle.input_vocabs,
                    self.bundle.target_classes,
                    rng,
                )
            else:
                yield sample_schema_batch(
                    self.bundle.input_schema,
                    self.bundle.input_vocabs,
                    self.bundle.target_classes,
                    rng,
                )

    def evaluate(self, recipe, weights, eval_examples):
        from .lan_diloco_transformer import (
            sample_batch_from_arrays,
            sample_schema_batch,
            sample_token_schema_batch,
        )

        bs = max(1, int(self.bundle.batch_size))
        n_batches = max(1, min(8, (int(eval_examples) + bs - 1) // bs))
        rng = np.random.default_rng(self._seed + 999)
        val_batches = []
        for _ in range(n_batches):
            if self.val_arrays:
                val_batches.append(
                    sample_batch_from_arrays(
                        self.val_arrays,
                        self.bundle.input_schema,
                        rng,
                        input_vocabs=self.bundle.input_vocabs,
                        target_classes=self.bundle.target_classes,
                    )
                )
            elif self.val_tokens is not None and len(self.val_tokens) > 0:
                val_batches.append(
                    sample_token_schema_batch(
                        self.val_tokens,
                        self.bundle.input_schema,
                        self.bundle.input_vocabs,
                        self.bundle.target_classes,
                        rng,
                    )
                )
            else:
                val_batches.append(
                    sample_schema_batch(
                        self.bundle.input_schema,
                        self.bundle.input_vocabs,
                        self.bundle.target_classes,
                        rng,
                    )
                )
        return recipe.evaluate_batches(weights, val_batches)


@dataclass(frozen=True)
class TrainingConfig:
    num_workers: int
    rounds: int = 10
    local_steps: int = 5
    batch_size: int = 8
    channels: tuple = (8, 16, 16)
    learning_rate: float = 0.001
    optimizer: str = "adam"
    muon_learning_rate: float = 0.02
    muon_momentum: float = 0.95
    muon_steps: int = 5
    outer_learning_rate: float = 0.7
    momentum: float = 0.9
    seed: int = 2026
    eval_examples: int = 256
    eval_interval: int = 1
    round_timeout: float = 600
    lease_seconds: float = 45
    max_retries: int = 3
    precision: str = "webgpu"
    recipe_path: str | None = None

    def __post_init__(self):
        max_workers = 64 if self.recipe_path is not None else 4
        max_local = 10000 if self.recipe_path is not None else 100
        max_batch = 1024 if self.recipe_path is not None else 32
        for name, low, high in (
            ("num_workers", 1, max_workers),
            ("rounds", 1, 100000),
            ("local_steps", 1, max_local),
            ("batch_size", 1, max_batch),
            ("seed", 0, 2**32 - 1),
            ("eval_examples", 1, 10000),
            ("eval_interval", 1, 100000),
            ("max_retries", 0, 100),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        for name in ("round_timeout", "lease_seconds"):
            value = getattr(self, name)
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        if self.precision not in ("webgpu", "float64"):
            raise ValueError("Unknown training precision")
        if self.recipe_path is None:
            if (
                not isinstance(self.channels, (tuple, list))
                or len(self.channels) != 3
                or any(
                    type(n) is not int or not 1 <= n <= 32 for n in self.channels
                )
            ):
                raise ValueError(
                    "Browser training supports three channel counts in 1..32"
                )
            if self.batch_size * self.local_steps > 256:
                raise ValueError("Use at most 256 samples per worker per round")
            self.recipe()  # Validate model/inner optimizer without allocating weights.
        self.outer()

    def recipe(self):
        if self.recipe_path is not None:
            from .recipe_loader import load_recipe_file

            bundle = load_recipe_file(self.recipe_path).to_diloco_bundle()
            return RecipeSessionAdapter(bundle, seed=self.seed)
        return ConvNetRecipe(
            dict(
                in_channels=1,
                height=28,
                width=28,
                channels=list(self.channels),
                residual=True,
            ),
            learning_rate=self.learning_rate,
            optimizer_kind=self.optimizer,
            muon_learning_rate=self.muon_learning_rate,
            muon_momentum=self.muon_momentum,
            muon_steps=self.muon_steps,
            max_batch=self.batch_size,
        )

    def outer(self):
        return DiLoCoConfig(
            self.local_steps,
            self.outer_learning_rate,
            self.momentum,
            bool(self.momentum),
        )


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def implementation_hash():
    """Bind recovery and experiment reports to the actual installed sources."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in (".py", ".mjs"):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


class TrainingSession:
    def __init__(
        self,
        config,
        dataset,
        directory,
        *,
        resume=False,
        clock=time.monotonic,
        recipe_bundle=None,
    ):
        self.config, self.dataset = config, dataset
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.directory / "checkpoint.json"
        if recipe_bundle is not None:
            self.recipe = RecipeSessionAdapter(recipe_bundle, seed=config.seed)
        else:
            self.recipe = config.recipe()
        self.coordinator = Coordinator(
            self.recipe.initial_weights(config.seed), config.outer()
        )
        self.members = tuple(f"worker-{i}" for i in range(config.num_workers))
        if hasattr(dataset, "train_images") and len(dataset.train_images) < config.num_workers:
            raise ValueError("Not enough training samples for membership")
        cfg_dict = asdict(config)
        if cfg_dict.get("recipe_path") is None:
            cfg_dict.pop("recipe_path", None)
        self.identity = dict(
            format="ygaraty-network-diloco/v1",
            config=cfg_dict,
            dataset=dict(name=dataset.name, sha256=dataset.sha256),
            implementation_sha256=implementation_hash(),
        )
        self.identity = json.loads(json.dumps(self.identity))
        self.states = {w: dict(step=0, moments=None) for w in self.members}
        self.states_np = {w: dict(step=0, moments=None) for w in self.members}
        self.receipts, self.metrics = {}, []
        self.clock, self.lock = clock, threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.encoded_bundles = {}
        self.encoded_binary_bundles = {}
        self.join_token = secrets.token_urlsafe(32)
        self.clients, self.staged, self.bundles = {}, {}, {}
        self.started = None
        self.retries = 0
        self.error = None
        if resume:
            self._restore(recovery.load(self.path))
        elif self.path.exists():
            raise ValueError(
                "Checkpoint exists; use --resume or a new --run-dir"
            )
        else:
            self.metrics.append(
                dict(
                    version=0,
                    evaluation=dataset.evaluate(
                        self.recipe,
                        self.coordinator.weights,
                        config.eval_examples,
                    ),
                )
            )
            self._save()

    def _snapshot(self):
        return dict(
            identity=self.identity,
            coordinator=recovery.pack(self.coordinator.checkpoint()),
            states=self.states,
            receipts=self.receipts,
            metrics=self.metrics,
        )

    def _save(self):
        recovery.save(self.path, self._snapshot())

    def _restore(self, saved):
        if saved["identity"] != self.identity:
            raise ValueError(
                "Checkpoint dataset or training configuration changed"
            )
        self.coordinator.restore(recovery.unpack(saved["coordinator"]))
        version = self.coordinator.version
        if (
            not 0 <= version <= self.config.rounds
            or set(saved["states"]) != set(self.members)
            or len(saved["metrics"]) != version + 1
            or len(self.coordinator.history) != version
        ):
            raise ValueError("Incomplete committed training checkpoint")
        states_np = {}
        for worker, state in saved["states"].items():
            moments = optimizer_state(
                state,
                self.coordinator.weights,
                version * self.config.local_steps,
                self.recipe.moment_names(),
            )
            states_np[worker] = dict(
                step=state["step"],
                moments=moments if state["moments"] is not None else None,
            )
        self.states, self.receipts, self.metrics = (
            saved["states"],
            saved["receipts"],
            saved["metrics"],
        )
        self.states_np = states_np

    def _abort(self, reason):
        self.coordinator.abort_round()
        self.staged, self.bundles, self.started = {}, {}, None
        self.retries += 1
        if self.retries > self.config.max_retries:
            self.error = (
                reason + "; retry limit reached; restart with --resume"
            )

        self.encoded_bundles.clear()
        self.encoded_binary_bundles.clear()
        self.changed.notify_all()

    def tick(self):
        """Called by the server timer as well as requests, even with no clients."""
        with self.lock:
            now = self.clock()
            expired = {
                w
                for w, c in self.clients.items()
                if now - c["seen"] >= self.config.lease_seconds
            }
            overdue = (
                self.started is not None
                and now - self.started >= self.config.round_timeout
            )
            if self.started is not None and (expired or overdue):
                # Completed workers can stay. Pending slots become replaceable;
                # all tentative moments roll back to the committed generation.
                evicted = expired | (
                    set(self.coordinator.pending) if overdue else set()
                )
                self._abort(
                    "Round deadline exceeded"
                    if overdue
                    else "Contributor disconnected"
                )
                expired |= evicted
            for worker in expired:
                self.clients.pop(worker, None)
            if expired:
                self.changed.notify_all()

    def join(self, token, client_id):
        with self.lock:
            if not secrets.compare_digest(token, self.join_token):
                raise PermissionError("Invalid contributor link")
            if (
                not isinstance(client_id, str)
                or not 16 <= len(client_id) <= 128
            ):
                raise ValueError("Invalid client identity")
            self.tick()
            if self.error or self.coordinator.version == self.config.rounds:
                return self.status()
            for worker, client in self.clients.items():
                if client["id"] == client_id:
                    client["seen"] = self.clock()
                    return dict(
                        worker=worker,
                        token=client["token"],
                        precision=self.config.precision,
                        heartbeat_seconds=min(
                            10, self.config.lease_seconds / 3
                        ),
                    )
            for worker in self.members:
                if worker not in self.clients:
                    self.clients[worker] = dict(
                        id=client_id,
                        token=secrets.token_urlsafe(32),
                        seen=self.clock(),
                    )
                    self.changed.notify_all()
                    return dict(
                        worker=worker,
                        token=self.clients[worker]["token"],
                        precision=self.config.precision,
                        heartbeat_seconds=min(
                            10, self.config.lease_seconds / 3
                        ),
                    )
            raise ValueError("All worker slots are occupied")

    def authenticate(self, worker, token):
        self.tick()
        client = self.clients.get(worker)
        if not client or not secrets.compare_digest(client["token"], token):
            raise PermissionError(
                "Worker lease expired; rejoin with the contributor link"
            )
        client["seen"] = self.clock()

    def status(self, *, include_metrics=True):
        with self.lock:
            self.tick()
            return dict(
                state="failed"
                if self.error
                else "complete"
                if self.coordinator.version == self.config.rounds
                else "training"
                if self.started is not None
                else "waiting",
                version=self.coordinator.version,
                rounds=self.config.rounds,
                connected=len(self.clients),
                required=len(self.members),
                pending=list(self.coordinator.pending),
                retries=self.retries,
                error=self.error,
                **(
                    {"metrics": copy.deepcopy(self.metrics)}
                    if include_metrics
                    else {}
                ),
            )

    def _assignment(self, worker, token, *, include_metrics=False):
        """Borrow an internal bundle under the session lock; never expose it."""
        self.authenticate(worker, token)
        status = self.status(include_metrics=include_metrics)
        if status["state"] in ("failed", "complete") or len(
            self.clients
        ) != len(self.members):
            return status
        if self.started is None:
            self.coordinator.begin_round(self.members)
            self.started = self.clock()
        if worker in self.staged:
            return dict(state="submitted", version=self.coordinator.version)
        if worker not in self.bundles:
            step = self.states[worker]["step"]
            batches = self.dataset.batches(
                self.members.index(worker),
                len(self.members),
                step,
                self.config.local_steps,
                self.config.batch_size,
                self.config.seed,
            )
            self.bundles[worker] = dict(
                state="assignment",
                optimizer=copy.deepcopy(self.states[worker]),
                **self.recipe.round_bundle(
                    self.coordinator.assignment(worker),
                    batches,
                    start_step=step,
                ),
            )
        return self.bundles[worker]

    def assignment(self, worker, token):
        """Return an isolated Python value for direct callers."""
        with self.lock:
            return copy.deepcopy(
                self._assignment(worker, token, include_metrics=True)
            )

    def assignment_bytes(self, worker, token, *, wait_seconds=20):
        """Bounded long poll with immutable, per-round JSON response caching.

        Waiting releases the session lock. Join, commit and rollback wake all
        waiters; each wake rechecks authentication and the committed generation.
        No uncommitted state is acknowledged or persisted by this cache.
        """
        if (
            type(wait_seconds) not in (int, float)
            or not math.isfinite(wait_seconds)
            or not 0 <= wait_seconds <= 20
        ):
            raise ValueError(
                "Assignment wait must be between 0 and 20 seconds"
            )
        deadline = time.monotonic() + wait_seconds
        with self.changed:
            while True:
                bundle = self._assignment(worker, token)
                if bundle["state"] == "assignment":
                    encoded = self.encoded_bundles.get(worker)
                    if encoded is None:
                        encoded = json.dumps(
                            bundle, allow_nan=False, separators=(",", ":")
                        ).encode()
                        # At most four current-round responses, 16 MiB each.
                        # Larger valid plans still work without retaining bytes.
                        if len(encoded) <= recovery.LIMIT:
                            self.encoded_bundles[worker] = encoded
                    return encoded
                remaining = deadline - time.monotonic()
                if bundle["state"] in ("complete", "failed") or remaining <= 0:
                    return json.dumps(bundle, allow_nan=False).encode()
                self.changed.wait(remaining)

    def plan_template_bytes(self, worker, token, plan_id):
        with self.lock:
            self.authenticate(worker, token)
            return self.recipe.plan_template_bytes(plan_id)

    def _binary_assignment(self, worker, token):
        self.authenticate(worker, token)
        status = self.status(include_metrics=False)
        if status["state"] in ("failed", "complete") or len(
            self.clients
        ) != len(self.members):
            return status, None
        if self.started is None:
            self.coordinator.begin_round(self.members)
            self.started = self.clock()
        if worker in self.staged:
            return dict(state="submitted", version=self.coordinator.version), None
        encoded_entry = self.encoded_binary_bundles.get(worker)
        if encoded_entry is None:
            step = self.states_np[worker]["step"]
            batches = self.dataset.batches(
                self.members.index(worker),
                len(self.members),
                step,
                self.config.local_steps,
                self.config.batch_size,
                self.config.seed,
            )
            assignment = self.coordinator.assignment(worker)
            meta, step_tensors = self.recipe.round_binary(
                assignment, batches, start_step=step
            )
            tensors = {f"w/{n}": arr for n, arr in assignment.weights.items()}
            worker_moments = self.states_np[worker]["moments"]
            if worker_moments is not None:
                for kind in ("m", "v"):
                    for name, arr in worker_moments[kind].items():
                        tensors[f"{kind}/{name}"] = arr
            tensors.update(step_tensors)
            metadata = dict(
                state="assignment",
                optimizer=dict(
                    step=step,
                    moment_names=self.recipe.moment_names()
                    if worker_moments is not None
                    else None,
                ),
                **meta,
            )
            total_f64_bytes = sum(np.asarray(arr).size * 8 for arr in tensors.values())
            dtypes = (
                {k: "f32le" for k in tensors}
                if (
                    isinstance(self.recipe, RecipeSessionAdapter)
                    and total_f64_bytes > 16 * 1024 * 1024
                )
                else None
            )
            media_type, encoded = tensor_transport.encode_http(
                metadata, tensors, dtypes=dtypes
            )
            encoded_entry = (media_type, encoded)
            if len(encoded) <= recovery.LIMIT:
                self.encoded_binary_bundles[worker] = encoded_entry
        return dict(state="assignment"), encoded_entry

    def assignment_frame(self, worker, token, *, wait_seconds=20):
        """Bounded long poll returning YGT1 binary frame or stream for active assignments."""
        if (
            type(wait_seconds) not in (int, float)
            or not math.isfinite(wait_seconds)
            or not 0 <= wait_seconds <= 20
        ):
            raise ValueError(
                "Assignment wait must be between 0 and 20 seconds"
            )
        deadline = time.monotonic() + wait_seconds
        with self.changed:
            while True:
                status, encoded_entry = self._binary_assignment(worker, token)
                if encoded_entry is not None:
                    return encoded_entry
                remaining = deadline - time.monotonic()
                if status["state"] in ("complete", "failed") or remaining <= 0:
                    return (
                        "application/json",
                        json.dumps(status, allow_nan=False).encode(),
                    )
                self.changed.wait(remaining)

    def submit_frame(
        self,
        worker,
        token,
        frame_bytes,
        *,
        content_type: str = tensor_transport.CONTENT_TYPE,
    ):
        metadata, tensors = tensor_transport.decode_http(
            content_type, frame_bytes
        )
        with self.lock:
            self.authenticate(worker, token)
            res_meta = metadata.get("result")
            opt_meta = metadata.get("optimizer")
            stats = metadata.get("stats", {})
            if (
                not isinstance(res_meta, dict)
                or not isinstance(opt_meta, dict)
                or not isinstance(stats, dict)
            ):
                raise ValueError("Malformed binary round result")
            if len(json.dumps(stats)) > 8192:
                raise ValueError("Worker statistics exceed 8 KiB")
            if res_meta.get("worker") != worker:
                raise ValueError("Foreign worker result")
            digest = hashlib.sha256(frame_bytes).hexdigest()
            round_id = res_meta["round_id"]
            for receipt in (
                self.receipts.get(worker),
                self.staged.get(worker),
            ):
                if receipt and receipt["round_id"] == round_id:
                    if receipt["digest"] != digest:
                        raise ValueError(
                            "Conflicting retry of a submitted result"
                        )
                    return dict(
                        accepted=True, version=self.coordinator.version
                    )
            expected_step = (
                self.coordinator.version + 1
            ) * self.config.local_steps
            if opt_meta.get("step") != expected_step:
                raise ValueError("Unexpected optimizer step")
            expected_keys = {f"g/{n}" for n in self.coordinator.weights}
            moment_names = self.recipe.moment_names()
            for kind in ("m", "v"):
                expected_keys.update(f"{kind}/{n}" for n in moment_names[kind])
            if set(tensors) != expected_keys:
                raise ValueError("Binary result tensor set mismatch")
            gradient = {
                n: tensors[f"g/{n}"] for n in self.coordinator.weights
            }
            moments = {"m": {}, "v": {}}
            for kind in ("m", "v"):
                for name in moment_names[kind]:
                    arr = tensors[f"{kind}/{name}"]
                    if arr.shape != self.coordinator.weights[name].shape:
                        raise ValueError(f"Moment shape mismatch: {name}")
                    if kind == "v" and (arr < 0).any():
                        raise ValueError(f"Negative variance moment: {name}")
                    moments[kind][name] = arr
            result = RoundResult(
                round_id,
                res_meta["version"],
                res_meta["worker"],
                res_meta["steps"],
                gradient,
                tuple(res_meta["losses"]),
            )
            self.coordinator.submit(result)
            self.staged[worker] = dict(
                round_id=result.round_id,
                digest=digest,
                optimizer=dict(
                    step=expected_step,
                    moments={
                        kind: describe_tensors(values)
                        for kind, values in moments.items()
                    },
                ),
                optimizer_np=dict(step=expected_step, moments=moments),
                stats=copy.deepcopy(stats),
            )
            if not self.coordinator.pending:
                self._commit()
            return dict(accepted=True, version=self.coordinator.version)

    def submit(self, worker, token, payload):
        with self.lock:
            self.authenticate(worker, token)
            if (
                not isinstance(payload, dict)
                or not isinstance(payload.get("result"), dict)
                or not isinstance(
                    payload["result"].get("pseudo_gradient"), dict
                )
                or any(
                    not isinstance(v, dict)
                    for v in payload["result"]["pseudo_gradient"].values()
                )
            ):
                raise ValueError("Malformed round result")
            if (
                not isinstance(payload.get("stats", {}), dict)
                or len(json.dumps(payload.get("stats", {}))) > 8192
            ):
                raise ValueError("Worker statistics exceed 8 KiB")
            digest = fingerprint(payload)
            result = RoundResult.from_description(payload["result"])
            if result.worker != worker:
                raise ValueError("Foreign worker result")
            for receipt in (
                self.receipts.get(worker),
                self.staged.get(worker),
            ):
                if receipt and receipt["round_id"] == result.round_id:
                    if receipt["digest"] != digest:
                        raise ValueError(
                            "Conflicting retry of a submitted result"
                        )
                    return dict(
                        accepted=True, version=self.coordinator.version
                    )
            expected_step = (
                self.coordinator.version + 1
            ) * self.config.local_steps
            moments = optimizer_state(
                payload["optimizer"],
                self.coordinator.weights,
                expected_step,
                self.recipe.moment_names(),
            )
            self.coordinator.submit(result)
            self.staged[worker] = dict(
                round_id=result.round_id,
                digest=digest,
                optimizer=dict(
                    step=expected_step,
                    moments={
                        kind: describe_tensors(values)
                        for kind, values in moments.items()
                    },
                ),
                optimizer_np=dict(step=expected_step, moments=moments),
                stats=copy.deepcopy(payload.get("stats", {})),
            )
            if not self.coordinator.pending:
                self._commit()
            return dict(accepted=True, version=self.coordinator.version)

    def _commit(self):
        # Only the durable checkpoint constitutes a commit. Never ACK a final
        # result while its global weights and every worker's moments are split.
        before = recovery.load(self.path)
        try:
            record = self.coordinator.commit_round()
            record["seconds"] = self.clock() - self.started
            if (
                self.coordinator.version % self.config.eval_interval == 0
                or self.coordinator.version == self.config.rounds
            ):
                record["evaluation"] = self.dataset.evaluate(
                    self.recipe,
                    self.coordinator.weights,
                    self.config.eval_examples,
                )
            record["worker_stats"] = {
                w: s["stats"] for w, s in self.staged.items()
            }
            self.states = {w: s["optimizer"] for w, s in self.staged.items()}
            self.states_np = {
                w: s["optimizer_np"] for w, s in self.staged.items()
            }
            self.receipts = {
                w: {k: s[k] for k in ("round_id", "digest")}
                for w, s in self.staged.items()
            }
            self.metrics.append(record)
            self._save()
            # Evaluation/checkpoint I/O holds the session lock. Heartbeats
            # queued behind that work must not expire healthy contributors.
            for client in self.clients.values():
                client["seen"] = self.clock()
        except Exception:
            self.coordinator.abort_round()
            self._restore(before)
            self.error = "Round commit failed; inspect server error and restart with --resume"
            raise
        finally:
            self.staged, self.bundles, self.started = {}, {}, None
            self.encoded_bundles.clear()
            self.encoded_binary_bundles.clear()
            self.changed.notify_all()
        self.retries = 0
        print(json.dumps(record, allow_nan=False), flush=True)
