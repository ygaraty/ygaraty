"""Portable three-layer ConvNet local-step recipe for DiLoCo CPU/WebGPU parity.

Images are NCHW uint8, normalized to [-1,1], matching the small ConvNet pilot.
This is a full-replica path: weights, Adam state and activations fit per
worker.
"""

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from ygaraty.compiler.muon import append_muon, muon_options
from ygaraty.compiler.optimizer import adam_options, with_optimizer
from ygaraty.compiler.plan import admit_plan, split
from ygaraty.compiler.graph.sequence import resolve_views
from ygaraty.compiler.shapes import ShapeTape
from ygaraty.compiler.tasks import Task
from ygaraty.training.transformer import StepPlan


@dataclass(frozen=True)
class ConvBatch:
    images: np.ndarray
    labels: np.ndarray


class ConvNetRecipe:
    kind = "convnet"

    def __init__(
        self,
        config=None,
        *,
        learning_rate=0.001,
        optimizer=None,
        optimizer_kind="adam",
        muon_learning_rate=0.02,
        muon_momentum=0.95,
        muon_steps=5,
        tile_size=512,
        max_batch=16,
    ):
        if type(max_batch) is not int or not 1 <= max_batch <= 256:
            raise ValueError("max_batch must be between 1 and 256")
        self.max_batch = max_batch
        c = dict(
            in_channels=3,
            height=32,
            width=32,
            channels=[32, 64, 128],
            classes=10,
            residual=False,
        )
        if config:
            if set(config) - set(c):
                raise ValueError("Unknown ConvNet configuration")
            c.update(config)
        for name, low, high in [
            ("in_channels", 1, 3),
            ("height", 4, 32),
            ("width", 4, 32),
            ("classes", 2, 100),
        ]:
            if type(c[name]) is not int or not low <= c[name] <= high:
                raise ValueError("Invalid " + name)
        if c["height"] % 4 or c["width"] % 4:
            raise ValueError("Spatial dimensions must be divisible by four")
        if (
            not isinstance(c["channels"], (list, tuple))
            or len(c["channels"]) != 3
            or any(
                type(x) is not int or not 1 <= x <= 128 for x in c["channels"]
            )
        ):
            raise ValueError(
                "Expected three positive channel counts up to 128"
            )
        if type(c["residual"]) is not bool or (
            c["residual"] and c["channels"][1] != c["channels"][2]
        ):
            raise ValueError(
                "Residual block requires equal final channel counts"
            )
        if (
            type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("Invalid learning rate")
        if type(tile_size) is not int or not 1 <= tile_size <= 1024:
            raise ValueError("Invalid optimizer tile size")
        self.config = dict(c, channels=list(c["channels"]))
        self.learning_rate = learning_rate
        self.optimizer = adam_options(optimizer or {})
        if optimizer_kind not in ("adam", "muon"):
            raise ValueError("Unknown local optimizer")
        if (
            type(muon_learning_rate) not in (int, float)
            or not math.isfinite(muon_learning_rate)
            or muon_learning_rate <= 0
        ):
            raise ValueError("Invalid Muon learning rate")
        self.optimizer_kind = optimizer_kind
        self.muon_learning_rate = muon_learning_rate
        self.muon_options = muon_options(muon_momentum, muon_steps)
        self.tile_size = tile_size
        self.specs = {}
        channels = c["in_channels"]
        for index, out in enumerate(c["channels"]):
            self.specs[f"conv{index}.weight"] = dict(
                shape=(out, channels * 9), bound=1 / math.sqrt(channels * 9)
            )
            self.specs[f"conv{index}.bias"] = dict(
                shape=(1, out), bound=1 / math.sqrt(channels * 9)
            )
            channels = out
        self.specs["head.weight"] = dict(
            shape=(channels, c["classes"]), bound=1 / math.sqrt(channels)
        )
        self.specs["head.bias"] = dict(
            shape=(1, c["classes"]), bound=1 / math.sqrt(channels)
        )
        self._template_cache = {}
        self._templates_by_id = {}

    def _template(self, n):
        cached = self._template_cache.get(n)
        if cached is not None:
            return cached
        c = self.config
        labels = np.zeros(n, dtype=np.int64)
        tape = ShapeTape()
        x = tape.declare(
            "images",
            (n, c["in_channels"] * c["height"] * c["width"]),
            dict(kind="zeros"),
        )
        parameters = {
            name: tape.declare(
                name.replace(".", "_"),
                spec["shape"],
                dict(kind="zeros"),
                parameter=True,
            )
            for name, spec in self.specs.items()
        }
        channels, h, w = c["in_channels"], c["height"], c["width"]
        for index, out in enumerate(c["channels"]):
            skip = x
            x = tape.conv2d(
                x,
                parameters[f"conv{index}.weight"],
                parameters[f"conv{index}.bias"],
                channels=channels,
                height=h,
                width=w,
            )
            if index == 2 and c["residual"]:
                x = tape.add(x, skip)
            x = tape.relu(x)
            channels = out
            if index < 2:
                x = tape.pool2d(x, channels=channels, height=h, width=w)
                h, w = h // 2, w // 2
        x = tape.pool2d(x, channels=channels, height=h, width=w, average=True)
        logits = tape.add_bias(
            tape.matmul(x, parameters["head.weight"]), parameters["head.bias"]
        )
        tape.backward(tape.cross_entropy(logits, labels))
        muon = [
            p
            for n_name, p in parameters.items()
            if self.optimizer_kind == "muon"
            and n_name.startswith("conv")
            and n_name.endswith(".weight")
        ]
        aux = [p for p in tape.parameters if p not in muon]
        muon_updates = append_muon(
            tape, muon, self.muon_learning_rate, **self.muon_options
        )
        state_parameters = {"m": {}, "v": {}}
        for name, p in parameters.items():
            if p in muon:
                state_parameters["m"][name] = f"muon_m_{p}"
            else:
                for kind in ("m", "v"):
                    state = f"adam_{kind}_{p}"
                    tape.declare(state, tape.shapes[p], dict(kind="zeros"))
                    state_parameters[kind][name] = state
        tasks, updates = with_optimizer(
            split(tape, self.tile_size),
            tape.shapes,
            aux,
            tape.gradients,
            self.tile_size,
            self.learning_rate,
            "adam",
            1,
            self.optimizer,
        )
        updates.update(muon_updates)
        optimizer_nodes = {
            node.id for node in tape.nodes if node.attrs.get("optimizer")
        }
        for task in tasks:
            if task.id.split("/")[0] in optimizer_nodes or task.id.startswith(
                ("update/", "updated/")
            ):
                task.attrs["optimizer"] = True
        tasks = resolve_views(tape, tasks)
        static_constants = {
            k: np.asarray(v["data"], dtype=np.float64).reshape(v["shape"])
            for k, v in tape.values.items()
            if v.get("kind") == "constant"
        }
        admit_plan(tasks, {k: tape.shapes[k] for k in tape.values}, 256 << 20)
        target_indices = tuple(
            i
            for i, t in enumerate(tasks)
            if t.op in ("cross_entropy", "ce_backward")
        )
        step_indices = tuple(
            i
            for i, t in enumerate(tasks)
            if t.op in ("adam_update", "adam_step")
        )
        template_desc = dict(
            tasks=[t.describe() for t in tasks],
            constants={
                k: dict(shape=list(a.shape), data=a.ravel().tolist())
                for k, a in static_constants.items()
            },
            parameters=parameters,
            updates=updates,
            loss=tape.loss,
            state_parameters=state_parameters,
        )
        template_bytes = json.dumps(
            template_desc, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
        template_id = hashlib.sha256(template_bytes).hexdigest()
        entry = dict(
            tasks=tasks,
            static_constants=static_constants,
            parameters=parameters,
            updates=updates,
            loss=tape.loss,
            state_parameters=state_parameters,
            gradients=tape.gradients,
            logits=logits,
            target_indices=target_indices,
            step_indices=step_indices,
            template_id=template_id,
            template_desc=template_desc,
            template_bytes=template_bytes,
        )
        self._template_cache[n] = entry
        self._templates_by_id[template_id] = entry
        return entry

    def plan_template_bytes(self, plan_id):
        entry = self._templates_by_id.get(plan_id)
        if entry is None:
            raise KeyError(f"Unknown plan template: {plan_id}")
        return entry["template_bytes"]

    def moment_names(self):
        return {
            "m": list(self.specs),
            "v": [
                n
                for n in self.specs
                if not (
                    self.optimizer_kind == "muon"
                    and n.startswith("conv")
                    and n.endswith(".weight")
                )
            ],
        }

    def initial_weights(self, seed=2026):
        rng = np.random.default_rng(seed)
        return {
            name: rng.uniform(-s["bound"], s["bound"], s["shape"])
            for name, s in self.specs.items()
        }

    def _validate_batch(self, batch, step):
        c = self.config
        images = np.asarray(batch.images)
        labels = np.asarray(batch.labels)
        if (
            images.ndim != 4
            or images.shape[1:] != (c["in_channels"], c["height"], c["width"])
            or not 1 <= len(images) <= self.max_batch
        ):
            raise ValueError(
                f"Expected 1..{self.max_batch} NCHW images "
                "with the configured shape"
            )
        if (
            images.dtype != np.uint8
            or labels.shape != (len(images),)
            or labels.dtype.kind not in "iu"
            or np.any(labels < 0)
            or np.any(labels >= c["classes"])
        ):
            raise ValueError("Expected uint8 pixels and valid integer labels")
        if type(step) is not int or step < 1:
            raise ValueError("Invalid optimizer step")
        return images, labels

    def compile(self, batch, step):
        images, labels = self._validate_batch(batch, step)
        n = len(images)
        entry = self._template(n)
        tasks = list(entry["tasks"])
        targets = labels.tolist()
        for idx in entry["target_indices"]:
            t = tasks[idx]
            attrs = dict(t.attrs, targets=targets)
            if "count" in attrs:
                ignore = attrs.get("ignore_index")
                attrs["count"] = sum(1 for x in targets if x != ignore)
            tasks[idx] = Task(t.id, t.op, t.inputs, t.shape, attrs)
        for idx in entry["step_indices"]:
            t = tasks[idx]
            tasks[idx] = Task(
                t.id, t.op, t.inputs, t.shape, dict(t.attrs, step=step)
            )
        constants = dict(entry["static_constants"])
        constants["images"] = (images.astype(np.float64) / 127.5 - 1).reshape(
            n, -1
        )
        plan = StepPlan(
            tasks,
            constants,
            entry["parameters"],
            entry["updates"],
            entry["loss"],
            step,
        )
        plan.state_parameters = entry["state_parameters"]
        plan.gradients = entry["gradients"]
        plan.logits = entry["logits"]
        return plan

    def round_binary(self, assignment, batches, *, start_step=0):
        """Compact per-round metadata and binary tensors using cached plan templates."""
        steps_meta = []
        tensors = {}
        for i, batch in enumerate(batches):
            step = start_step + i + 1
            images, labels = self._validate_batch(batch, step)
            n = len(images)
            entry = self._template(n)
            steps_meta.append(
                dict(
                    step=step,
                    plan_id=entry["template_id"],
                    targets=labels.tolist(),
                    constants=["images"],
                )
            )
            tensors[f"s/{i}/images"] = (
                images.astype(np.float64) / 127.5 - 1
            ).reshape(n, -1)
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

    def predict(self, weights, images):
        """Run just the compiled forward graph for held-out evaluation."""
        from ygaraty.inference.shared import ancestors
        from ygaraty.runtime.local import execute_plan

        plan = self.compile(
            ConvBatch(images, np.zeros(len(images), dtype=np.int64)), 1
        )
        needed = ancestors(plan.tasks, plan.logits)
        tasks = [task for task in plan.tasks if task.id in needed]
        inputs = dict(plan.constants)
        inputs.update({plan.parameters[n]: w for n, w in weights.items()})
        return execute_plan(tasks, inputs, [plan.logits])[plan.logits]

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
