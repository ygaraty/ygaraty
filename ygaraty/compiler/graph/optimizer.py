"""Append worker-side optimizer tasks without executing or storing tensors."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .plan import MAX_OUTPUT_BYTES
from .shapes import regions
from .tasks import Input, Task


def adam_options(config: Mapping[str, Any]) -> dict[str, float]:
    """Validate optimizer settings, preserving defaults and ranges."""
    options = dict(
        beta1=config.get("beta1", 0.9),
        beta2=config.get("beta2", 0.999),
        epsilon=config.get("epsilon", 1e-8),
        clip_norm=config.get("clip_norm", 0.0),
    )
    if not all(
        isinstance(v, (float, int)) and math.isfinite(v)
        for v in options.values()
    ):
        raise ValueError("Optimizer settings must be finite numbers")
    if (
        not 0 <= options["beta1"] < 1
        or not 0 <= options["beta2"] < 1
        or options["epsilon"] <= 0
        or options["clip_norm"] < 0
    ):
        raise ValueError("Invalid optimizer settings")
    return options


class OptimizerPlanBuilder:
    """One append operation: clipping, update kernels and output assembly."""

    def __init__(
        self,
        tasks: Sequence[Task],
        shapes: Mapping[str, tuple[int, int]],
        tile_size: int,
        learning_rate: float,
        optimizer: str = "sgd",
        step: int = 1,
        options: Mapping[str, Any] | None = None,
        fused_bytes: int | None = None,
    ) -> None:
        if optimizer not in ("sgd", "adam") or step < 1:
            raise ValueError("Invalid optimizer or update index")
        self.options = adam_options(options or {})
        self.tasks = list(tasks)
        self.shapes, self.tile_size = shapes, tile_size
        self.learning_rate, self.optimizer = learning_rate, optimizer
        self.step, self.fused_bytes = step, fused_bytes
        self.updated: dict[str, str] = {}

    def _norm(self, parameters, gradients):
        if not self.options["clip_norm"]:
            return
        squares = []
        for parameter in parameters:
            for region in regions(self.shapes[parameter], self.tile_size):
                ident = f"norm/{parameter}/{region[0]}/{region[2]}"
                self.tasks.append(
                    Task(
                        ident,
                        "sum_squares",
                        [Input(gradients[parameter], region)],
                        (1, 1),
                    )
                )
                squares.append(Input(ident))
        self.tasks.append(
            Task("gradient_squares", "add_many", squares, (1, 1))
        )

    def _gradient(self, ident, gradient, region, shape):
        reference = Input(gradient, region)
        if self.options["clip_norm"]:
            self.tasks.append(
                Task(
                    ident + "/clip",
                    "clip_gradient",
                    [reference, Input("gradient_squares")],
                    shape,
                    self.options,
                )
            )
            reference = Input(ident + "/clip")
        return reference

    def _fused(self, parameter, gradient, parts, positions):
        rows, columns = self.shapes[parameter]
        # Admission counts four times the bytes of four inputs and three
        # outputs.
        band = max(
            1,
            min(
                rows,
                self.fused_bytes // (4 * 7 * 8 * columns),
                MAX_OUTPUT_BYTES // (3 * 8 * columns),
            ),
        )
        for start in range(0, rows, band):
            stop = min(rows, start + band)
            region, count = [start, stop, 0, columns], stop - start
            ident = f"update/{parameter}/{start}/0"
            grad = self._gradient(ident, gradient, region, (count, columns))
            inputs = [
                Input(name, region)
                for name in (
                    parameter,
                    f"adam_m_{parameter}",
                    f"adam_v_{parameter}",
                )
            ]
            self.tasks.append(
                Task(
                    ident,
                    "adam_step",
                    [*inputs, grad],
                    (3 * count, columns),
                    dict(
                        self.options,
                        step=self.step,
                        learning_rate=self.learning_rate,
                        upload_rows=[count, count, count],
                    ),
                )
            )
            for index, name in enumerate(
                (f"adam_m_{parameter}", f"adam_v_{parameter}", parameter)
            ):
                parts[name].append(
                    Input(
                        ident, [index * count, (index + 1) * count, 0, columns]
                    )
                )
            positions.append(region)

    def _tiled(self, parameter, gradient, parts, positions):
        for region in regions(self.shapes[parameter], self.tile_size):
            start, stop, left, right = region
            shape = (stop - start, right - left)
            ident = f"update/{parameter}/{start}/{left}"
            grad = self._gradient(ident, gradient, region, shape)
            if self.optimizer == "adam":
                moments = []
                for moment in ("m", "v"):
                    name, mid = (
                        f"adam_{moment}_{parameter}",
                        ident + "/" + moment,
                    )
                    self.tasks.append(
                        Task(
                            mid,
                            "adam_" + moment,
                            [Input(name, region), grad],
                            shape,
                            self.options,
                        )
                    )
                    parts[name].append(Input(mid))
                    moments.append(Input(mid))
                self.tasks.append(
                    Task(
                        ident,
                        "adam_update",
                        [Input(parameter, region), *moments],
                        shape,
                        dict(
                            self.options,
                            step=self.step,
                            learning_rate=self.learning_rate,
                        ),
                    )
                )
            else:
                self.tasks.append(
                    Task(
                        ident,
                        "sgd",
                        [Input(parameter, region), grad],
                        shape,
                        {"learning_rate": self.learning_rate},
                    )
                )
            parts[parameter].append(Input(ident))
            positions.append(region)

    def _assemble(self, parameter, parts, positions):
        for name, references in parts.items():
            ident = "updated/" + name
            shape = self.shapes[parameter]
            self.tasks.append(
                Task(
                    ident,
                    "assemble",
                    references,
                    tuple(shape),
                    {"shape": list(shape), "blocks": positions},
                )
            )
            self.updated[name] = ident

    def build(
        self,
        parameters: Sequence[str],
        gradients: Mapping[str, str],
    ) -> tuple[list[Task], dict[str, str]]:
        """Append once to this builder; use a new builder for each update
        plan.
        """
        self._norm(parameters, gradients)
        for parameter in parameters:
            names = [parameter]
            if self.optimizer == "adam":
                names += [f"adam_m_{parameter}", f"adam_v_{parameter}"]
            parts, positions = {name: [] for name in names}, []
            method = (
                self._fused
                if self.optimizer == "adam" and self.fused_bytes
                else self._tiled
            )
            method(parameter, gradients[parameter], parts, positions)
            self._assemble(parameter, parts, positions)
        return self.tasks, self.updated


def with_optimizer(
    tasks,
    shapes,
    parameters,
    gradients,
    tile_size,
    learning_rate,
    optimizer="sgd",
    step=1,
    options=None,
    fused_bytes=None,
):
    """Compatibility wrapper for clipping, tiled or fused updates and
    assembly.
    """
    builder = OptimizerPlanBuilder(
        tasks,
        shapes,
        tile_size,
        learning_rate,
        optimizer,
        step,
        options,
        fused_bytes,
    )
    return builder.build(parameters, gradients)


def decode_task(description: Mapping[str, Any]) -> Task:
    """Reconstruct the existing task description format."""
    return Task(
        description["id"],
        description["op"],
        [Input(**reference) for reference in description["inputs"]],
        tuple(description["shape"]),
        description["attrs"],
    )


def append_whole_tensor_optimizer(
    tasks: list[Task],
    shapes: Mapping[str, tuple[int, ...]],
    parameters: Mapping[str, str],
    state_parameters: Mapping[str, Mapping[str, str]],
    grads: Mapping[str, str],
    *,
    learning_rate: float,
    optimizer: str = "adamw",
    beta1: float = 0.9,
    beta2: float = 0.98,
    epsilon: float = 1e-8,
    weight_decay: float = 0.0,
    clip_norm: float = 0.0,
    step: int = 1,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_lr_mult: float = 1.0,
    muon_exclude: tuple[str, ...] = ("tok_emb", "lm_head"),
) -> dict[str, str]:
    """Append whole-tensor gradient clipping + AdamW or hybrid Muon+AdamW tasks.

    Shared compiler optimizer pass for resident GPU training graphs (Metal,
    Vulkan, ROCm/HIP) that execute whole-tensor Task schedules.
    """
    import math

    updates: dict[str, str] = {}
    opt_attrs = {"beta1": beta1, "beta2": beta2, "epsilon": epsilon}

    if clip_norm > 0.0:
        ss_inputs: list[Input] = []
        for _name, pid in parameters.items():
            gid = grads[pid]
            tasks.append(Task(f"ss_{pid}", "sum_squares", [Input(gid)], (1, 1)))
            ss_inputs.append(Input(f"ss_{pid}"))
        tasks.append(Task("gnorm_sq", "add_many", ss_inputs, (1, 1)))

    for name, pid in parameters.items():
        sh = tuple(int(d) for d in shapes[name])
        gid = grads[pid]
        mid = state_parameters["m"][name]
        vid = state_parameters["v"][name]
        if clip_norm > 0.0:
            tasks.append(
                Task(
                    f"cg_{pid}",
                    "clip_gradient",
                    [Input(gid), Input("gnorm_sq")],
                    sh,
                    {"clip_norm": clip_norm},
                )
            )
            gid = f"cg_{pid}"

        if optimizer == "sgd":
            tasks.append(
                Task(
                    f"upd_w_{pid}",
                    "sgd",
                    [Input(pid), Input(gid)],
                    sh,
                    {"learning_rate": learning_rate, "lr_scale": 1.0},
                )
            )
            updates[pid] = f"upd_w_{pid}"
            continue

        use_muon = (
            optimizer == "muon"
            and len(sh) == 2
            and sh[0] > 1
            and sh[1] > 1
            and name not in muon_exclude
        )
        if use_muon:
            rows, cols = sh[0], sh[1]
            beta = float(muon_momentum)
            m_tid = f"muon_m_{pid}"
            u_tid = f"muon_u_{pid}"
            tasks.append(
                Task(m_tid, "adam_m", [Input(mid), Input(gid)], sh, {"beta1": beta})
            )
            tasks.append(
                Task(u_tid, "adam_m", [Input(m_tid), Input(gid)], sh, {"beta1": beta})
            )
            tasks.append(
                Task(f"muon_ss_{pid}", "sum_squares", [Input(u_tid)], (1, 1))
            )
            tasks.append(
                Task(
                    f"muon_inv_{pid}",
                    "inverse_norm",
                    [Input(f"muon_ss_{pid}")],
                    (1, 1),
                    {"epsilon": 1e-7},
                )
            )
            x_tid = f"muon_x0_{pid}"
            tasks.append(
                Task(x_tid, "mul", [Input(u_tid), Input(f"muon_inv_{pid}")], sh)
            )
            transposed = rows > cols
            r, c = (cols, rows) if transposed else (rows, cols)
            if transposed:
                xt_init = f"muon_x0t_{pid}"
                tasks.append(Task(xt_init, "transpose", [Input(x_tid)], (r, c)))
                x_tid = xt_init
            fp32 = {"precision": "fp32"}
            for step_i in range(muon_ns_steps):
                xt = f"muon_xt_{pid}_{step_i}"
                a = f"muon_a_{pid}_{step_i}"
                a2 = f"muon_a2_{pid}_{step_i}"
                ba = f"muon_ba_{pid}_{step_i}"
                ca2 = f"muon_ca2_{pid}_{step_i}"
                b = f"muon_b_{pid}_{step_i}"
                bx = f"muon_bx_{pid}_{step_i}"
                ax = f"muon_ax_{pid}_{step_i}"
                x_nxt = f"muon_x_{pid}_{step_i + 1}"
                tasks.append(Task(xt, "transpose", [Input(x_tid)], (c, r)))
                tasks.append(Task(a, "matmul", [Input(x_tid), Input(xt)], (r, r), fp32))
                tasks.append(Task(a2, "matmul", [Input(a), Input(a)], (r, r), fp32))
                tasks.append(Task(ba, "scale", [Input(a)], (r, r), {"factor": -4.7750}))
                tasks.append(Task(ca2, "scale", [Input(a2)], (r, r), {"factor": 2.0315}))
                tasks.append(Task(b, "add", [Input(ba), Input(ca2)], (r, r)))
                tasks.append(Task(bx, "matmul", [Input(b), Input(x_tid)], (r, c), fp32))
                tasks.append(Task(ax, "scale", [Input(x_tid)], (r, c), {"factor": 3.4445}))
                tasks.append(Task(x_nxt, "add", [Input(ax), Input(bx)], (r, c)))
                x_tid = x_nxt
            if transposed:
                x_back = f"muon_xf_{pid}"
                tasks.append(Task(x_back, "transpose", [Input(x_tid)], (rows, cols)))
                x_tid = x_back
            rms_scale = math.sqrt(max(1.0, rows / cols))
            lr_scale = float(muon_lr_mult) * rms_scale
            w_in = pid
            if weight_decay > 0.0:
                w_dec = f"muon_wd_{pid}"
                tasks.append(
                    Task(
                        w_dec,
                        "scale",
                        [Input(pid)],
                        sh,
                        {"factor": 1.0 - learning_rate * muon_lr_mult * weight_decay},
                    )
                )
                w_in = w_dec
            tasks.append(
                Task(
                    f"upd_w_{pid}",
                    "sgd",
                    [Input(w_in), Input(x_tid)],
                    sh,
                    {"learning_rate": learning_rate * lr_scale, "lr_scale": lr_scale},
                )
            )
            updates[pid] = f"upd_w_{pid}"
            updates[mid] = m_tid
        else:
            wd = weight_decay if (len(sh) == 2 and sh[0] > 1 and sh[1] > 1) else 0.0
            upd_attrs = {
                **opt_attrs,
                "learning_rate": learning_rate,
                "weight_decay": wd,
                "step": step,
            }
            tasks.append(Task(f"upd_m_{pid}", "adam_m", [Input(mid), Input(gid)], sh, opt_attrs))
            tasks.append(Task(f"upd_v_{pid}", "adam_v", [Input(vid), Input(gid)], sh, opt_attrs))
            tasks.append(
                Task(
                    f"upd_w_{pid}",
                    "adam_update",
                    [Input(pid), Input(f"upd_m_{pid}"), Input(f"upd_v_{pid}")],
                    sh,
                    upd_attrs,
                )
            )
            updates[pid] = f"upd_w_{pid}"
            updates[mid] = f"upd_m_{pid}"
            updates[vid] = f"upd_v_{pid}"

    return updates
