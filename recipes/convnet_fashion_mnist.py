"""Educational Python ModelSpec version of `recipes/convnet_fashion_mnist.json`.

Demonstrates a 3-layer convolutional image classifier built purely from
Ygaraty's typed declarative primitives (`Conv2d`, `MaxPool2d`, `AvgPool2d`,
`Linear`, `CrossEntropy`, and `Muon`).

Run with:
    ygaraty train --recipe recipes/convnet_fashion_mnist.py --distribution local --rounds 1
    ygaraty train plan --recipe recipes/convnet_fashion_mnist.py --devices-per-island 2
    python recipes/convnet_fashion_mnist.py
"""

from __future__ import annotations

from ygaraty.spec import (
    Activation,
    AvgPool2d,
    Conv2d,
    CrossEntropy,
    Input,
    Linear,
    MaxPool2d,
    ModelSpec,
    Muon,
)


def build_model() -> ModelSpec:
    return ModelSpec(
        name="fashion-mnist-convnet",
        dataset="fashion-mnist",
        inputs={
            "images": Input((8, 1, 28, 28), dtype="float32"),
            "targets": Input((8,), dtype="int32"),
        },
        layers=[
            Conv2d(8, name="conv0"),
            Activation("relu"),
            MaxPool2d(),
            Conv2d(16, name="conv1"),
            Activation("relu"),
            MaxPool2d(),
            Conv2d(16, name="conv2"),
            Activation("relu"),
            AvgPool2d(),
            Linear(10, bias=True, name="head"),
        ],
        loss=CrossEntropy(targets="targets"),
        optimizer=Muon(
            lr=0.001,
            muon_learning_rate=0.02,
            muon_momentum=0.95,
            muon_steps=5,
        ),
    )


if __name__ == "__main__":
    compiled = build_model().compile(backward=True)
    print(
        f"{compiled.name}: {len(compiled.parameters)} param tensors, "
        f"{compiled.summary['num_parameters']:,} parameters, "
        f"{len(compiled.tape.nodes)} ShapeTape nodes"
    )
