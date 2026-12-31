"""A weighted residual RMSNorm task with two observable outputs and a second input distribution."""

from dataclasses import replace

import numpy as np
from expressions import residual_norm

import tiiny_kernels as tk


def reference(x, y, weight):
    hidden = x + y
    fp32 = hidden.astype("f4")
    rms = np.sqrt(np.mean(fp32 * fp32, axis=-1, keepdims=True) + 1e-6)
    return {"hidden": hidden, "normalized": fp32 / rms * weight}


def native(task):
    import tiiny_ir as tir

    from tiiny_craft import Tensor, add, nn

    class ResidualNorm(nn.Model):
        def __init__(self):
            self.norm = nn.RMSNorm(task.inputs["x"].shape[-1], eps=1e-6)

        def forward(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
            hidden = add(x, y)
            return hidden, self.norm(hidden)

    bindings = nn.ModelBindings()
    component = bindings.bind_component(ResidualNorm(), prefix="layer")
    bindings.finish()
    component = replace(component, name="residual_norm", codegen_backend="cpp-v2")
    graph = tir.GraphBuilder({k: port.spec() for k, port in task.inputs.items()})
    return graph.build(graph.call(component, *graph.inputs, outputs=2))


def make_study(rows: int, width: int) -> tk.Study:
    shape = (1, rows, width)
    data = tk.Tensor("fp16", shape)
    rng = np.random.default_rng(996)
    weight = np.linspace(0.5, 1.5, width, dtype="f2")
    x, y = rng.standard_normal((2, *shape)).astype("f2")
    small = (x * np.float16(0.001)).astype("f2")
    small[:, 0] = 0
    task = tk.Task(
        name="residual_norm",
        inputs={"x": data, "y": data},
        weights={"weight": tk.Tensor("fp16", (width,))},
        outputs={"hidden": data, "normalized": data},
        reference=reference,
        accuracy=tk.AllClose(atol=0.002, rtol=0.002),
        samples={
            "normal": dict(x=x, y=y, weight=weight),
            "small": dict(x=small, y=np.zeros_like(x), weight=weight),
        },
    )
    return tk.Study(
        task,
        {"cpp": tk.ops.ResidualRMSNormOp(rows, width), "dsl": residual_norm},
        current="cpp",
        native=lambda: native(task),
    )


study = make_study(256, 1024)
