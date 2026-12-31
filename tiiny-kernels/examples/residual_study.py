"""A HiDream-sized residual and a separate synthetic single-row probe."""

from dataclasses import replace
from math import prod
from pathlib import Path

import tiiny_kernels as tk


def reference(hidden, projected):
    import numpy as np

    return hidden + projected * np.float16(0.03125)


@tk.kernel
def scaled_residual(hidden, projected):
    return hidden + projected * 0.03125


def native(task):
    """Build an explicit Craft boundary only when preparing an ASIC comparison."""
    import tiiny_ir as tir

    from tiiny_craft import Tensor, add, mul, nn

    class Residual(nn.Model):
        def forward(self, hidden: Tensor, projected: Tensor) -> Tensor:
            return add(hidden, mul(projected, 0.03125))

    bindings = nn.ModelBindings()
    stage = bindings.bind_component(Residual(), prefix="residual")
    bindings.finish()
    stage = replace(stage, name="residual", codegen_backend="cpp-v2")
    graph = tir.GraphBuilder({k: port.spec() for k, port in task.inputs.items()})
    return graph.build(graph.call(stage, *graph.inputs))


def make_study(rows: int) -> tk.Study:
    shape = (1, rows, 4096)
    data = tk.Tensor("fp16", shape)
    task = tk.Task(
        name="scaled_residual",
        bucket=f"rows_{rows}",
        inputs={"hidden": data, "projected": data},
        reference=reference,
        accuracy=tk.Bitwise(),
    )
    total = prod(shape)
    cpp = tk.Kernel.from_file(
        task.spec(),
        Path(__file__).parent / "csrc" / "scaled_residual.cpp",
        defines=(("TK_ELEMENTS", str(total)), ("TK_CHUNK", str(tk.RvvSchedule().elements(total)))),
        variant="rvv",
    )
    return tk.Study(task, {"cpp": cpp, "dsl": scaled_residual}, current="cpp", native=lambda: native(task))


window = make_study(512)
single = make_study(1)
