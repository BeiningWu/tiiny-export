"""Compare schedules of a single DSL function with tk inspect/plan/sweep on this file's study."""

from pointwise import fused_add_mul

import tiiny_kernels as tk


def reference(x, y):
    return (x + y) * y


data = tk.Tensor("fp16", (1, 512, 4096))
task = tk.Task(
    name="fused_add_mul",
    inputs={"x": data, "y": data},
    reference=reference,
    seed=44,
)
study = tk.Study(task, {"dsl": fused_add_mul}, current="dsl")
