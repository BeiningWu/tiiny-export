"""Build equivalent Craft and external graphs for FP16 map verification."""

import argparse
from dataclasses import replace
from pathlib import Path

import manual
import tiiny_ir as tir
from pointwise import add, fused_add_mul, scaled_residual, swiglu

import tiiny_kernels as tk
from tiiny_craft import Tensor, mul, nn, silu
from tiiny_craft import add as native_add


class Native(nn.Model):
    def __init__(self, op):
        self.op = op

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        if self.op == "swiglu":
            return mul(silu(x), y)
        if self.op == "scaled_residual":
            return native_add(x, mul(y, 0.03125))
        result = native_add(x, y)
        return mul(result, y) if self.op == "fused_add_mul" else result


def build(root: Path, shape: tuple[int, int, int], stripes: tuple[int, ...] = (), op: str | None = None) -> None:
    registry = tk.Registry(root / "cache")
    for fn in (add, fused_add_mul, scaled_residual, swiglu):
        if op is not None and fn.name != op:
            continue
        native = nn.ModelBindings().bind_component(Native(fn.name), prefix="map")
        default = fn.build(shape)
        stages = {"native": replace(native, codegen_backend="cpp-v2"), "dsl": registry.stage(default)}
        if default.variant == "vp4":
            stages["rvv"] = registry.stage(fn.build(shape, schedule=tk.Schedule(chunk=32768)))
        if fn is add and tk.ops.AddOp.supports(*shape[1:]):
            stages["manual"] = registry.stage(tk.add(*shape[1:]))
        if fn is fused_add_mul:
            stages["manual"] = registry.stage(manual.fused_add_mul(shape, stripes=max(stripes, default=None)))
        if fn is not swiglu:
            for n in stripes:
                candidate = fn.build(shape, schedule=tk.Schedule(stripes=n))
                if candidate.source != default.source:
                    stages[f"vp{n}"] = registry.stage(candidate)
        for label, stage in stages.items():
            graph = tir.GraphBuilder({"x": tir.TensorSpec(shape), "y": tir.TensorSpec(shape)})
            result = graph.call(stage, *graph.inputs)
            prepared = registry.prepare(graph.build(result), root / "graph")
            prepared.export(root / "deploy" / fn.name / label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--stripes", type=int, nargs="+", default=())
    parser.add_argument("--op", choices=["add", "fused_add_mul", "scaled_residual", "swiglu"])
    args = parser.parse_args()
    build(args.root.resolve(), (1, args.rows, args.width), tuple(args.stripes), args.op)


if __name__ == "__main__":
    main()
