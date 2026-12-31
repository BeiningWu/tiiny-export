"""Compile an explicit weighted V2 graph with two independently observable results."""

import argparse
from pathlib import Path

import numpy as np
import tiiny_ir as tir

import tiiny_kernels as tk


def build(root: Path, rows: int, width: int, compare: bool = False) -> None:
    kernel = tk.ops.ResidualRMSNormOp(rows, width).build()
    registry = tk.Registry(root / "cache")
    graph = tir.GraphBuilder(dict(zip(("x", "residual"), (p.spec() for p in kernel.inputs), strict=True)))
    weight = tir.ConstantBinding("scale", kernel.spec.weights[0][1].spec())
    call = registry.bind_graph(graph, kernel, weights={"weight": weight})
    program = graph.build(call(*graph.inputs))
    prepared = registry.prepare(program, root)
    scale = np.linspace(0.5, 1.5, width, dtype="f2")
    if not compare:
        prepared.export(root / "deploy", lambda key: scale)
        return

    from expressions import residual_norm

    from tiiny_craft import Tensor, add, nn
    from tiiny_export.exporters.common.craft import default_llm_build_options

    class Native(nn.Model):
        def __init__(self) -> None:
            self.norm = nn.RMSNorm(width, eps=1e-6)

        def forward(self, x: Tensor, residual: Tensor) -> tuple[Tensor, Tensor]:
            hidden = add(x, residual)
            return hidden, self.norm(hidden)

    dest = root / "deploy" / "residual_norm"
    prepared.export(dest / "manual", lambda key: scale)
    shape = (1, rows, width)
    residual_norm.export(shape, dest / "dsl", cache=root / "cache", weights={"weight": scale})
    bindings = nn.ModelBindings()
    native = bindings.bind_component(Native(), prefix="layer")
    bindings.finish()
    graph = tir.GraphBuilder({"x": tir.TensorSpec(shape), "residual": tir.TensorSpec(shape)})
    program = graph.build(graph.call(native, *graph.inputs, outputs=2))
    prepared = tir.prepare(program, options=default_llm_build_options(num_layers=28), cache_dir=root / "cache")
    prepared.export(dest / "native", lambda key: scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rows", type=int, default=9)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--compare", action="store_true", help="Also export native Craft and Python DSL baselines")
    args = parser.parse_args()
    build(args.root.resolve(), args.rows, args.width, args.compare)


if __name__ == "__main__":
    main()
