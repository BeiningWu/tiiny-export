"""Run a stateful ResidualRMSNorm sequence in one HMM and check every normalized row."""

import argparse
import os
from pathlib import Path

import numpy as np
import tiiny_ir as tir

import tiiny_kernels as tk


def build(root: Path, steps: int, width: int, verify: bool) -> None:
    registry = tk.Registry(root / "cache")
    op = tk.ops.ResidualRMSNormOp(1, width)
    row = op.spec().inputs[0].spec()
    graph = tir.GraphBuilder({"x": tir.TensorSpec((steps, 1, width)), "residual": row})
    x, residual = graph.inputs
    weight = tir.ConstantBinding("scale", op.spec().weights[0][1].spec())
    norm = registry.bind_graph(graph, op, weights={"weight": weight})

    def step(rows, state, destinations):
        norm(*rows, *state, outputs=(*state, *destinations))

    history, final = tk.scan(graph, step, inputs=(x,), state=(residual,), outputs={"normalized": row})
    program = graph.build((history, final))
    scale = np.linspace(0.5, 1.5, width, dtype="f2")
    registry.prepare(program, root).export(root / "deploy", {"scale": scale}.__getitem__)
    if verify:
        check(root, registry.compile(op), steps, scale)


def check(root: Path, bundle: Path, steps: int, scale: np.ndarray) -> None:
    from tiiny_kernels.testing import benchmark
    from tiiny_kernels.xh2 import SimSession, simulate_bundle

    rng = np.random.default_rng(15)
    x = rng.standard_normal((steps, 1, scale.size)).astype("f2")
    initial = rng.standard_normal((1, 1, scale.size)).astype("f2")
    residual = initial.copy()
    history = []
    with SimSession() as session:
        for i in range(steps):
            result = simulate_bundle(
                bundle, (x[i : i + 1], residual), weights={"weight": scale}, session=session, work_dir=root / "direct"
            )
            if result.returncode:
                raise RuntimeError(result.stderr)
            residual, row = result.outputs
            history.append(row)
    report = benchmark(
        {"scan": root / "deploy"},
        (x, initial),
        (np.concatenate(history), residual),
        warmup=0,
        runs=1,
        accuracy_rule={"kind": "Bitwise"},
    )
    results = report["reference"]["scan"]
    if not all(item["passed"] for item in results):
        raise ValueError(f"Sequence mismatch: {results}")
    print(f"All {steps} rows and the final residual match the individual kernel calls bitwise")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--verify", action="store_true", help="Check the HMM against sequential ISIM kernel calls")
    args = parser.parse_args()
    if args.verify and os.environ.get("HDPL_PLATFORM") != "ISIM":
        parser.error("--verify requires HDPL_PLATFORM=ISIM")
    build(args.root.resolve(), args.steps, args.width, args.verify)


if __name__ == "__main__":
    main()
