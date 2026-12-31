"""Print a generated or handwritten kernel, optionally checking it against the same host reference."""

import argparse
from pathlib import Path

import tiiny_kernels as tk
import tiiny_kernels.language as tl


@tk.kernel
def add(x, y):
    return x + y


@tk.kernel
def fused_add_mul(x, y):
    return (x + y) * y


@tk.kernel
def scaled_residual(x, y):
    return x + y * 0.03125


@tk.kernel
def swiglu(x, y):
    return tl.silu(x) * y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", action="store_true", help="use the handwritten C++ implementation")
    parser.add_argument("--simulate", type=Path, metavar="CACHE", help="run ISIM with this compilation cache")
    args = parser.parse_args()

    shape = (1, 128, 128)
    if args.cpp:
        from manual import fused_add_mul as cpp_add_mul

        recipe = cpp_add_mul(shape)
    else:
        recipe = fused_add_mul.build(shape)
    if args.simulate is None:
        print(recipe.source, end="")
        return

    import numpy as np

    # Small integers keep the FP16 products exact, including on the handwritten path.
    rng = np.random.default_rng(0)
    x, y = rng.integers(-8, 9, size=(2, *shape)).astype(np.float16)
    result = tk.xh2.simulate(recipe, (x, y), cache=args.simulate)
    if result.returncode:
        raise RuntimeError(result.format_report())
    np.testing.assert_array_equal(result.outputs[0], fused_add_mul(x, y))
    print(f"{recipe.name} matched the FP16 reference for {shape}")


if __name__ == "__main__":
    main()
