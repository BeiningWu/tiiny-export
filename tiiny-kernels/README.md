# tiiny-kernels (Beta)

> **Beta Status Notice:** `tiiny-kernels` is currently in **beta**. Its Python/C++ APIs, operator contracts, weight packing layouts, and internal architecture are under active iteration and may introduce breaking changes in upcoming releases. Please exercise caution before taking large-scale downstream code dependencies on `tiiny-kernels` internals.

Write fused formulas with a Python DSL or write hand-scheduled C++20 kernels directly targeting XH2 vector, tensor, and DMA engines. Both paths produce verified `Kernel` recipes sharing one compilation cache, direct ISIM runner, and Tiiny IR `ExternalStage` / `ExternalStageV2` Craft integration. Model exporters explicitly select replacements via `CompilePolicy` while HMCC compiles all remaining stages into standard HMM artifacts.

## Learning Path

| Step | Document | What You Learn |
| --- | --- | --- |
| **1. Hardware & First Kernel** | [XH2 Basics](docs/xh2-basics.md) | GM/SM/RV/RVV/VP/TE/WB data path, port slots & byte offsets, hand-written C++20 kernel, troubleshooting |
| **2. Architecture & Pipeline** | [Architecture](ARCHITECTURE.md) | Package layout, DSL -> `KernelPlan` -> `ConfigHeader` -> Archive/ISIM/Craft pipeline, dual-track `CompilePolicy` |
| **3. Writing & Replacing Ops** | [Developer Guide](GUIDE.md) | `@tk.kernel` DSL, P3 TE fusions, direct ISIM & KV readbacks, `tk.scan`, Craft `CompilePolicy` & `replace_component` |
| **4. Built-in Operator Catalog** | [Operator Catalog](docs/operators.md) | Dynamic DSL ops, all 28 registered `PlannedKernelOp` operators, generic W4–W8 LLM ops, and causal/QSA/GDN/Hyper ops |
| **5. Low-Level ISA & Primitives** | [ISA Fields](docs/isa.md) · [Device Primitives](docs/xh2.md) | Address/route units, `tiiny/xh2/tile/*` primitives, archive verification, and zero-invasive MacroTrace/Perfetto profiling |
| **6. Contributing & Style** | [Contributing](CONTRIBUTING.md) | `PlannedKernelOp` structure, Python/C++20 conventions, ODR/RVV safety gates, and verification commands |

## Quick Start

Requires Python 3.11+ at the repository root. Viewing generated C++ source requires only Python; host reference execution and weight packing also require NumPy; device compilation and direct simulation use `tiiny-export-env>=0.3.0` (which bundles HDPL, Tiiny IR `ExternalStageV2`/`LayerBinding`, and `libxh2sim` / `macro_log_tool`).

```bash
export PYTHONPATH="$PWD/tiiny-kernels:$PYTHONPATH"
python tiiny-kernels/examples/pointwise.py
python tiiny-kernels/examples/pointwise.py --cpp
```

Save the snippet below to a `.py` file (`@tk.kernel` inspects function source from disk):

```python
import tiiny_kernels as tk


@tk.kernel
def fused_add_mul(x, y):
    return (x + y) * y


op = fused_add_mul.plan((1, 128, 128))
print(op.describe()["schedule"])
recipe = op.build()
print(recipe.variant, recipe.spec)
print(recipe.source)
```

Calling `fused_add_mul(x, y)` runs the NumPy host reference. For a hand-written C++20 equivalent, see [examples/manual.py](examples/manual.py), [examples/fused_add_mul.cpp](examples/fused_add_mul.cpp), and [XH2 Basics](docs/xh2-basics.md).

For weighted projections and structured TE fusions, declare logical quantization specs with `tk.WeightSpec`—planning requires no weights on disk:

```python
import tiiny_kernels as tk
import tiiny_kernels.language as tl


@tk.kernel
def linear_silu(x, w):
    return tl.silu(tl.linear(x, w))


plan = linear_silu.plan((1, 512, 2048), weights={"w": tk.WeightSpec.linear(2048, 512)})
print(plan.implementation, plan.describe()["resources"]["sm_bytes_per_tile"])
```

## Comparing Implementations and Schedules

Use `Task` to freeze inputs, weights, and accuracy rules, and `Study` to compare DSL and C++ implementations:

```bash
study=tiiny-kernels/examples/residual_study.py:window
python -m tiiny_kernels inspect "$study"
python -m tiiny_kernels plan "$study" dsl --schedule '{"stages":1}'
```

When installed as a package, the `tk` CLI exposes the same commands.

## Building and Simulating

With `tiiny-export-env>=0.3.0` installed (or `ISIM_LIB_PATH` pointing to a custom `libriscv.so` / `libxh2sim.dylib`), compile and verify both DSL and C++ implementations directly on ISIM:

```bash
cache=work_dirs/tiiny-kernels/cache
python tiiny-kernels/examples/pointwise.py --simulate "$cache"
python tiiny-kernels/examples/pointwise.py --cpp --simulate "$cache"
```

## Archive Verification

`recipe.compile(cache)` returns a self-contained archive directory (`block.a`, `abi.json`, `model.json`, `checksums.json`, and optional `lut.npy`). Keep the full directory intact when transferring archives. `op.bind(directory)` checks contents, ports, compatibility version, and recipe digests; see [Archive Verification](docs/xh2.md#archive-verification) for explicit ABI-only binding of trusted archives.
