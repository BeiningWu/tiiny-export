# Contributing to tiiny-kernels

[Home](README.md) · [XH2 Basics](docs/xh2-basics.md) · [Architecture](ARCHITECTURE.md) · [Operator Catalog](docs/operators.md)

Start with the closest example in [GUIDE.md](GUIDE.md) and locate the target layer in [ARCHITECTURE.md](ARCHITECTURE.md). All commands below run from the repository root.

## Adding an Operator

| Need | Starting Point | Conventions to Preserve |
| --- | --- | --- |
| Compose existing primitives | [examples/pointwise.py](examples/pointwise.py) or [examples/expressions.py](examples/expressions.py) | Write a `@tk.kernel` function; host reference and device contract share the same parameters |
| Add a DSL primitive | [language](tiiny_kernels/language/__init__.py) & [compiler/frontend.py](tiiny_kernels/compiler/frontend.py) | Define reference semantics, signature, shape/precision rules, and codegen lowering |
| Write a hand-scheduled C++ kernel | [examples/manual.py](examples/manual.py) & [examples/fused_add_mul.cpp](examples/fused_add_mul.cpp) | Declare ports, entry, and macros with `Kernel.from_file` or `KernelPlan.from_file`; reuse [public headers](docs/xh2.md#public-headers) |
| Expose a built-in operator | [AddOp](tiiny_kernels/ops/add/__init__.py) or [ResidualRMSNormOp](tiiny_kernels/ops/normalization/__init__.py) | Subclass `tk.PlannedKernelOp`, returning a validated `KernelPlan` (`spec`, `sm_layout`, `config_header`, optional `execution`); register in [ops/__init__.py](tiiny_kernels/ops/__init__.py) |
| Replace a stage in a Craft model | [Explicit Craft Integration](GUIDE.md#explicit-craft-integration) | Declare candidates in `kernel_candidates()`, route through `CompilePolicy`, keep native HMCC fallback |
| Add tunable schedule fields | [compiler/plan.py](tiiny_kernels/compiler/plan.py) | Encode field bounds on the schedule type and coupled constraints in the plan |

Start with the smallest reproducible test case. Verify `op.spec() == op.build().spec`, data argument order, read-only weight names, output order, `SmLayout` lifetimes, and physical layouts. When problem geometry and schedule vary independently, split `Problem` and `Schedule` following [ops/linear/__init__.py](tiiny_kernels/ops/linear/__init__.py).

## Code Style

- **Python**: Follow the repository Ruff config (120-char line length, `E`, `F`, `I`). Keep toolchain and NumPy imports lazy so inspecting DSL source and `PlannedKernelOp` plans works without an SDK. Keep port contracts in `spec.py`, logical weights in `weights.py`, and build inputs in `recipe.py`.
- **C++20**: Follow [.clang-format](.clang-format) (4-space indentation, braced control blocks, `snake_case` functions/variables, `PascalCase` types, uppercase constants). Mark device entry points with `TK_KERNEL()` and device helper functions with `TK_DEVICE` (which expands to `HDPL_KEYWORD_DEVICE` without implying `inline`). Distinguish byte addresses, 16-byte `SmWord`/`WbWord` units, and slot indices in identifiers, and document cross-instruction synchronization dependencies.
- **Device boundary**: Use `Config::PortSlots` / contract-generated slot macros and completion signals from [signals.h](tiiny_kernels/xh2/include/tiiny/xh2/core/signals.h). Before editing a pipeline, map every buffer's last reader and next writer, then verify waits and barriers.
- **C++20 standard & safety gates**: Public headers require C++20 (HDPL device stdlib omits `<concepts>`, `<span>`, and `<bit>`). Archives must pass ODR symbol checks ([xh2/odr.py](tiiny_kernels/xh2/odr.py)), RVV safety checks ([xh2/rvv.py](tiiny_kernels/xh2/rvv.py)), and empty `.got`/`.got.plt` checks on ISIM link.

## Editing Generated C++ Templates

Adjust schedule selection, shapes, or slot allocation in [compiler/elementwise.py](tiiny_kernels/compiler/elementwise.py), [compiler/pipeline.py](tiiny_kernels/compiler/pipeline.py), or [compiler/rows.py](tiiny_kernels/compiler/rows.py). Keep `plan.describe()` offline; load templates only in `plan.build()`.

Edit control flow in [compiler/map_templates.py](tiiny_kernels/compiler/map_templates.py) (`rvv_map`, `rvv_tiles`, `vp_pipeline`) or [compiler/row_templates.py](tiiny_kernels/compiler/row_templates.py) (`render`). [compiler/cpp.py](tiiny_kernels/compiler/cpp.py) uses `string.Template`: scalars substitute inline, while multi-line blocks such as `$compute` sit on their own line, inherit indentation, and are omitted when empty:

```python
body = cpp.template(
    """
    tiiny::map<$total, $chunk>(ctx, []($args) {
        $compute
        return v$result;
    });
    """,
    total=total,
    chunk=chunk,
    args=", ".join(f"auto v{i}" for i in range(len(program.names))),
    compute=cpp.vectors(program, program.results),
    result=program.results[0],
)
```

Tag emitted statements with `cpp.statement(text, node=index)` so `Kernel.source_map` maps 1-based C++ lines back to DSL expression indices.

## Verification

Run lint and unit tests first:

```bash
ruff check tiiny-kernels/tiiny_kernels tiiny-kernels/examples tiiny-kernels/tests
python -m pytest -q tiiny-kernels/tests
python -m pytest -q tests/test_craft_kernels_common.py \
    tests/test_craft_compile_policy.py tests/test_craft_packed_weights.py
```

Check C++ formatting on hand-written and generated sources (verified with `clang-format` 22):

```bash
find tiiny-kernels/tiiny_kernels tiiny-kernels/examples -type f \( -name '*.h' -o -name '*.cpp' \) \
    -exec clang-format --dry-run --Werror {} +
python tiiny-kernels/examples/pointwise.py | \
    clang-format --dry-run --Werror --assume-filename=tiiny-kernels/examples/generated.cpp
```

With `tiiny-export-env>=0.3.0` installed, verify direct ISIM simulation, disassembly, and wheel packaging:

```bash
python tiiny-kernels/examples/pointwise.py --simulate work_dirs/tiiny-kernels/cache
python tiiny-kernels/examples/pointwise.py --cpp --simulate work_dirs/tiiny-kernels/cache
python tiiny-kernels/examples/check_assembly.py
uv build --wheel tiiny-kernels
```

Compiled archives depend on source, header, and compatibility-version digests. After moving or reformatting sources, use the directory returned by `compile()` and validate with `verify()`. When packaging a wheel, verify imports outside the source tree and confirm that `.cpp`, `.h`, and `.npy` LUT files are included.
