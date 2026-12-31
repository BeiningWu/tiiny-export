# Writing and Replacing Operators on XH2

[Home](README.md) · [XH2 Basics](docs/xh2-basics.md) · [Architecture](ARCHITECTURE.md) · [Operator Catalog](docs/operators.md) · [ISA Fields](docs/isa.md)

The Python DSL and C++20 primitives share one shape contract, compilation cache, archive format, and Craft binding interface. The recommended workflow is: validate the formula with NumPy, debug the single operator directly on ISIM, validate the standalone HMM, and then compare accuracy and latency against native Craft on an XH2 ASIC. Model exporters opt into replacements explicitly via `CompilePolicy` while HMCC compiles all remaining stages.

For a quick preview of generated vs. hand-written C++, run the commands in [Quick Start](README.md#quick-start).

## Your First Python Kernel

Install workspace dependencies with `uv sync` at the repository root (or install `./tiiny-kernels` in Python 3.11+). Generating C++ source requires only Python; host reference execution, numerical checks, and weight packing also require NumPy; device compilation and direct ISIM simulation require `tiiny-export-env>=0.3.0`. Standalone ASIC benchmarks run on the open-source `tiiny_runtime` (or `tcim_lite` as fallback) plus NumPy.

Save the following to a `.py` file (`@tk.kernel` inspects source from disk):

```python
from pathlib import Path

import numpy as np
import tiiny_kernels as tk


@tk.kernel
def fused_add_mul(x, y):
    tmp = x + y
    return tmp * y


shape = (1, 512, 4096)
x, y = np.random.default_rng(7).standard_normal((2, *shape)).astype("f2")
expected = fused_add_mul(x, y)
schedule = tk.Schedule()
recipe = fused_add_mul.build(shape, schedule=schedule)
print(recipe.source)
print(recipe.spec)

root = Path("work_dirs/my_kernel")
```

To compile a standalone HMM graph:

```python
fused_add_mul.export(shape, root / "deploy", cache=root / "cache", schedule=schedule)
```

`deploy/output.hmm` and `deploy/ports.json` form a runnable standalone graph. If you only need the compiled archive directory, call `recipe.compile(root / "cache")`. To package inputs, reference outputs, and a standalone HMM for one-command device verification (stateless kernels):

```python
recipe.export_case((x, y), expected, root / "case", cache=root / "cache")
```

Copy `case/` and [testing.py](tiiny_kernels/testing.py) to the target device and run:

```bash
python testing.py case --op case --runs 1 --warmup 0 --atol 0 --rtol 0
```

| Action | API |
| --- | --- |
| Run host reference | `fused_add_mul(x, y)` |
| Inspect IR and generated C++ | `fused_add_mul.ir`, `recipe.source` |
| Specialize a Craft declaration | `fused_add_mul.plan(shape, schedule=schedule)` |
| Compile or reuse an archive | `op.compile(cache)`, `recipe.compile(cache)`, `tk.Registry(cache).stage(op)` |
| Direct ISIM simulation | `tk.xh2.simulate(recipe, inputs, cache=cache)`, `tk.xh2.simulate_bundle(directory, inputs)` |
| Export standalone HMM | `fused_add_mul.export(shape, dest, cache=cache, schedule=schedule)` |
| Export recipe or test case | `recipe.export(dest, cache=cache)`, `recipe.export_case((x, y), expected, dest, cache=cache)` |
| Bind into a Craft graph | `op.bind(directory)` + `graph.call` / `tk.bind_graph` / `tk.replace_component` |

## Direct ISIM Simulation

With `tiiny-export-env>=0.3.0` installed, `find_isim_lib()` automatically discovers the bundled `libxh2sim.so` / `libxh2sim.dylib` (or `libriscv.so` fallback), and `find_macro_log_tool()` discovers the bundled `bin/macro_log_tool`. Override explicitly with `SimOptions(isim_lib=...)` or `ISIM_LIB_PATH` (search order: explicit path -> `ISIM_HOME/lib` -> sibling `xh2-sim`/`isim` workspace build -> `xh2_sim` wheel -> `ISIM_PATH/lib` -> active toolchain `lib/` -> `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH` -> system library paths).

```python
from tiiny_kernels.xh2 import SimOptions, SimSession, simulate, simulate_bundle

opts = SimOptions(debug=True, check_sm_hazard=2, timeout_ms=10_000)
result = simulate(recipe, (x, y), cache=root / "cache", options=opts)
assert result.returncode == 0, result.format_report()
np.testing.assert_array_equal(result.outputs[0], expected)
print(result.format_report())

bundle = recipe.compile(root / "cache", debug=True)
with SimSession() as session:
    for sample in (x, -x):
        r = simulate_bundle(bundle, (sample, y), work_dir=root / "cache/isim", options=opts, session=session)
        assert r.returncode == 0, r.format_report()
        np.testing.assert_array_equal(r.outputs[0], fused_add_mul(sample, y))
```

- By default direct ISIM pools worker subprocesses using shared-memory IPC and a shared `launcher.o` cache. `SimSession` reuses one worker serially and also supports cross-kernel `DeviceBuffer` reuse without host round-trips.
- Pass only data inputs in `inputs`; pass V2 weights via `weights={"weight": w}`. Workspaces and the 512-byte SDK scratch buffer are allocated automatically. Multi-output tuples match `spec.outputs`. G32E8 HMFP8 ports accept and return already-packed raw `int8` bytes along the port's packing axis without float conversion.
- Inspect `result.isim_lib`, `isim_version`, `capabilities`, `pipe_stats`, `diagnostics`, and `effective_options` to audit the run. `check_sm_hazard=1` warns on SM hazards and `2` fails the run. `sm_poison=True` poisons uninitialized SM bytes on supported builds.
- Set `rv0_only=True` only on kernels confirmed to run exclusively on `RV0` per tile (declare `rv0_safe=True` on `Kernel` and recompile).
- `debug=True` enables DWARF compilation/linking and PC annotation in `format_report()`. `trace_dir=...` records macro traces.
- `latency_cycles` reports simulator cycles only; always measure deployment latency on real XH2 ASIC hardware.

### Reading Back In-Place Writable Inputs (KV Cache)

Operators that mutate GM buffers in place (such as [CausalDecodeOp](tiiny_kernels/ops/attention/causal/__init__.py)) declare those indices in `spec().writable_inputs`. `simulate` and `simulate_bundle` copy caller arrays before launch and return updated buffers in `result.input_readbacks`:

```python
from tiiny_kernels.ops.attention.causal import CausalDecodeOp

op = CausalDecodeOp()
inputs = [np.zeros(port.shape, dtype=port.dtype) for port in op.spec().inputs]
inputs[4][0] = 1
for pos, (q, k, v) in enumerate(tokens):
    inputs[:3] = q, k, v
    inputs[3][0] = pos
    step = simulate(op, inputs, cache=root / "cache", options=opts)
    assert step.returncode == 0, step.format_report()
    for index, buffer in step.input_readbacks.items():
        inputs[index] = buffer
    y = step.outputs[0]
```

Pass `readback_inputs=(5,)` to inspect a subset of buffers, or `readback_inputs=()` to skip input readbacks when advancing state is not needed.

## Supported DSL Subset

- Static FP16 inputs of shape `[1, rows, width]` with `width % 64 == 0`. Named shape dictionaries also support `[width]`, `[1, 1, width]`, and `[1, rows, 1]` broadcasts. Reductions execute on the operand's own width before broadcasting.
- 1 to 6 positional parameters (no defaults) and 1 to 4 returned tensors (at most 4 data inputs; up to 6 total parameters including read-only normalization weights). Supports assignments, parentheses, numeric literals, captured numeric constants, and a single trailing `return`. No dynamic branches, loops, indexing, or implicit shape inference.
- Pure-scalar arithmetic folds at parse time (`x + y * (1.0 / 32.0)` matches `x + y * 0.03125`). Common subexpressions are deduplicated and dead code is eliminated. Codegen targets dual-core XH2.
- Import primitives via `import tiiny_kernels.language as tl`. Reductions operate along the last dimension and keep that dimension.

| Category | Syntax | Scope & Limits |
| --- | --- | --- |
| Elementwise | `+ - * /`, unary `-`, `tl.abs/sqrt/rsqrt/minimum/maximum/relu` | 1–4 outputs; scalar broadcast supported |
| Nonlinear | `tl.silu/sigmoid/tanh/exp/gelu` | One distinct LUT per kernel via `xh2.lut`; GELU uses tanh approximation; `tl.silu(x) * y` uses a dedicated path |
| Row ops | `tl.sum/mean/max`, `tl.dot(x, y)`, `x - tl.mean(x)` | One reduction plus elementwise post-ops; `dot` takes two raw inputs; max width 32768; scalar-per-row outputs have logical shape `[1, rows, 1]` (128C physical) |
| Standard fused | `tl.softmax(x)`, `tl.rms_norm(x, w)`, `tl.layer_norm(x, w, b)`, `tl.residual_rms_norm(x, y, w)` | First three allow fused pre/post elementwise ops; `residual_rms_norm` returns `(residual, normalized)`. Read-only weights have shape `[width]` (128-aligned). Default `eps=1e-6` (range `1e-30` to `1`) |
| Structured TE fusions | `tl.linear(x, w)`, `act(tl.linear(x, w))`, `tl.linear(x, w) + res`, `tl.linear(act(tl.linear(x, wg)) * tl.linear(x, wu), wd)` | Pass logical `weights={"w": tk.WeightSpec.linear(out, in)}` to `.plan()`; supports preset activations (`silu`, `gelu`, `sigmoid`, `tanh`, `relu`), residual add, and fused W8 gated FFN |

Row sums and dot products accumulate in FP32; expressions depending only on reductions and constants stay in FP32 until broadcast or writeback. Use `tl.dot(x, x)` for sum-of-squares to avoid intermediate FP16 rounding. For tiny-magnitude rows, the RMSNorm/LayerNorm VP paths fall back to FP32 mean-square accumulation below `2^-12`. See [examples/expressions.py](examples/expressions.py) and [examples/norm_study.py](examples/norm_study.py).

### Passing Distinct Shapes by Parameter Name

A shape dictionary must cover every parameter; declaration order defines device data and weight slot ordering:

```python
import numpy as np
import tiiny_kernels as tk
import tiiny_kernels.language as tl


@tk.kernel
def modulate(x, scale, gate):
    return x, tl.rms_norm(x, scale) * gate


shapes = {"gate": (1, 16, 1), "scale": (128,), "x": (1, 16, 128)}
op = modulate.plan(shapes)
spec = op.spec()
print(spec.inputs, spec.weights, spec.outputs)

rng = np.random.default_rng(7355)
x = rng.normal(size=shapes["x"]).astype("f2")
scale = rng.uniform(0.5, 1.5, size=shapes["scale"]).astype("f2")
gate = rng.uniform(0.5, 1.5, size=shapes["gate"]).astype("f2")
expected = modulate(x, scale, gate)
result = tk.xh2.simulate(op, (x, gate), weights={"scale": scale}, cache="work_dirs/my_kernel/cache")
assert result.returncode == 0, result.format_report()
np.testing.assert_array_equal(result.outputs[0], expected[0])
np.testing.assert_allclose(result.outputs[1], expected[1], rtol=0.005, atol=0.005)
```

## Manual Schedules and C++ Primitives

New to XH2 hardware? Start with [XH2 Basics](docs/xh2-basics.md), which expands `tiiny::map` into explicit DMA and RVV calls and walks through multi-RV synchronization.

The default schedule automatically selects a 4-VP stripe pipeline for qualifying two-input formulas such as `(x + y) * y` and `x + y * const` when each tile has an even count of 8–32 full 32 KiB stripes, and falls back to RVV for smaller tensors. Pass `schedule=` to `build()` or `plan()` to override explicitly:

| Schedule | Example | Constraints |
| --- | --- | --- |
| RVV chunks | `tk.RvvSchedule(chunk=2048)` | 32–32768 FP16 elements per chunk (step 32) |
| 4-VP pipeline | `tk.VpPipelineSchedule(stripes=16, stages=2)` | 1–256 stripes, total elements divisible by `1024 * stripes`, fits SM. Double buffering (`stages=2`) requires even stripes; `stages=1` allows odd/single stripes |
| Row execution | `tk.RowSchedule(batch=8)` or `tk.RowSchedule(force_rvv=True)` | Applies to standalone RMSNorm / residual RMSNorm; `batch` in `{4, 8, 16, 32}`, rows divisible by `8 * batch`, fits 64 KiB bank |
| Dual-core TE projection | `tk.ProjectionSchedule(pack_vps=4)` | 2 or 4 packing VPs |

Hand-written C++ kernels share the same contracts and build pipeline. RVV example ([examples/fused_add_mul.cpp](examples/fused_add_mul.cpp), wired in [examples/manual.py](examples/manual.py)):

```cpp
#include <tiiny/kernel.h>

TK_KERNEL() {
    tiiny::map<TK_ELEMENTS, TK_CHUNK>(ctx, [](auto x, auto y) {
        return tiiny::vec::mul(tiiny::vec::add(x, y), y);
    });
}
```

Four-VP double-buffered pipeline example (`[1, 512, 4096]`):

```cpp
#include <tiiny/pipeline.h>

TK_KERNEL() {
    using Pipeline = tiiny::vp::Pipeline<{
        .elements = 2097152,
        .stripes  = 16,
        .inputs   = 2,
        .slots    = 4,
    }>;
    Pipeline::run(ctx, [](auto stripe) {
        stripe.template add<2, 0, 1>();
        stripe.template mul<3, 2, 1>();
    });
}
```

| Public Header | Typical Use |
| --- | --- |
| [kernel.h](tiiny_kernels/xh2/include/tiiny/kernel.h) | `TK_KERNEL()`, `map`, `vec::Half`, FP16 vector ops, `dma::load/wait/store` |
| [tile.h](tiiny_kernels/xh2/include/tiiny/tile.h) | Multi-input/output `tiles`, `dma::store_from`, `nl::init/apply` |
| [row.h](tiiny_kernels/xh2/include/tiiny/row.h) | `row::for_each/reduce/dot/normalize/softmax`, FP32 inner products |
| [pipeline.h](tiiny_kernels/xh2/include/tiiny/pipeline.h) | `vp::Pipeline<Config>::run` (single- and double-buffered 4-VP scheduling) |
| [projection.h](tiiny_kernels/xh2/include/tiiny/xh2/te/projection.h) | TE tiling and projections (see [ops/linear/csrc/linear.cpp](tiiny_kernels/ops/linear/csrc/linear.cpp)) |

`vec::read/write` SM addresses and `dma::load/store/store_from` offsets and sizes are in **bytes**; low-level `LoadCmd`/`StoreCmd` SM addresses use 16-byte `SmWord` units. RVV operates on 32 FP16 elements per vector; row and tile banks are 64 KiB. VP and RVV share device lock resources, so drain one engine before issuing to the other.

## Explicit Craft Integration

Fix logical shapes, physical layouts, weight sources, and output ordering at the replacement boundary, then bind explicitly inside the target model's Craft graph builder:

```python
import tiiny_ir as tir
import tiiny_kernels as tk
import tiiny_kernels.language as tl


@tk.kernel
def residual_norm(x, y, weight):
    return tl.residual_rms_norm(x, y, weight, eps=1e-6)


op = residual_norm.plan((1, 256, 1024))
directory = op.compile("work_dirs/kernel_cache")
x_spec = tir.TensorSpec((1, 256, 1024))
graph = tir.GraphBuilder({"x": x_spec, "y": x_spec})
scale = tir.ConstantBinding("layer.norm.weight", tir.TensorSpec((1024,)))
call = tk.bind_graph(graph, op.bind(directory), weights={"weight": scale})
hidden, normalized = call(*graph.inputs)
program = graph.build({"hidden": hidden, "normalized": normalized})
```

In a `CraftExportPipeline` subclass, declare swappable candidates in `kernel_candidates()` (returning `KernelCandidate` entries) and control routing with `CompilePolicy.native()` (default) or `CompilePolicy.optimized(disable=..., replace=...)`. The parent process resolves the policy, compiles active kernels once into `CraftCacheLayout.tiiny_kernels`, and freezes `ResolvedKernelBinding` digests; parallel workers verify those digests and bind via `bind_resolved_kernel(...)`. List any external headers or prebuilt directories outside `tiiny_kernels` and the model directory in `CraftBuildGroup.kernel_dependencies`. See [examples/build_norm.py](examples/build_norm.py).

| Contract | Caller Provides | Device Slot Order |
| --- | --- | --- |
| V1 `KernelSpec` | Single output, data ports, optional supported reference stage | data -> SDK scratch -> output |
| V2 `KernelSpecV2` | One or more outputs, optional named read-only weights and private workspaces | data -> weights -> workspaces -> SDK scratch -> outputs |

V2 requires Tiiny IR `>= 0.3.0` (`ExternalStageV2`); V1 uses `ExternalStage`.

- `weights=(("weight", port),)` declares named read-only weight ports (128C for FP16, 256C for packed int8; last dim aligned to full block). Weights stay inside the SDK shared weight package rather than runtime assets.
- `workspaces=(port,)` declares private dense FP16 `NativeLayout` buffers (unit block shape). Device code must write before reading.
- In C++ V2 kernels, use `Config::PortSlots` (or `TIINY_NUM_DATA_INPUTS`, `TIINY_WEIGHT_SLOT`, `TIINY_WORKSPACE_SLOT`, `TIINY_SCRATCH_SLOT`, `TIINY_OUTPUT_SLOT`) instead of hardcoded indices.
- Check cross-graph cache compatibility with `tiiny_kernels.xh2.craft.storage_layout(port)`.

### Reusing Private Workspaces Serially

By default `tk.bind_graph` and `registry.bind_graph` allocate distinct private workspaces per binding. When consecutive V2 stages have identical workspace specs and never execute concurrently, share one buffer tuple explicitly outside loops:

```python
shared = tuple(graph.buffer(port.spec()) for port in op.spec().workspaces)
first = registry.bind_graph(graph, op, weights=first_weights, workspaces=shared)
second = registry.bind_graph(graph, op, weights=second_weights, workspaces=shared)
y = first(x, stage_name="first")
z = second(y, stage_name="second")
```

Slots within a single call must remain distinct, buffers are not auto-zeroed, and each stage must finish async reads/writes before the next stage reuses the buffer.

### Per-Layer Read-Only Weights

Pass `tir.LayerBinding(rows)` to bind distinct per-layer constants to one shared archive, then pass `layer=` inside `graph.loop(...)`:

```python
import tiiny_ir as tir
import tiiny_kernels as tk

row = tir.TensorSpec((1, 1, 1024))
graph = tir.GraphBuilder({"x": row, "residual": row})
x, residual = graph.inputs
rows = tuple(tir.ConstantBinding(f"layers.{i}.norm.weight", tir.TensorSpec((1024,))) for i in range(2))
registry = tk.Registry("work_dirs/norm/cache")
op = tk.ops.ResidualRMSNorm(1, 1024)
apply = registry.bind_graph(graph, op, weights={"weight": tir.LayerBinding(rows)})
with graph.loop(len(rows)) as layer:
    apply(x, residual, layer=layer, outputs=(residual, x))
program = graph.build((residual, x))
```

For pre-packed quantized weights (W8 Linear or W4/W8 MoE experts), bind via `PackedWeight.binding` and register declarations on `CraftGraphSpec.packed_weights` so `CraftWeightResolver` audits and materializes them directly from the checkpoint's SSFP planes.

### Stateful Device Loops

When all step inputs are ready upfront and every step runs the same stages without host sampling, `tk.scan` records a fixed-length device loop into a single HMM invocation:

```python
import tiiny_ir as tir
import tiiny_kernels as tk

row = tir.TensorSpec((1, 1, 1024))
graph = tir.GraphBuilder({"x": tir.TensorSpec((8, 1, 1024)), "residual": row})
x, residual = graph.inputs
registry = tk.Registry("work_dirs/scan/cache")
weight = tir.ConstantBinding("scale", tir.TensorSpec((1024,)))
norm = registry.bind_graph(graph, tk.ops.ResidualRMSNorm(1, 1024), weights={"weight": weight})


def step(rows, state, destinations):
    norm(*rows, *state, outputs=(*state, *destinations))


history, final = tk.scan(graph, step, inputs=(x,), state=(residual,), outputs={"normalized": row})
program = graph.build((history, final))
```

- `inputs` accepts direct graph inputs, fully written dense FP16 buffers, or the full history returned by a preceding `tk.scan`.
- `state` handles must be direct graph inputs and distinct from sequence inputs; each state must be read before being updated once per step.
- `outputs` maps output names to single-step `[1, ...]` `TensorSpec`s; `tk.scan` returns `(*histories, *final_states)`.
- See the runnable example in [examples/scan.py](examples/scan.py).

### Replacing a Stage Inside a Model

[Qwen3CraftPipeline](../tiiny_export/exporters/llm/qwen3/craft/export.py) registers `head_norm` via `kernel_candidates()` (defined in [qwen3/craft/kernel_graph.py](../tiiny_export/exporters/llm/qwen3/craft/kernel_graph.py)). When enabled via `use_tiiny_kernels=True` or `CompilePolicy.optimized()`, [qwen3/craft/graph.py](../tiiny_export/exporters/llm/qwen3/craft/graph.py) replaces `head.norm` on the gathered `[1, 1, hidden_size]` token while preserving the weight registry, KV caches, and outputs:

```python
from dataclasses import replace

stage = op.bind(directory)
program = tk.replace_component(definition.program, "head.norm", stage, weights={"weight": "head.norm.weight"})
definition = replace(definition, program=program)
```

`replace_component` requires a uniquely named, stateless component called once at top level or inside a `FlowLoop`, with matching data input/output specs. Use `weights=` for shared constants or `weight_fields=` for per-layer dense fields inside a loop.

### Native Craft Boundary Helpers

[tiiny_kernels/craft.py](tiiny_kernels/craft.py) provides optional Craft operations (`shard` and `packed_kv_cache`) for native stages adjacent to external kernels (used in regular Craft `forward()` methods, not inside `@tk.kernel`):

```python
from tiiny_kernels.craft import packed_kv_cache, shard


def project(context, projection):
    return shard(projection(shard(context, axis=0)), axis=2)


def append_keys(packed_keys, key_cache, past, count):
    return packed_kv_cache(packed_keys, key_cache, valid_length=past, current_length=count, bfp_axis=3)
```

## Numerical and Latency Verification

Run disassembly checks and build standalone HMM comparison packages from the repository root:

```bash
example=tiiny-kernels/examples
out=work_dirs/first_kernel
python "$example/check_assembly.py"
python "$example/build_maps.py" "$out" --op fused_add_mul --rows 512 --width 4096 --stripes 16
python "$example/build_norm.py" "$out/norm" --rows 256 --width 1024 --compare
```

Copy `deploy/`, `norm/deploy/`, and [testing.py](tiiny_kernels/testing.py) to an XH2 ASIC host (with `tiiny_runtime` or `tcim_lite` plus NumPy) and run both load orders:

```bash
python testing.py deploy --op fused_add_mul --runs 100
python testing.py deploy --op fused_add_mul --runs 100 --reverse
python testing.py norm/deploy --op residual_norm --runs 100
python testing.py norm/deploy --op residual_norm --runs 100 --reverse
```

## Offline Schedule Tuning

Use `Study` and the `tk` CLI to compare candidate schedules on frozen samples ([examples/tune.py](examples/tune.py)):

```bash
study=tiiny-kernels/examples/tune.py:study
out=work_dirs/first_tune
mkdir -p "$out"
tk inspect "$study"
tk plan "$study" dsl --schedule '{"stages":1}'
tk sweep "$study" --work-dir "$out" --budget 3 \
  --proposals '[{"implementation":"dsl"},
    {"implementation":"dsl","schedule":{"engine":"rvv","chunk":32768}},
    {"implementation":"dsl","schedule":{"stages":1}}]' > "$out/results.json"
tk resume "$study" --work-dir "$out" --budget 5
```

Pass verified `trial_id`s to `tk prepare` to package a reproducible ASIC benchmark (`testing.py --op experiment`), then review raw timing and accuracy reports with `Benchmark.review(report)` and `Study.best_verified(...)`.
