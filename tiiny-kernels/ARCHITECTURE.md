# tiiny-kernels Architecture

[Home](README.md) · [XH2 Basics](docs/xh2-basics.md) · [Contributing](CONTRIBUTING.md) · [Operator Catalog](docs/operators.md) · [Device Primitives](docs/xh2.md)

Craft defines model topology and graph boundaries; `tiiny-kernels` implements operators inside those boundaries. Both connect in a single device graph via Tiiny IR `ExternalStage` (V1) and `ExternalStageV2` (V2). Model exporters declare swappable candidates and opt in via `CompilePolicy` while HMCC compiles all native stages.

## Package Layout

```text
tiiny-kernels/tiiny_kernels/
├── compiler/            # DSL frontend, IR, schedules, templates & C++ codegen (SDK-free)
├── language/            # @tk.kernel expression primitives & NumPy host reference
├── ops/                 # Built-in & experimental ops (all registered ops use PlannedKernelOp)
│   ├── add/
│   ├── attention/       # tiled / sparse / d64 / d256 / cross128 / prefix / qsa / causal / rvv / te
│   ├── ffn/             # swiglu & fused/{fused_swiglu, modulated_fused_swiglu, post_attention}
│   ├── gather/
│   ├── linear/
│   ├── moe/             # prefill / small / small_batch
│   ├── normalization/
│   ├── qkv/
│   ├── recurrent/       # gdr_decode / gdr_output / block / commit
│   ├── base.py          # Registry: create_op / get_op / list_ops
│   └── experimental.py  # Reference & experimental operator exports
├── xh2/                 # XH2 compilation, resources, audits, ISIM, MacroTrace & Craft binding
│   ├── include/tiiny/   # Public headers & xh2/{core, isa, mem, te, tile}/ device primitives
│   ├── packing/         # W4/W8 physical quantized weight packers
│   ├── config_gen.py    # ConfigHeader & named ABI port slot generation
│   ├── resources.py     # SmAllocation / SmLayout lifetime checker
│   ├── execution.py     # ExecutionPlan command issue/wait/reuse checker
│   ├── identifiers.py   # C++20 identifier & collision checks
│   ├── lut.py           # Unified activation LUT presets & caching
│   ├── compiler.py      # HDPL multi-TU compilation, dep tracking & caching
│   ├── odr.py / rvv.py  # Archive symbol ODR audit & RVV safety checker
│   ├── hw_profile.py    # Zero-invasive hardware MacroTrace profiler & Perfetto exporter
│   ├── isim*.py         # Direct ISIM linking, worker pool, IPC & diagnostics
│   └── craft.py / sequence.py
├── evaluation/          # Frozen fixtures, Trials, ASIC Benchmarks & graph qualification
├── kernel_op.py         # KernelOp / KernelPlan / PlannedKernelOp base classes & contract gates
├── spec.py / recipe.py  # V1/V2 port specs & build recipes
├── weights.py           # Logical WeightSpec & SSFP quantization descriptors
├── task.py / study.py   # Task boundaries, proposals & multi-implementation Study
└── cli.py               # python -m tiiny_kernels / tk CLI
```

Common Craft integration lives under [tiiny_export/exporters/common/craft/](../tiiny_export/exporters/common/craft/):

- [policy.py](../tiiny_export/exporters/common/craft/policy.py): `CompilePolicy.native()` / `CompilePolicy.optimized()`, `KernelCandidate`, `ResolvedKernelPolicy`, and frozen `ResolvedKernelBinding`.
- [pipeline.py](../tiiny_export/exporters/common/craft/pipeline.py), [worker.py](../tiiny_export/exporters/common/craft/worker.py), [text.py](../tiiny_export/exporters/common/craft/text.py): parent-process policy resolution, kernel compilation, and binding freeze; parallel workers validate digests and consume frozen bindings only.
- [kernels.py](../tiiny_export/exporters/common/craft/kernels.py), [packed.py](../tiiny_export/exporters/common/craft/packed.py), [weights.py](../tiiny_export/exporters/common/craft/weights.py), [build.py](../tiiny_export/exporters/common/craft/build.py): operator binding helpers, `PackedWeight` SSFP packing, and kernel-aware build fingerprints.

## From Formula to Device Graph

```mermaid
flowchart TD
    DSL["@tk.kernel"] --> AST["Parser & Program"] --> Plan["Plan (shapes, schedule, resources)"]
    Plan --> Gen["Elementwise & Row C++ Codegen"]
    Plan -->|RMSNorm, Linear & Gated FFN| KP["KernelPlan (contract, layout, schedule)"]
    Builtin["PlannedKernelOp"] --> KP
    KP --> GenCfg["Named Port Slots & ConfigHeader"]
    KP --> Audit["SM Lifetime & ExecutionPlan Audit"]
    Gen --> Recipe["Kernel Recipe & V1 / V2 Port Spec"]
    GenCfg --> Recipe
    Recipe --> Archive["HDPL Compile, ODR/RVV Gates & Archive"]
    Archive --> Link["hdpl-ld Standalone Link"]
    Link --> Sim["ISIM Worker Pool & SimResult"]
    DSL --> Host["NumPy Host Reference"]
    Host --> Check["Per-Output Verification"]
    Sim --> Check
    Archive --> External["ExternalStage / ExternalStageV2"]
    Craft["Craft Model"] --> Native["Native Stages"]
    Native --> Graph["Tiiny IR Program"]
    External -->|GraphBuilder.call or replace_component| Graph
    Graph --> Package["HMM, ports.json & Weight Package"]
```

- [compiler/frontend.py](tiiny_kernels/compiler/frontend.py) parses function source into a static expression graph. Calling the decorated function runs the host reference. [compiler/lowering.py](tiiny_kernels/compiler/lowering.py) selects a device implementation (lowering elementwise/row expressions to templates and structured RMSNorm/Linear/gated-FFN expressions through `KernelPlan`). C++ generation requires only Python.
- [kernel_op.py](tiiny_kernels/kernel_op.py) standardizes `KernelPlan` and `PlannedKernelOp`: every registered operator declares its port contract, SM layout (`SmLayout`), optional command schedule (`ExecutionPlan`), and generated C++20 `ConfigHeader` (`Config::PortSlots`).
- [xh2/compiler.py](tiiny_kernels/xh2/compiler.py) drives HDPL compilation, tracks header dependencies, runs ODR ([xh2/odr.py](tiiny_kernels/xh2/odr.py)) and RVV safety ([xh2/rvv.py](tiiny_kernels/xh2/rvv.py)) audits, caches object files, and publishes verified archives.
- [xh2/isim.py](tiiny_kernels/xh2/isim.py) links an archive with a cached global `launcher.o` via `hdpl-ld` and runs it in a pooled ISIM worker with shared-memory IPC, cross-kernel `DeviceBuffer` reuse, and structured per-engine diagnostics.
- [xh2/craft.py](tiiny_kernels/xh2/craft.py) binds archives to Tiiny IR stages. [xh2/sequence.py](tiiny_kernels/xh2/sequence.py) records fixed-length row loops (`tk.scan`). [tiiny_kernels/craft.py](tiiny_kernels/craft.py) provides optional native Craft helpers (`shard`, `packed_kv_cache`).

Private `tiiny_ir` SDK helpers are isolated in [xh2/sdk.py](tiiny_kernels/xh2/sdk.py). Ordinary elementwise formulas do not import attention, FFN, or simulator modules.

## Separating Declarations, Recipes, and Compiled Stages

| Object | How to Obtain | How to Use |
| --- | --- | --- |
| `KernelFunction` | Decorate a function with `@tk.kernel` | `fn(x, y)` runs host reference; `fn.ir` inspects expressions |
| `Plan` | `op = fn.plan(shape)` | `op.describe()` inspects schedule/resources; `op.edit(...)` derives a new plan |
| `KernelOp` / `PlannedKernelOp` | DSL `Plan` or built-in operator | `op.spec()` derives contract; `op.sm_layout` inspects SM usage; `op.build()` returns recipe; `op.bind(dir)` binds archive |
| `Kernel` | `fn.build(shape)`, `op.build()`, or manual recipe | `recipe.spec` is a property; `recipe.compile(cache)` builds archive; `recipe.export(...)` exports standalone HMM |
| `ExternalStage` / `ExternalStageV2` | `op.stage(registry)`, `registry.stage(recipe)`, or `op.bind(dir)` | V1 uses `graph.call(stage, ...)`; V2 uses `tk.bind_graph(...)` |

### Two V2 Binding Paths

Given `import tiiny_kernels as tk`, a `tir.GraphBuilder` `graph`, two graph inputs, and a `tir.ConstantBinding` `scale`:

```python
# Model export path: archive was precompiled in the parent process.
stage = op.bind(directory)
call = tk.bind_graph(graph, stage, weights={"weight": scale})
hidden, normalized = call(x, residual)
```

```python
# Standalone path: compile and bind from the declaration directly.
registry = tk.Registry(cache)
call = registry.bind_graph(graph, op, weights={"weight": scale})
hidden, normalized = call(x, residual)
```

Bind read-only weights and private workspaces outside device loops. When passing `tir.LayerBinding(rows)`, pass `layer=` on each call inside the loop so Tiiny IR indexes the graph's read-only table by absolute layer index.

## Where Changes Belong

| Change | Location & Constraints |
| --- | --- |
| Compose a new formula from existing primitives | Write a `@tk.kernel` function; inspect `recipe.variant` and `recipe.source`. |
| Add a DSL primitive | Add reference semantics in [language](tiiny_kernels/language/__init__.py), validate signature in [frontend.py](tiiny_kernels/compiler/frontend.py), infer shape/precision in [shapes.py](tiiny_kernels/compiler/shapes.py), and lower in [elementwise.py](tiiny_kernels/compiler/elementwise.py) or [rows.py](tiiny_kernels/compiler/rows.py). |
| Add a hand-written operator family | Subclass `PlannedKernelOp` under `ops/<family>/`, register in [ops/__init__.py](tiiny_kernels/ops/__init__.py), place reusable headers under [xh2/include/tiiny/](tiiny_kernels/xh2/include/tiiny/), and keep `op.spec() == op.build().spec`. |
| Enable kernels in a Craft exporter | Declare swappable candidates in `kernel_candidates()` (or `declare_kernels()`); [common/craft/policy.py](../tiiny_export/exporters/common/craft/policy.py) resolves `CompilePolicy` routes and [common/craft/pipeline.py](../tiiny_export/exporters/common/craft/pipeline.py) compiles them once in the parent process and verifies frozen `ResolvedKernelBinding` digests in parallel workers. |
| Change port contracts or storage roles | Update Python specs, `ConfigHeader` / port macros, archive metadata, Tiiny IR binding, and upstream producer layouts together. |

## Verification Boundaries

| Stage | Checks & Guarantees |
| --- | --- |
| Declaration | `PlannedKernelOp` validates shapes, alignment, SM lifetimes (`SmLayout`), and command schedules (`ExecutionPlan`) offline. |
| Compilation | Entry port macros and `ConfigHeader` are generated from the contract; conflicting user defines are rejected. Cache keys include toolchain fingerprints, `compat_version`, and HDPL preprocessor dependencies. |
| Archive Gates | ODR symbol audit ([xh2/odr.py](tiiny_kernels/xh2/odr.py)) and RVV safety audit ([xh2/rvv.py](tiiny_kernels/xh2/rvv.py)) run before publication. |
| Binding | `op.verify` and `op.bind` verify checksums, ports, compatibility version, operator name, and recipe digest. |
| Parent & Workers | [common/craft/pipeline.py](../tiiny_export/exporters/common/craft/pipeline.py) & [worker.py](../tiiny_export/exporters/common/craft/worker.py) freeze `ResolvedKernelBinding` digests in the parent and reject tampered archives before graph construction. |
| Whole-Graph Reuse | [common/craft/build.py](../tiiny_export/exporters/common/craft/build.py) hashes `tiiny_kernels` sources, model device sources, and `CraftBuildGroup.kernel_dependencies` into the build fingerprint. |
