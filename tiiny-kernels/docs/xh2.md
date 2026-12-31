# XH2 Device Primitives, Build Cache, and Archives

[Home](../README.md) · [XH2 Basics](xh2-basics.md) · [ISA Fields](isa.md) · [Architecture](../ARCHITECTURE.md) · [Contributing](../CONTRIBUTING.md) · [Operator Catalog](operators.md)

Start with [Manual Schedules and C++ Primitives](../GUIDE.md#manual-schedules-and-c-primitives) for an introduction to hand-written kernels. For low-level command encoding, address units, and cross-tile sync rules, see [XH2 ISA Fields and Synchronization](isa.md).

## Public Headers

`tk.xh2.include_dir()` returns the header root. Place `TK_KERNEL()` in the single entry translation unit. Mark device helper functions with `TK_DEVICE` (defined in `tiiny/xh2/core/device.h` and re-exported by `tiiny/entry.h`), which expands to `HDPL_KEYWORD_DEVICE` without implying `inline`. Pure encoding helpers shared between host and device use plain `constexpr` / `consteval`.

| Header | Scope |
| --- | --- |
| [entry.h](../tiiny_kernels/xh2/include/tiiny/entry.h) | HDPL kernel entry macro (`TK_KERNEL()`), `TK_DEVICE`, and `ctx` |
| [kernel.h](../tiiny_kernels/xh2/include/tiiny/kernel.h) | `tiiny::map` and `tiiny::vec` elementwise operations |
| [tile.h](../tiiny_kernels/xh2/include/tiiny/tile.h) | Tiled transfers, multi-output maps, and nonlinear LUT helpers |
| [row.h](../tiiny_kernels/xh2/include/tiiny/row.h) | Row reductions, normalization, broadcasts, and softmax |
| [pipeline.h](../tiiny_kernels/xh2/include/tiiny/pipeline.h) | Four-VP stripe pipeline (single- and double-buffered) |

Lower-level headers are organized under [isa/](../tiiny_kernels/xh2/include/tiiny/xh2/isa/), [core/](../tiiny_kernels/xh2/include/tiiny/xh2/core/), [mem/](../tiiny_kernels/xh2/include/tiiny/xh2/mem/), [te/](../tiiny_kernels/xh2/include/tiiny/xh2/te/), and [tile/](../tiiny_kernels/xh2/include/tiiny/xh2/tile/).

## Reusable Operator Tiles

Headers under `tiiny/xh2/tile/` collect device primitives shared across multiple built-in operators and compile cleanly both with HDPL and under host C++20 syntax checks:

| Header | Key Primitives | Reused By |
| --- | --- | --- |
| [pack.h](../tiiny_kernels/xh2/include/tiiny/xh2/tile/pack.h) | `PackVp4`, `pack256C_vp4_issue/wait`, `pack256C_fast` | `ModulatedFusedSwiGLUOp`, `PostAttentionOp`, `PackedQKVOp` |
| [norm.h](../tiiny_kernels/xh2/include/tiiny/xh2/tile/norm.h) | `scalar::{read_float, read_groups, inv_sqrt, f32_to_f16_bits}`, `RmsNormAdaLn<Cfg>` | `ModulatedFusedSwiGLUOp`, `PostAttentionOp`, `PackedQKVOp` |
| [linear.h](../tiiny_kernels/xh2/include/tiiny/xh2/tile/linear.h) | `transfer_block_256`, `issue_gemm_step` | `PostAttentionOp`, `PackedQKVOp` |
| [activation.h](../tiiny_kernels/xh2/include/tiiny/xh2/tile/activation.h) | `gated_add_4rows`, `LutGatedProduct` | `FusedSwiGLUOp`, `ModulatedFusedSwiGLUOp`, `PostAttentionOp` |
| [rope.h](../tiiny_kernels/xh2/include/tiiny/xh2/tile/rope.h) | `HeadQkNormRope<Cfg>` | `PackedQKVOp` |

### Row Transfers and Cross-Core Reduction

Cross-tile `DMA_SM2SM` uses `SMD` to notify receivers and `SMS` to release the sender's source buffer. In [te/projection_rows.h](../tiiny_kernels/xh2/include/tiiny/xh2/te/projection_rows.h), `te::transfer_row_output` is called collectively by all four tiles of a core: each datum sends `SMD` to the three peer tiles and finishes with a local copy carrying `SMS`, followed by intra-core alignment. `RowOutput::move` and `tile::transfer_block_256` share this dispatch.

For cross-core reductions ([te/row_reduction.h](../tiiny_kernels/xh2/include/tiiny/xh2/te/row_reduction.h)), direct SM exchange issues `SMS | SMD` per core and waits on signals `120` and `121` on both cores; GM-staged reduction waits on store signal `115` before load signal `116`.

## VP Stripe Buffers

Within each buffer stage, slots `[0, Inputs)` are read-only inputs, `[Inputs, Slots - 1)` hold intermediates, and the final slot holds the writeback result. Single buffering can load the next stripe's inputs while the previous writeback completes because the two DMAs target distinct slots; VP execution still waits for the prior store to finish. C++ enforces at compile time that input slots are never used as destinations. Double buffering processes two stripes per iteration; single buffering processes one. Both require per-tile stripe byte sizes to be multiples of 256.

## Compile-Time DMA, Vector, and Tensor Commands

- **DMA** ([isa/local_dma.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/local_dma.h)): C++20 struct NTTP `LocalDma<Gm, Sm>` (first argument GM, second SM; widths/pitches in bytes, 64-byte-aligned row widths), `LinearDma<Bytes>`, and `LocalDma64` for 64-byte-grouped interleaved planes. Dynamic transfers use [isa/gm_dma.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/gm_dma.h) (`GmDmaCmd`).
- **SM Transpose & Cross-Tile** ([isa/sm_dma.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/sm_dma.h)): `Fp16Transpose1024<Rows>`, `RowTo256C<Rows, Stripe, Shard>` ([ops/ffn/fused/csrc/gather.h](../tiiny_kernels/ops/ffn/fused/csrc/gather.h)), and `StripeCopy<Rows>` ([mem/sm_copy.h](../tiiny_kernels/xh2/include/tiiny/xh2/mem/sm_copy.h)).
- **Vector** ([isa/vector_cmd.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/vector_cmd.h)): `VectorCmd` and `VectorLayout<H, W, C, Row, Plane>` sharing layout encoding with [isa/tensor_layout.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/tensor_layout.h).
- **Tensor** ([isa/tensor_cmd.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/tensor_cmd.h)): 1x1 matrix-multiply encoding (completion signal 7) used by [ops/attention/tiled/tensor.h](../tiiny_kernels/ops/attention/tiled/tensor.h) and [te/te_command.h](../tiiny_kernels/xh2/include/tiiny/xh2/te/te_command.h).

## Device Header Dependencies and Build Cache

[xh2/sdk.py](../tiiny_kernels/xh2/sdk.py) passes `-std=c++20` for kernel translation units and the ISIM launcher while leaving native Tiiny IR graphs on SDK defaults. The HDPL device stdlib supports `concept`, `requires`, and `consteval`, but does not currently provide `<concepts>`, `<span>`, or `<bit>`.

[xh2/isim_link.py](../tiiny_kernels/xh2/isim_link.py) copies only the ELF `KERNEL` section to the simulated device and rejects images with non-empty `.got` or `.got.plt` sections. Inspect relocations with `llvm-objdump -r -C block.a` for `R_HMIPU_GOT_HI20` (for example, passing a `static constexpr` member by reference to `std::min` can emit a GOT load; compare by value instead).

`Kernel.key(tools)` computes an offline fingerprint and rejects computed/macro `#include` directives. `Kernel.compile(cache)` resolves exact dependencies with HDPL:

1. Initial builds run `hdplc++ -E -M` with a placeholder entry symbol to collect all included headers, then verify the actual `.d` file emitted by `-MD -MF` during compilation before publishing objects or archives.
2. Subsequent builds validate `deps/*.json` against toolchain fingerprints, flags, search paths, sources, and header contents.
3. Non-entry objects are cached under `objects/` and published via atomic rename on the same filesystem. Keep caches outside header search directories.
4. [xh2/odr.py](../tiiny_kernels/xh2/odr.py) audits archive object symbols for ODR conflicts, and [xh2/rvv.py](../tiiny_kernels/xh2/rvv.py) runs RVV safety checks automatically for kernels including `tiiny/{kernel,tile,row}.h` or `tiiny/xh2/tile/*.h`.

## Archive Verification

Compiled archives record `tiiny_kernel.name`, `tiiny_kernel.recipe_sha256`, and `tiiny_kernel.compat_version` at top level in `model.json`, covered by `checksums.json`, without changing the SDK's `Model` or port ABI. Pass the full directory to `op.verify(directory)` or `op.bind(directory)` to check contents, ports, operator name, and recipe digest. Setting `name=` changes only the stage display alias while preserving all checks.

To intentionally test an alternative implementation with matching ports, pass `ops.bind(directory, kernel=op.spec())` explicitly. Digests detect accidental mismatches and corruption; archives must still come from a trusted source.

## Hardware MacroTrace Profiling and Perfetto Export

[xh2/hw_profile.py](../tiiny_kernels/xh2/hw_profile.py) provides zero-invasive hardware MacroTrace instrumentation so you can inspect per-engine utilization, compute/DMA overlap, and idle bubbles on an XH2 ASIC without editing operator C++ source:

| API | Role |
| --- | --- |
| `wrap_hw_macro_trace(kernel_or_op, *, bytes_per_tile=4*1024*1024, hart_map=0x11111111, name=None)` | Wraps any `Kernel` or `KernelOp` by renaming the entry `TIINY_ENTRY` to `__tk_macro_trace_inner`, invoking `primitive_xh2_profile_start` / inner entry / `primitive_xh2_profile_stop` + `alignRvInThisTile`, restoring `ctx`, and appending an `int32` output buffer `Port((ntiles, bytes_per_tile // 4), "64C", (1, 64), dtype="int32")` (`bytes_per_tile >= 4096` and multiple of 256; default `hart_map=0x11111111` samples `RV0` on all 8 tiles) |
| `parse_hw_macro_trace(raw_tiles, *, ncore=2, hart_map=0x11111111, freq_hz=1_300_000_000.0, top_bubbles=10)` | Decodes 64-bit hardware trace packets per tile (handling `END_TAG`, 32-bit timestamp wrap, and overflow flags) and summarizes per-engine `cmd_count`/`busy_cycles`/`utilization_pct`/`avg_cmd_cycles`, `compute_busy_pct`, `dma_busy_pct`, `overlap_pct`, `idle_bubble_pct`, and `top_bubbles` with `prev_engine -> next_engine` attribution |
| `export_perfetto_trace(parsed, output_path)` | Exports Chrome Trace Event `.json` or `.json.gz` (one PID per `tile_<id>`, one TID per engine plus `idle` bubbles) for Perfetto UI |
| `format_macro_trace_summary(parsed)` | Formats a compact multi-tile text summary of engine utilization, overlap, and top bubbles |

## Binding Existing Archives or Adding a V1 Operator

See [ops/add/__init__.py](../tiiny_kernels/ops/add/__init__.py) and [ops/add/csrc/add_rvv.cpp](../tiiny_kernels/ops/add/csrc/add_rvv.cpp) for a minimal `PlannedKernelOp` V1 operator. Place implementations under `ops/<name>/` and export factories in [ops/__init__.py](../tiiny_kernels/ops/__init__.py).

When binding a trusted precompiled archive by ABI:

```python
from tiiny_kernels import KernelSpec, Port, ops

port = Port((1, 128, 128), "128C", (1, 1, 128))
spec = KernelSpec("rvv_add", inputs=(port, port), output=port)
stage = ops.bind(directory, kernel=spec, reference=reference)
```

When compiling from source, `Registry.stage` compiles and returns a bound stage. V1 stages plug directly into `GraphBuilder.call`; V2 stages use `Registry.bind_graph` (see [Explicit Craft Integration](../GUIDE.md#explicit-craft-integration)):

```python
from tiiny_kernels import Registry, add

registry = Registry(cache="kernel_cache")
stage = registry.stage(add())
result = builder.call(stage, x, y)
graph = builder.build(result)
compiled = registry.prepare(graph, "build_add")
compiled.export("package_add")
```

To build a custom V1 operator directly:

1. Provide HDPL C++20 source with `#include <tiiny/entry.h>` and `TK_KERNEL()` (see [ops/add/csrc/add_rvv.cpp](../tiiny_kernels/ops/add/csrc/add_rvv.cpp)). Use `KernelPlan.from_file`, `include_dirs`, and `TranslationUnit` for multi-file kernels.
2. Describe inputs and outputs with `Port(shape, layout, block, dtype, axis, strides)` (default contiguous FP16; HMFP8 requires `int8`, explicit packing axis, and physical strides).
3. Construct `KernelSpec(name, inputs, output)` and emit the config header and recipe through `KernelPlan`. Device code reads port slots via `Config::PortSlots` (inputs occupy `0..N-1`, slot `N` is 512-byte SDK scratch, slot `N+1` is output).
4. Verify in direct ISIM with `check_sm_hazard=2` before benchmarking on an idle XH2 ASIC.

## SDK and Archive Compatibility

- **V1 (`ExternalStage`)**: Single-output operators with data ports only; archive layout includes `abi.json`, `model.json`, `block.a`, optional `lut.npy`, and `checksums.json`.
- **V2 (`ExternalStageV2`)**: Multi-output operators, named read-only weights (`ConstantBinding` / `LayerBinding`), and private workspaces via `KernelSpecV2` and `bind_graph`. Requires Tiiny IR `>= 0.3.0` (`tiiny-export-env>=0.3.0`).
- **Recipe Verification & Headers**: Recipe digests include local headers, libraries, and LUT payloads, recording the search-root index when headers under different `include_dirs` share the same relative path (keep `include_dirs` ordering consistent for relocatable source trees). Declare local headers via `include_dirs` for offline `Kernel.key([])` computation; macro includes, `#include_next`, `__has_include`, or ambient `CPATH` headers defer resolution to the HDPL preprocessor.
- External stages reject extra storage overrides and implicit re-encoding. Sources and archives must come from trusted origins.
