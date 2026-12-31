# XH2 Hardware and Kernel Authoring Basics

[Home](../README.md) · [Architecture](../ARCHITECTURE.md) · [Contributing](../CONTRIBUTING.md) · [Operator Catalog](operators.md) · [ISA Fields](isa.md) · [Device Primitives](xh2.md)

Before writing your first hand-scheduled XH2 kernel, answer three questions: **Which tile processes this slice? Where does the data live in global memory (GM) and scratchpad memory (SM)? Who reads it last, and when is it safe to overwrite?**

This walkthrough computes `out = (x + y) * y` on two `[1, 128, 128]` FP16 tensors. In practice you can call [`tiiny::map`](../examples/fused_add_mul.cpp); expanding the transfer, compute, and store steps makes tiling and debugging explicit.

## Hardware Data Path

The example uses the dual-core `tiiny::map` configuration: 2 cores, 4 tiles per core (8 tiles total), and 4 RISC-V hardware threads (`RV0`–`RV3`) per tile sharing that tile's 4 MiB on-chip scratchpad memory (SM).

```text
GM (x, y) ── DMA load ──► SM ── RVV ──► SM ── DMA store ──► GM (out)
                          └── VP  ──────┘
```

- **GM (Global Memory)** holds inputs, weights, and outputs. **DMA** moves data between GM and SM. Identical SM addresses on different tiles refer to each tile's own private SM; cross-tile sharing requires explicit SM2SM DMA or GM handoff.
- **RV (RISC-V cores)** run control flow and issue commands. Here only `RV0` on each tile executes, using **RVV** vector instructions to read and write SM. `tiiny::vec::Half` processes 32 FP16 elements (64 bytes) per vector.
- **VP (Vector Processors)** accelerate large elementwise stripes via [`vp::Pipeline`](../tiiny_kernels/xh2/include/tiiny/pipeline.h) across 4 VPs per tile. VP and RVV share compute resources—drain one before issuing to the other.
- **TE (Tensor Engine)** runs matrix multiplications. Weights stage from GM to SM and then load into the weight buffer (WB). Before overwriting a WB bank, wait for the previous TE command reading that bank to finish.

## Ports, Offsets, and Addresses

This [`KernelSpec`](../tiiny_kernels/spec.py) has two data inputs: slots `0` and `1` point to the GM base addresses of `x` and `y`, slot `2` is the 512-byte SDK scratch slot, and slot `3` (`TIINY_OUTPUT_SLOT`) is the output. Always read port indices from the generated slot macros or `Config::PortSlots`.

With `128C` layout, each row of 128 FP16 elements is one full block (`256` bytes). Each tensor is `128 * 128 * 2 = 32768` bytes, split evenly across 8 tiles (`16` rows = `4096` bytes per tile). For `coreId = 1, tileId = 2`, the linear tile index is `1 * 4 + 2 = 6` and the GM byte offset is `6 * 4096 = 24576`:

| Tensor | GM Byte Range (relative to port base) | SM Byte Range on Tile 6 |
| --- | --- | --- |
| Input `x` | `[24576, 28672)` | `[0, 4096)` |
| Input `y` | `[24576, 28672)` | `[65536, 69632)` |
| Output `out` | `[24576, 28672)` | Overwrites consumed `x` vectors in place at `[0, 4096)` |

The `65536`-byte offset is the standard 64 KiB bank spacing between adjacent `map` inputs. Overwriting the SM copy of `x` never modifies `x` in GM.

## Hand-Written Load, Compute, and Store

Save the following C++20 kernel (e.g., `work_dirs/xh2-intro/add_mul.cpp`). `TK_KERNEL()` defines the device entry and passes `ctx`. Because each tile finishes independently with no 4-RV barrier, `RV1`–`RV3` return immediately:

```cpp
#include <tiiny/tile.h>

TK_KERNEL() {
    static_assert(TIINY_NCORE == 2);
    if (ctx.hartId % 4 != 0) {
        return;
    }

    constexpr size_t CHUNK_BYTES  = 16 * 128 * 2;
    constexpr size_t VEC_BYTES    = tiiny::vec::lanes * 2;
    constexpr size_t Y_BASE_BYTES = tiiny::bank_bytes;
    const size_t tile             = ctx.coreId * 4 + ctx.tileId;
    const size_t gm_offset        = tile * CHUNK_BYTES;

    tiiny::dma::load(ctx, 0, gm_offset, 0, CHUNK_BYTES);
    tiiny::dma::load(ctx, 1, gm_offset, Y_BASE_BYTES, CHUNK_BYTES);
    tiiny::dma::wait(ctx);

    for (size_t sm_offset = 0; sm_offset < CHUNK_BYTES; sm_offset += VEC_BYTES) {
        const auto x = tiiny::vec::read(sm_offset);
        const auto y = tiiny::vec::read(Y_BASE_BYTES + sm_offset);
        tiiny::vec::write(sm_offset, tiiny::vec::mul(tiiny::vec::add(x, y), y));
    }

    tiiny::dma::store(ctx, TIINY_OUTPUT_SLOT, gm_offset, CHUNK_BYTES);
}
```

1. `dma::load` takes `(ctx, input_slot, gm_byte_offset, sm_byte_offset, num_bytes)`. Calling `dma::wait(ctx)` after both loads guarantees complete SM data before RVV reads it.
2. The loop advances 64 bytes per iteration (64 iterations per tile), overwriting `x` only after both operands are read into registers.
3. `dma::store` waits for RVV completion and writes `CHUNK_BYTES` from SM byte offset `0` to `TIINY_OUTPUT_SLOT` at `gm_offset`.

## Key Hardware Rules

| Topic | Rule | Reference |
| --- | --- | --- |
| Address units | High-level `vec::read/write` and `dma::load/store` take **bytes**. Low-level commands use typed units: `Bytes` (GM for `LoadCmd`/`StoreCmd`), `GmLine` (64 B lines), `SmWord` / `WbWord` (16 B words), and `lines64` (64 B lines for NL) | [address.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/address.h) · [ISA Fields](isa.md#address-units-and-routing) |
| Routing masks | `TileMask` is a 4-bit intra-core logical mask converted via `physical_mask(mask, ctx.tileId, ctx.corePhyId)`; `PhysicalMask` is an 8-bit physical mask (bit `2 * tile + core_phy`) | [route.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/route.h) |
| Field & layout checks | Use `Field<Shift, Width>`, `LocalDma`/`LocalDma64`, `TensorShape`/`AutoStrides`, `GemmPlan`, and `isValidLayout`. Validate dynamic dimensions with `fits`/`fits_bytes`/`fits_span`/`try_with_width` rather than relying on bit truncation | [local_dma.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/local_dma.h) · [tensor_layout.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/tensor_layout.h) · [sm_layout.h](../tiiny_kernels/xh2/include/tiiny/xh2/mem/sm_layout.h) |
| Engine lock & SM/WB hazards | Drain VP before RVV (and vice versa); wait for TE before reusing a WB bank; declare and verify SM buffer lifetimes via `SmLayout.completed_before` | [resources.py](../tiiny_kernels/xh2/resources.py) · [execution.py](../tiiny_kernels/xh2/execution.py) |
| Signals & barriers | Assign distinct signals from [signals.h](../tiiny_kernels/xh2/include/tiiny/xh2/core/signals.h) to overlapping async commands and consume them with `tiiny::sync::wait(sig)`. For cross-tile `DMA_SM2SM`, use `SMS` (local source done), `SMD` (receiver readable), and `DMS` (remote ack to sender). Every participant in `BARRIER4R`, `BARRIER4T`, or `BARRIER_ALL` must arrive in the same order and count—never return early or skip empty chunks | [barrier.h](../tiiny_kernels/xh2/include/tiiny/xh2/core/barrier.h) · [Cross-Tile Sync](isa.md#cross-tile-synchronization) |
| Toolchain & safety gates | Minimum C++20 (`HDPL` device stdlib omits `<concepts>`, `<span>`, `<bit>`). Mark entries with `TK_KERNEL()` and device helpers with `TK_DEVICE`. Direct ISIM loads only the ELF `KERNEL` section and rejects non-empty `.got`/`.got.plt`. Including `tiiny/{kernel,tile,row}.h` or `tiiny/xh2/tile/*.h` enables RVV safety checks automatically | [sdk.py](../tiiny_kernels/xh2/sdk.py) · [rvv.py](../tiiny_kernels/xh2/rvv.py) · [Device Primitives](xh2.md#device-header-dependencies-and-build-cache) |

## Hardware MacroTrace Profiling

To inspect real hardware engine overlap (`load0`/`load1`/`store`/`dma`/`te`/`vec512_vp0..3`/`nl`/`barrier`/`sync`) and idle bubbles without modifying operator C++ source, use the zero-invasive MacroTrace helpers in [hw_profile.py](../tiiny_kernels/xh2/hw_profile.py): `tk.xh2.wrap_hw_macro_trace`, `tk.xh2.parse_hw_macro_trace`, `tk.xh2.export_perfetto_trace`, and `tk.xh2.format_macro_trace_summary`. See [Hardware MacroTrace Profiling](xh2.md#hardware-macrotrace-profiling-and-perfetto-export).

## Troubleshooting

| Symptom | First Check |
| --- | --- |
| First chunk is correct, later chunks repeat or misalign | Recompute each tile's GM byte range on host; verify element count, physical stride, and 16-byte `SmWord` conversion |
| Output is all zeros or matches another tensor | Check `TIINY_OUTPUT_SLOT` and confirm the result sits at SM offset `0` (where `dma::store` reads) |
| Single chunk passes, prefetching fails intermittently | Sketch simultaneously live SM ranges, validate with [`isValidLayout`](../tiiny_kernels/xh2/include/tiiny/xh2/mem/sm_layout.h), and run direct ISIM with `check_sm_hazard=2` |
| ISIM reports `WAITING_SYNC` or `WAITING_BARRIER` | Read `result.format_report()` for the waiting PC. For sync, check whether the signal was issued or already consumed; for barriers, check for early returns, skipped tail chunks, or mismatched barrier types |
