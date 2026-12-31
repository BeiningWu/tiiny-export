# XH2 ISA Command Fields and Synchronization

[Home](../README.md) · [XH2 Basics](xh2-basics.md) · [Device Primitives](xh2.md) · [Operator Catalog](operators.md)

Use the headers under [xh2/include/tiiny/xh2/isa/](../tiiny_kernels/xh2/include/tiiny/xh2/isa/) to encode low-level XH2 command descriptors while controlling issue order, addresses, and waits in C++20. For higher-level reusable building blocks, prefer [Reusable Operator Tiles](xh2.md#reusable-operator-tiles). Always validate dynamic dimensions in the plan or kernel entry before issuing commands.

## Target Compatibility

`tk.xh2.COMPAT_VERSION` specifies the XH2 compatibility version targeted by HDPL device code (currently XH2 V2 for both `KernelSpec` and `KernelSpecV2`). The value is recorded in `model.json` (`tiiny_kernel.compat_version`) and included in compilation cache keys. Legacy archives without this field remain readable (`BundleInfo.compat_version is None`), while incompatible explicit versions fail archive verification.

Direct ISIM sets `RUN_ON_SUBTARGET=2` by default before loading the simulator library (`SimOptions.extra_env` takes precedence; equivalent values like `0x2` normalize to `2`, and conflicting values fail before launch). Inspect `result.effective_options["RUN_ON_SUBTARGET"]` to confirm the active target.

In C++20, `cmd::Target::from(ctx)` distinguishes runtime hardware revisions from the compiled compatibility target:
- `auto_map(true)` selects final-step FP32-residual-to-FP16 mapping;
- `cfg_enabled()` controls generic TE configuration;
- `needs_vp_pair()` indicates whether the revision requires paired VP conversions.

## Address Units and Routing

| Type | Unit / Meaning |
| --- | --- |
| `Bytes` | Byte address (used for GM arguments of `LoadCmd` and `StoreCmd`) |
| `GmLine` | 64-byte line address (32-bit; consumed by `GmDmaCmd::load`) |
| `SmWord` | 16-byte SM word address (18-bit; 4 MiB per tile) |
| `WbWord` | 16-byte WB word address (`WbLayout` computes weight, bias, exponent, and scale bases) |
| `TileMask` | 4-bit intra-core logical destination mask (`0` targets the issuing tile) |
| `PhysicalMask` | 8-bit physical destination mask (bit `2 * tile + core_phy` selects one tile) |

```cpp
#include <tiiny/xh2/isa/address.h>
#include <tiiny/xh2/isa/route.h>

using namespace tiiny::cmd;
constexpr auto GM = GmLine::from_bytes(Bytes{4096});
constexpr auto SM = SmWord::from_bytes(Bytes{4096});
static_assert(GM.value == 64 && SM.value == 256);
static_assert(physical_mask(TileMask{3}, 0, 1).value == 0x0a);
static_assert(PhysicalMask{3}.value == 0x03);
```

Distributed loads via [core/route_load.h](../tiiny_kernels/xh2/include/tiiny/xh2/core/route_load.h) (`dma::load_distributed<BytesPerTile>`) accept a full-row GM byte base and internally add `ctx.tileId * BytesPerTile` (64-byte or 128-byte granularity).

`Field<Shift, Width>` counts bit offsets from the low bit of the 64-bit register. Out-of-range `pack`, misaligned `from_bytes`, and invalid ring lengths fail at compile time under `consteval`. For runtime values, check bounds explicitly with `Field::fits`, `GmLine::fits_bytes`, and `SmBuffer::fits_span` instead of relying on bit masking. Prefer `PhysicalMask` and `SmWord` over raw integer overloads in new code.

## Shapes and Strides

`H`, `W`, and `C` share 24 bits alongside a 4-bit split field describing the bit widths allocated to `H` and `C`. `TensorShape<H, W, C>` chooses minimal widths for `H` and `W` by default and assigns the remaining bits to `C`; fixed layouts may pass explicit `C` and `H` bit widths as the 4th and 5th template arguments. Reserve enough width bits for the maximum dynamic `W`:

```cpp
#include <tiiny/xh2/isa/tensor_layout.h>

using namespace tiiny::cmd;
static_assert(TensorShape<32, 512, 4>::bits == 0x041f1ff3);
using Dynamic = TensorShape<1, 1, 4, 12>;
static_assert(Dynamic::MAX_WIDTH == 256);
```

## Weight Buffer, Vector, Top-K, and Nonlinear Commands

- **`WeightBufferCmd::control`** ([isa/sm_dma.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/sm_dma.h)) takes `SmWord` and `WbWord` and selects `I8`, `HMFP8`, or `HMFP16` via `WeightFormat`.
- **`VectorCvt`** ([isa/vector_cmd.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/vector_cmd.h)) supports partial tail channels via `VectorCvt{}.hmbfp(valid_channels, exp_boost)` (`valid_channels` in `1..64`; stored as `valid_channels - 1`). Default rounding is RNE, clamping FP16 `±Inf` to `±65504` and `NaN` to `0`. `VectorCmd::Pack` retains the full 64-channel encoding.
- **`VectorCmd::whole_row_max` / `whole_row_sum`** take the tail block's valid FP16 channel count (`1..32`).
- **`VectorTopK<Channels, K, Output>`** ([isa/vector_topk.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/vector_topk.h), used in [ops/moe/topk.h](../tiiny_kernels/ops/moe/topk.h)) processes one contiguous FP16 row up to 448 channels with `K` in `1..min(Channels, 56)`, writing `TopKOutput::Values` or `TopKOutput::Indices`.
- **`NonlinearCmd<Slot>`** ([isa/nonlinear_cmd.h](../tiiny_kernels/xh2/include/tiiny/xh2/isa/nonlinear_cmd.h)) derives both table-load and NL execution slots from a single `LutSlot` (`LUT0` default). Use `nl::apply` for distinct source/destination buffers and `nl::apply_grouped` when scheduling two adjacent NL instructions:

```cpp
constexpr auto SLOT = tiiny::cmd::LutSlot::LUT1;
tiiny::nl::loadTable<SLOT>(ctx, gm_bytes);
tiiny::sync::wait(tiiny::signals::kNlTableDone);
tiiny::nl::applyInPlace<SLOT>(sm_word, lines64, tiiny::signals::kNlActivateDone);
tiiny::sync::wait(tiiny::signals::kNlActivateDone);
```

## Cross-Tile Synchronization

- `SMS` signals completion on the issuing (source) tile.
- `SMD` signals the receiving (destination) tile that incoming data is readable.
- `DMS` returns a completion acknowledgement from one remote destination back to the sender.

`SignalRoute.sender_fanout()` models one local `SMS` plus three remote `DMS` completions so each sender knows when its source buffer and signal numbers may be reused. Before reading gathered results from peer tiles, align the command streams with a barrier:

```python
from tiiny_kernels.xh2 import CommandBarrier, ExecutionPlan, Issue, SignalRoute, SmRegion, Wait

regions = (SmRegion("src", 0, 64), SmRegion("dst", 256, 256))
send = Issue("send", "sm2sm", (140, 141, 142, 143), reads=("src",), writes=("dst",), route=SignalRoute.sender_fanout())
store = Issue("store", "store", (117,), reads=("dst",))
plan = ExecutionPlan(regions, (send, Wait("send"), CommandBarrier("4t"), store, Wait("store")))
```

| Plan Event | Device Semantics |
| --- | --- |
| `Wait(name)` | Consumes local completion signals for `name` and releases their signal IDs |
| `CommandBarrier("4t")` | `sync::command_barrier_4t(ctx)` — aligns command streams across the 4 tiles of one core |
| `CommandBarrier("all")` | `sync::command_barrier_all(ctx)` — aligns command streams across both cores |
| `Drain()` | Current RV waits for local tile commands via `barrier_dp_all` |
| `Drain(align_core=True)` | Local drain followed by intra-core handshake (signals 19–22) |

Both command barriers are issued by `RV0` on every participating tile without consuming pending sync signals. When RVV needs to read back results directly, pair with an explicit RV wait (and 4-RV alignment if multiple harts participate). For cross-core transfers, use `CommandBarrier("all")`.
