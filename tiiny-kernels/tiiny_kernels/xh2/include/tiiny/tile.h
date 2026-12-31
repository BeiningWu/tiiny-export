#pragma once
#include <tiiny/kernel.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/signals.h>

// Byte addresses in public helpers. Conversion to command units is local.
namespace tiiny {
namespace nl {
HDPL_KEYWORD_DEVICE inline void init(Context &ctx) {
    loadTable(ctx);
    sync::wait(signals::kNlTableDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

HDPL_KEYWORD_DEVICE inline void apply(Context &ctx, size_t sm_address, size_t bytes) {
    device::barrier::rvWaitForRvvDone(ctx);
    applyInPlace(sm_address / 16, bytes / 64, signals::kNlActivateDone);
    sync::wait(signals::kNlActivateDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace nl

// Each tile owns disjoint chunks. Place each live input in a separate bank.
// Results may overwrite inputs only after every shared expression has been read.
template<size_t Elements, size_t Chunk, unsigned Inputs, unsigned Outputs, bool Table, typename F>
HDPL_KEYWORD_DEVICE inline void tiles(Context &ctx, F body) {
    static_assert(TIINY_NCORE == 2 && Elements && Elements % 32 == 0);
    static_assert(Chunk && Chunk % 32 == 0 && Chunk * 2 <= bank_bytes);
    static_assert(Inputs >= 1 && Inputs <= 4 && Inputs <= map_inputs);
    static_assert(Outputs >= 1 && Outputs <= 4 && Outputs <= map_outputs);
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const size_t tile = ctx.coreId * 4 + ctx.tileId;
    if constexpr (Table) {
        nl::init(ctx);
    }
    for (size_t begin = tile * Chunk; begin < Elements; begin += 8 * Chunk) {
        const size_t bytes = (Elements - begin < Chunk ? Elements - begin : Chunk) * 2;
        detail::load_banks<Inputs>(ctx, begin * 2, bytes);
        body(bytes);
        for (unsigned slot = 0; slot < Outputs; ++slot) {
            dma::store_blocking(ctx, TIINY_OUTPUT_SLOT + slot, begin * 2, slot * bank_bytes, bytes, signals::kStoreDone);
        }
    }
}
} // namespace tiiny
