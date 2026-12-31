#pragma once
#include <tiiny/kernel.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/weight_dma.h>
#include <tiiny/xh2/tile/value_group.h>

#include "layout.h"
#include "product.h"

namespace tiiny::causal {
using QueryRows  = cmd::LocalDma<{.rows = PER_CORE, .row_bytes = 2 * TILE_BYTES, .pitch_bytes = FP16_ROW}>;
using OutputRows = cmd::LocalDma<{.rows = PER_CORE * 2, .row_bytes = TILE_BYTES, .pitch_bytes = WIDTH}>;

TK_DEVICE_INLINE void pack_value(unsigned src, unsigned dst) {
    static_assert(GROUP == 64 && TILE_BYTES == 64);
    tile::pack_value_group<sm::TRANSPOSED, sm::PACKED>(src, dst);
}

HDPL_KEYWORD_DEVICE inline void store_output(Context &ctx, unsigned token = 0) {
    using namespace cmd;
    device::barrier::rvWaitForAllCmd(ctx);
    const uint64_t dst = ctx.variableMemSpaces[TIINY_OUTPUT_SLOT] + (2 * token + ctx.coreId) * PER_CORE * FP16_ROW + ctx.tileId * TILE_BYTES;
    StoreCmd<OutputRows>::issue(ctx, sm::OUTPUT, dst, signals::kStoreDone);
    sync::wait(signals::kStoreDone);
    device::barrier::rvWaitForAllCmd(ctx);
}
} // namespace tiiny::causal
