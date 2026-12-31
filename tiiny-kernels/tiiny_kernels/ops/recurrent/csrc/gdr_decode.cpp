#include <tiiny/tile.h>
#include "gdr_decode_config_gen.h"
#include "gdr_step.h"

namespace {
using Slots              = Config::PortSlots;
constexpr unsigned LOAD  = tiiny::signals::kPipelineLoadBase;
constexpr unsigned STORE = tiiny::signals::kPipelineStoreBase;
static_assert(LOAD + 6 <= tiiny::signals::kNlActivateDone);

// Leave the value and 128 KiB state loads in flight during the gate lookup
// and Q/K transpose. Paired Q and K fit the same four-row transpose.
TK_DEVICE inline void prepare_inputs(Context &ctx, unsigned first) {
    using namespace tiiny;
    const unsigned qk = first / GROUP * ROW_BYTES;
    nl::loadTable(ctx);
    dma::load(ctx, Slots::Gate, 0, GATE, SCALE_BYTES, LOAD);
    dma::load(ctx, Slots::Beta, 0, BETA, SCALE_BYTES, LOAD + 1);
    dma::load(ctx, Slots::Query, qk, QUERY, QK_HEADS * ROW_BYTES, LOAD + 2);
    dma::load(ctx, Slots::Key, qk, KEY, QK_HEADS * ROW_BYTES, LOAD + 3);
    dma::load(ctx, Slots::Value, first * ROW_BYTES, VALUE, TILE_ROW_BYTES, LOAD + 4);
    dma::load(ctx, Slots::State, first * STATE_BYTES, STATE, HEADS * STATE_BYTES, LOAD + 5);

    sync::wait(signals::kNlTableDone);
    sync::wait(LOAD);
    nl::applyInPlace(GATE / 16, 1, signals::kNlActivateDone);
    sync::waitAll<LOAD + 2, 2>();
    expand_columns(QUERY, QUERY_COL);
    if constexpr (!PAIRED) {
        expand_columns(KEY, KEY_COL);
    }
    sync::wait(LOAD + 1);
    sync::wait(signals::kNlActivateDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace

TK_KERNEL() {
    static_assert(TIINY_NCORE == 2 && tiiny::map_inputs == 6 && tiiny::map_outputs == 2);
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const unsigned first = (ctx.coreId * 4 + ctx.tileId) * HEADS;
    prepare_inputs(ctx, first);

    uint16_t decay[HEADS], beta[HEADS];
    const auto scales  = tiiny::vec::read(GATE);
    const auto weights = tiiny::vec::read(BETA);
    for (unsigned i = 0; i < HEADS; ++i) {
        decay[i] = tiiny::vec::lane_bits(scales, first + i);
        beta[i]  = tiiny::vec::lane_bits(weights, first + i);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    tiiny::sync::waitAll<LOAD + 4, 2>();
    issue_heads<0, 1, 2, 3>(decay, beta);
    tiiny::sync::waitAll<tiiny::signals::kVectorReduceBase, HEADS>();

    // Both destinations are disjoint. The VP completions above retire the writes to NEXT.
    tiiny::dma::store(ctx, Slots::NextState, first * STATE_BYTES, NEXT, HEADS * STATE_BYTES, STORE);
    tiiny::dma::store(ctx, Slots::Readout, first * ROW_BYTES, CORE, TILE_ROW_BYTES, STORE + 1);
    tiiny::sync::waitAll<STORE, 2>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
