#pragma once
#include "cache.h"
#include "softmax.h"

namespace tiiny::causal {
static_assert(QUERIES == 1);
using HalfStripe = cmd::LinearDma<2 * TILE_BYTES>;
using ValueGroup = cmd::LocalDma<{.rows = GROUP, .row_bytes = TILE_BYTES, .pitch_bytes = WIDTH}>;

HDPL_KEYWORD_DEVICE inline void append(Context &ctx, unsigned old, unsigned token = 0) {
    using namespace cmd;
    using V                    = VectorCmd;
    constexpr unsigned LOAD    = signals::kInputLoadDone;
    constexpr unsigned PACK    = signals::kPack256CBase;
    constexpr unsigned STORE   = signals::kStoreDone;
    const auto *ports          = ctx.variableMemSpaces;
    const unsigned row         = old % GROUP;
    const unsigned stripe      = ctx.tileId * TILE_BYTES;
    const unsigned src         = (2 * token + ctx.coreId) * FP16_ROW + 2 * stripe;
    const unsigned offset      = ctx.coreId * CAPACITY * WIDTH + stripe;
    const uint64_t tail        = ports[VALUE_TAIL] + ctx.coreId * GROUP * FP16_ROW + 2 * stripe;
    const unsigned local_group = sm::VALUES + value_group(old) * TILE_WORDS;

    // K is packed over channels. Each tile reads its 64 channels directly from GM.
    V::clear_bytes<1>(sm::TAIL, VectorLayout<1, GROUP, 8, 8>::bits, PACK + 1);
    LoadCmd<HalfStripe>::issue(ctx, ports[KEY] + src, sm::KEY_ROW, LOAD);
    sync::wait(LOAD);
    vector::issueSplit<0>(V::Pack, V::Packed | V::Sync | V::addresses(sm::KEY_ROW, sm::PACKED_KEY) | PACK,
                          VectorLayout<1, 1, 4, 4>::bits, VectorLayout<1, 1, 8, 8>::bits,
                          V::buffers(sm::KEY_ROW, sm::PACKED_KEY));

    // V is packed over time. Rebuild only the active 64-row group with zero suffix,
    // retaining the other FP16 tail entries verbatim for the caller.
    sync::wait(PACK + 1);
    if (row) {
        constexpr auto prior = gmExtent(2 * TILE_BYTES);
        const auto layout    = VectorLayout<1, 1, 8, 8, 0, Consecutive::Channels, 12>::with_width(row);
        dma::loadLocal(ctx, tail, sm::TAIL, layout, gm_rows(row, FP16_ROW), LOAD + 1, prior);
        sync::wait(LOAD + 1);
    }
    const unsigned current = sm::TAIL + row * 2 * TILE_WORDS;
    LoadCmd<HalfStripe>::issue(ctx, ports[VALUE] + src, current, LOAD);
    sync::wait(PACK);
    StoreCmd<LinearDma<TILE_BYTES>>::issue(ctx, sm::PACKED_KEY, ports[KEY_CACHE] + offset + old * WIDTH, STORE);
    sync::wait(LOAD);
    StoreCmd<HalfStripe>::issue(ctx, current, tail + row * FP16_ROW, STORE + 1);
    pack_value(sm::TAIL, local_group);
    StoreCmd<ValueGroup>::issue(ctx, local_group, ports[VALUE_CACHE] + offset + value_group(old) * WIDTH, STORE + 2);
    if constexpr (PAGE_BATCH == 1) {
        LoadCmd<QueryRows>::issue(ctx, ports[QUERY] + (2 * token + ctx.coreId) * HEADS * FP16_ROW + 2 * stripe, sm::QUERY_ROW, LOAD);
    }
    sync::waitAll<STORE, 3>();
    if constexpr (PAGE_BATCH == 1) {
        sync::wait(LOAD);
    }
    device::barrier::rvWaitForAllCmd(ctx);
}

template<unsigned Columns = WIDTH, unsigned Batch = 1>
TK_DEVICE_INLINE void begin_decode(Context &ctx) {
    using namespace cmd;
    using V = VectorCmd;
    nl::loadTable(ctx);
    vector::issueSplit<0>(V::Pack, V::Packed | V::Sync | V::addresses(sm::QUERY_ROW, sm::PACKED_QUERY) | done::QUERY,
                          VectorLayout<1, HEADS * Batch, 4, 4>::bits, VectorLayout<1, HEADS * Batch, 8, 8>::bits,
                          V::buffers(sm::QUERY_ROW, sm::PACKED_QUERY));
    clear_bias<Columns>(ctx);
    sync::wait(done::QUERY);
    sync::wait(signals::kNlTableDone);
}
} // namespace tiiny::causal
