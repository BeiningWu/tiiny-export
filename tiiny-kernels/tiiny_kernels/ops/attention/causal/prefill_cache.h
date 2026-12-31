#pragma once
#include "cache.h"

namespace tiiny::causal {
static_assert(QUERIES == GROUP * TILES && CAPACITY == 2 * SEGMENT);
using ValueRows  = cmd::LocalDma<{.rows = QUERIES, .row_bytes = 2 * TILE_BYTES, .pitch_bytes = FP16_ROW}>;
using ValueGroup = cmd::LocalDma<{.rows = QUERIES, .row_bytes = TILE_BYTES, .pitch_bytes = WIDTH}>;
using ValueTail  = cmd::LocalDma<{.rows = GROUP, .row_bytes = 2 * TILE_BYTES, .pitch_bytes = FP16_ROW}>;

template<unsigned History = CAPACITY>
HDPL_KEYWORD_DEVICE inline void append(Context &ctx, unsigned old) {
    using namespace cmd;
    using V              = VectorCmd;
    constexpr auto LOAD  = signals::kInputLoadDone;
    constexpr auto STORE = signals::kStoreDone;
    constexpr auto PACK  = signals::kPack256CBase;
    const auto *ports    = ctx.variableMemSpaces;
    const auto tid       = ctx.tileId;
    const auto core      = ctx.coreId;
    const auto strip     = tid * TILE_BYTES;
    const auto base      = (core * History + old) * WIDTH;
    const auto src       = core * QUERIES * FP16_ROW;
    const unsigned slot  = History > CAPACITY ? SEGMENT + old % SEGMENT : old;
    const auto keys      = sm::KEYS + slot * TILE_WORDS;
    const auto values    = sm::VALUES + slot * TILE_WORDS;
    // Each tile appends exactly the K rows it will use for QK and the V columns
    // it will use for PV. Leave both packed copies at their final SM offsets.
    LoadCmd<LinearDma<GROUP * FP16_ROW>>::issue(ctx, ports[KEY] + src + tid * GROUP * FP16_ROW, sm::KEY_ROW, LOAD);
    LoadCmd<ValueRows>::issue(ctx, ports[VALUE] + src + 2 * strip, sm::TAIL, LOAD + 1);
    LoadCmd<QueryRows>::issue(ctx, ports[QUERY] + core * PER_CORE * FP16_ROW + 2 * strip, sm::QUERY_ROW, LOAD + 2);
    sync::wait(LOAD);
    vector::issueSplit<0>(V::Pack, V::Packed | V::Sync | V::addresses(sm::KEY_ROW, keys) | PACK, linearLayout(GROUP * WIDTH / WORD_BYTES), linearLayout(GROUP * FP16_ROW / WORD_BYTES), V::buffers(sm::KEY_ROW, keys));
    sync::wait(PACK);
    StoreCmd<LinearDma<GROUP * WIDTH>>::issue(ctx, keys, ports[KEY_CACHE] + base + tid * GROUP * WIDTH, STORE);
    sync::wait(LOAD + 1);
    for (unsigned n = 0; n < QUERIES / GROUP; ++n) {
        pack_value(sm::TAIL + 2 * n * GROUP_WORDS, values + n * GROUP_WORDS);
    }
    StoreCmd<ValueGroup>::issue(ctx, values, ports[VALUE_CACHE] + base + strip, STORE + 1);
    // There is no partial group for a T256 append. Clear the FP16 tail only.
    // Never initialize an uncommitted G32E8 V group beyond the new prefix.
    V::clear_bytes<0>(sm::TAIL, linearLayout(2 * GROUP_WORDS), PACK);
    sync::wait(PACK);
    StoreCmd<ValueTail>::issue(ctx, sm::TAIL, ports[VALUE_TAIL] + core * GROUP * FP16_ROW + 2 * strip, STORE + 2);

    sync::wait(LOAD + 2);
    vector::issueSplit<0>(V::Pack, V::Packed | V::Sync | V::addresses(sm::QUERY_ROW, sm::PACKED_QUERY) | done::QUERY,
                          linearLayout(PER_CORE * 4), linearLayout(PER_CORE * 8), V::buffers(sm::QUERY_ROW, sm::PACKED_QUERY));
    clear_bias(ctx);
    sync::wait(done::QUERY);
    sync::waitAll<STORE, 3>();
    nl::loadTable(ctx);
    sync::wait(signals::kNlTableDone);
    device::barrier::rvWaitForAllCmd(ctx);
}

} // namespace tiiny::causal
