#pragma once
#include "routing_layout.h"
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/barrier.h>
#endif
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/gm_dma.h>

namespace tiiny::moe::shared {
using sync::wait;
using W      = expert::W4Layout;
using Stripe = PrefillLayout;

// Gate and Up each hold two expanded 64 KiB blocks per tile. Down uses
// four blocks per tile, or two per core when both cores share one row.
struct Layout {
    static constexpr unsigned ROWS = Stripe::STRIPE, STEPS = 2, BLOCKS = 4, VPS = 4;
    static constexpr unsigned MANTISSA_BYTES = W::INPUT_CHANNELS * W::HIDDEN_CHANNELS;
    static constexpr unsigned SLOT_BYTES     = MANTISSA_BYTES / (W::TILES * BLOCKS);
    static constexpr unsigned RECORD_BYTES   = W::MACROS * W::RECORD_BYTES;
    static constexpr unsigned PRODUCT_ROW    = W::PRODUCT_WORDS * expert::SM_WORD;
    static constexpr unsigned SHARD          = PRODUCT_ROW / Stripe::CORES;
    static constexpr unsigned PAIR_WORDS     = W::HIDDEN_ROW_WORDS / Stripe::CORES;
    static constexpr unsigned PARTIAL_WORDS  = PAIR_WORDS * 2;
    static constexpr unsigned SIGMOID_BYTES  = ROWS * sizeof(uint16_t);
    static_assert(STEPS * Stripe::CORES == BLOCKS && SHARD == 64);
    static_assert(Stripe::PROB_OFFSET + W::TILES * ROWS * PRODUCT_ROW == Stripe::SHARED_GATE_OFFSET);

    // SM offsets count 16-byte words. Packed Gate*Up and the Down output
    // occupy the same base on opposite sides of the inter-core barrier.
    static constexpr unsigned WORD    = expert::SM_WORD;
    static constexpr unsigned INPUT   = 256 * expert::KIB / WORD;
    static constexpr unsigned PARTIAL = INPUT + Stripe::PACKED_TILE_BYTES / WORD;
    static constexpr unsigned GATE    = PARTIAL + ROWS * PARTIAL_WORDS;
    static constexpr unsigned UP      = GATE + ROWS * PAIR_WORDS;
    static constexpr unsigned DOWN    = UP + ROWS * PAIR_WORDS;
    static constexpr unsigned ROUTED  = DOWN + Stripe::OUTPUT_TILE_BYTES / WORD;
    static constexpr unsigned SIGMOID = ROUTED + Stripe::OUTPUT_TILE_BYTES / WORD;

    // Retain the eight expanded blocks (612 KiB) across all stripes in a window.
    // Slot and all SM offsets count 16-byte words.
    static constexpr unsigned GATE_WEIGHTS  = SIGMOID + SIGMOID_BYTES / WORD;
    static constexpr unsigned UP_WEIGHTS    = GATE_WEIGHTS + STEPS * expert::Slot;
    static constexpr unsigned DOWN_WEIGHTS  = UP_WEIGHTS + STEPS * expert::Slot;
    static constexpr mem::SmRange REGIONS[] = {
        {INPUT * WORD, Stripe::PACKED_TILE_BYTES},
        {PARTIAL * WORD, ROWS * PARTIAL_WORDS * WORD},
        {GATE * WORD, ROWS * PAIR_WORDS * WORD},
        {UP * WORD, ROWS * PAIR_WORDS * WORD},
        {DOWN * WORD, Stripe::OUTPUT_TILE_BYTES},
        {ROUTED * WORD, Stripe::OUTPUT_TILE_BYTES},
        {SIGMOID * WORD, SIGMOID_BYTES},
        {GATE_WEIGHTS * WORD, STEPS * expert::Slot * WORD},
        {UP_WEIGHTS * WORD, STEPS * expert::Slot * WORD},
        {DOWN_WEIGHTS * WORD, BLOCKS * expert::Slot * WORD},
    };
    static_assert(mem::isValidLayout(REGIONS));
};

// W4 stores two adjacent signed mantissas per byte, low nibble first.
// DMA expands them into the same padded SM layout consumed by W8 staging.
template<unsigned Bits>
struct WeightTable {
    static_assert(Bits == 4 || Bits == 8);
    static constexpr unsigned BLOCK_BYTES  = Layout::SLOT_BYTES * Bits / 8;
    static constexpr unsigned FIELD_OFFSET = Layout::MANTISSA_BYTES * Bits / 8;
    static_assert(BLOCK_BYTES % cmd::GmLine::UNIT == 0);

    template<typename Transfer, unsigned Blocks, typename T_context>
    static TK_DEVICE_INLINE void load(T_context &ctx, uint64_t weights, unsigned first, unsigned base, unsigned done) {
        static_assert(Transfer::Gm == 0 && Transfer::Extent == cmd::gmExtent(Blocks * Layout::SLOT_BYTES));
        const uint64_t address = weights + first * BLOCK_BYTES;
        if constexpr (Bits == 8) {
            cmd::LoadCmd<Transfer>::issue(ctx, address, base, done);
        } else {
            using Load     = cmd::GmDmaCmd;
            uint64_t route = Load::W4, extent = cmd::gmExtent(Blocks * BLOCK_BYTES);
            uint64_t gm = 0, buffer = 0, control = Load::DestinationSync | cmd::SyncCmd::Indicator::pack(done);
            Load::chipMask(1ULL << ctx.chipId, route);
            Load::sourceChip(ctx.chipId, extent);
            Load::sourceTile(ctx.tileId, route);
            Load::targets(cmd::physical_mask(cmd::TileMask{0}, ctx.tileId, ctx.corePhyId).value, route);
            Load::gmLine(cmd::GmLine::from_bytes(cmd::Bytes{address}).value, gm);
            Load::loadDestination(base, control);
            Load::buffer(base, buffer);
            Load::issue(extent, buffer, Transfer::Sm, gm, route, control);
        }
    }
};

template<typename Config>
consteval bool matches_table() {
    using Table = WeightTable<Config::SharedBits>;
    static_assert(Config::SharedMantissaBytes == Table::FIELD_OFFSET);
    static_assert(Config::SharedRecordBytes == W::TILES * Layout::BLOCKS * Layout::RECORD_BYTES);
    return true;
}

template<bool Down, unsigned Bits = 8>
TK_DEVICE inline void load_block(Context &ctx, uint64_t weights, unsigned index, unsigned base) {
    using namespace cmd;
    // Leave room for the inactive ninth K group in each macro's SM ring.
    constexpr unsigned OUTPUTS = Down ? W::MACROS : W::MACROS / 2;
    using Mantissa             = LocalDma<{.row_bytes = Layout::SLOT_BYTES},
                                          {.rows = OUTPUTS, .row_bytes = Layout::SLOT_BYTES / OUTPUTS, .pitch_bytes = expert::Fields * Layout::WORD / OUTPUTS}>;
    WeightTable<Bits>::template load<Mantissa, 1>(ctx, weights, index, base, signals::kWeightStageBase);
    const uint64_t fields = weights + WeightTable<Bits>::FIELD_OFFSET + index * Layout::RECORD_BYTES;
    LoadCmd<LinearDma<Layout::RECORD_BYTES>>::issue(ctx, fields, base + expert::Fields, signals::kParamLoadDone);
    wait(signals::kParamLoadDone);
    wait(signals::kWeightStageBase);
}

template<unsigned Stripes, unsigned Bits = 8>
TK_DEVICE inline void preload(Context &ctx, const uint64_t *weights) {
    // Gate and Up are sharded by core and tile, with the upper K half first.
    const unsigned first = Layout::STEPS * (W::TILES * ctx.coreId + ctx.tileId);
    for (unsigned i = 0; i < Layout::STEPS; ++i) {
        load_block<false, Bits>(ctx, weights[0], first + i, Layout::GATE_WEIGHTS + i * expert::Slot);
        load_block<false, Bits>(ctx, weights[1], first + i, Layout::UP_WEIGHTS + i * expert::Slot);
    }
    // Each core processing a Down stripe reads the same four blocks per tile.
    if (ctx.coreId < Stripes) {
        for (unsigned i = 0; i < Layout::BLOCKS; ++i) {
            load_block<true, Bits>(ctx, weights[2], ctx.tileId * Layout::BLOCKS + i, Layout::DOWN_WEIGHTS + i * expert::Slot);
        }
    }
}
} // namespace tiiny::moe::shared
