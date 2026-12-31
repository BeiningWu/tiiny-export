#pragma once
#include "indexed.h"
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::qsa {
// Complete pages precede the append, even if the new token closes its page.
// Read both caches in 128-token stripes while the RVs rank index keys.
// K already has the pairing used by query_pair.
struct PrefixRead {
    static constexpr unsigned STRIPE_ROWS  = 2 * GROUP;
    static constexpr unsigned STRIPE_BYTES = STRIPE_ROWS * WIDTH;
    static constexpr unsigned STRIPES      = SEGMENT / (TILES * STRIPE_ROWS);
    static constexpr unsigned MAX_PAGES    = CAPACITY / SEGMENT - 1;
    static constexpr unsigned RAW_VALUES   = mem::kSmLimitBytes / WORD_BYTES - MAX_PAGES * SEGMENT_WORDS;
    static_assert(SEGMENT == STRIPES * TILES * STRIPE_ROWS);
    static_assert(MAX_PAGES * STRIPES <= 16);
    static_assert(MAX_PAGES * SEGMENT_WORDS <= sm::KEY_WORDS);

    unsigned pages;

    TK_DEVICE_INLINE void issue(Context &ctx) const {
        if (!pages) {
            return;
        }
        using namespace cmd;
        const auto *ports     = ctx.variableMemSpaces;
        const unsigned offset = ctx.coreId * CAPACITY * WIDTH + ctx.tileId * STRIPE_BYTES;
        const auto rows       = gm_rows(pages * STRIPES, TILES * STRIPE_BYTES);
        const auto layout     = linearLayout(pages * SEGMENT_WORDS);
        constexpr auto bytes  = gmExtent(STRIPE_BYTES);
        dma::loadLocal(ctx, ports[KEY_CACHE] + offset, sm::KEYS, layout, rows, done::KEYS, bytes);
        dma::loadLocal(ctx, ports[VALUE_CACHE] + offset, RAW_VALUES, layout, rows, done::VALUES, bytes);
    }

    TK_DEVICE_INLINE void finish(Context &ctx) const {
        if (!pages) {
            return;
        }
        using namespace cmd;
        sync::wait(done::KEYS);
        transpose_keys(sm::KEYS, pages * (SEGMENT / WIDTH));
        sync::wait(done::VALUES);

        // V stays in G32E8 order. Each receiver gathers its 64 channels
        // into the original token positions. One copy covers every old page.
        constexpr unsigned pitch = STRIPE_BYTES / WORD_BYTES;
        const auto shape         = tensor_shape(pages * STRIPES, STRIPE_ROWS, TILE_WORDS, 8);
        const auto input         = tensor_layout(shape, TensorStrides<WIDTH / WORD_BYTES, pitch, Consecutive::Channels>::bits);
        const auto output        = tensor_layout(shape, TensorStrides<TILE_WORDS, pitch, Consecutive::Channels>::bits);
        const auto tile          = ctx.tileId;
        const unsigned dst       = sm::VALUES + tile * STRIPE_ROWS * TILE_WORDS;
        for (unsigned peer = 0; peer < TILES; ++peer) {
            const auto target  = physical_mask(TileMask{1U << peer}, tile, ctx.corePhyId);
            const unsigned src = RAW_VALUES + peer * TILE_WORDS;
            const auto control = Copy::addresses(src, dst) | (tile == peer ? Copy::Local : Copy::Remote) |
                                 (signals::kRowTransferExtra + tile);
            dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), control, output, input, Copy::buffers(src, dst));
        }
        sync::waitAll<signals::kRowTransferExtra, TILES>();
        fence(ctx);
    }
};
} // namespace tiiny::qsa
