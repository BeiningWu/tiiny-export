#pragma once
#include <tiiny/xh2/isa/target.h>

// Deferred-norm pipelined first-block schedule for paired Q768 (left_first / right_first).
// Shares stagedKeyDst, StagedVBase, PairedMaskAddr (0x23900), and Distributed Output layout
// directly with subsequent steady blocks (eliminates enterTransposed and boundary tail/first passes).
namespace q384 {

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void runFirstPairedScoresTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    first_block::packQuery<0>();
    first_block::packQuery<1>();
    if constexpr (!q384_layout::Second) {
        if constexpr (Tile == 0) {
            first_block::loadKey(ctx, 0, 204);
            first_block::loadKey(ctx, 1, 205);
            first_block::loadKey(ctx, 2, 206);
            first_block::loadKey(ctx, 3, 207);
        }
        wait(204);
        wait(205);
        wait(206);
        wait(207);
    }
    wait(211);
    wait(212);
    if constexpr (!q384_layout::Second) {
        alignCore(ctx);
        if constexpr (Tile == 0) {
            attention_input::value(ctx);
            if constexpr (!Stream) {
                attention_input::mask<attention_input::PairedMaskAddr>(ctx);
            }
        }
        product::prepareZero<0>(ctx);
        product::prepareZero<1>(ctx);
        prepareQuery<Tile>(ctx);
    }
    product::queryKey<0>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase, 0xc000);
    runQKLoopPaired<Tile, Stream>(ctx);
    finishScores<{
        .tile    = Tile,
        .stream  = Stream,
        .overlap = true,
        .reuse_v = q384_layout::Second,
        .max_dst = q384_layout::StateBase,
    }>(ctx);
}

template<unsigned Tile>
TK_DEVICE_INLINE void exchangeFirstPairedTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    exchange<Tile, 0>(ctx);
    exchange<Tile, 1>(ctx);
    exchange<Tile, 2>(ctx);
    exchange<Tile, 3>(ctx);
    pv::exchange<4, Tile>(ctx);
    online_softmax::invertFirstSum();
    tile_sync::Exchange<{.tile = Tile, .first = 395}>::run(ctx);
    alignCore(ctx);
    exchange<Tile, 5>(ctx);
}

template<unsigned Tile>
TK_DEVICE_INLINE void restoreFirstPairedTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    attention_state::broadcastVec96<210, Tile>(ctx);
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
    if constexpr (Tile < 2) {
        pv_deferred::PersistentVTransfer<0, Tile, !q384_layout::Second>::issue(ctx);
    }
}

template<unsigned Tile>
TK_DEVICE_INLINE void multiplyAndFinishFirstTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    constexpr uint64_t Delta = attention_state::DeltaOBase;
    constexpr uint64_t TempD = attention_state::TempDBase;
    constexpr uint64_t Head  = attention_state::HeadSize;

    transferHead<Tile, true, 0>(ctx);
    product::multiplyValue<0, false, Delta>(ctx);
    transferHead<Tile, true, 1>(ctx);
    wait(7);

    product::multiplyValue<1, false, Delta>(ctx);
    attention_state::localTransposeHead<Delta + 0 * Head, TempD + 0 * Head, 220>();
    transferHead<Tile, true, 2>(ctx);
    attention_state::finishFirstHeadAsync<0>();
    wait(7);

    product::multiplyValue<2, false, Delta>(ctx);
    attention_state::localTransposeHead<Delta + 1 * Head, TempD + 1 * Head, 221>();
    transferHead<Tile, true, 3>(ctx);
    attention_state::finishFirstHeadAsync<1>();
    wait(7);

    alignCore(ctx);
    product::multiplyValue<3, false, Delta>(ctx);
    attention_state::localTransposeHead<Delta + 2 * Head, TempD + 2 * Head, 222>();
    attention_state::finishFirstHeadAsync<2>();
    wait(214);
    prepareQuery<Tile>(ctx);
    wait(7);

    attention_state::localTransposeHead<Delta + 3 * Head, TempD + 3 * Head, 223>();
    attention_state::finishFirstHeadAsync<3>();
    wait(215);
    wait(216);
    wait(217);
}

template<bool Stream>
TK_DEVICE_INLINE void runFirstPaired(Context &ctx) {
    constexpr bool ReuseValue = q384_layout::Second;
    constexpr unsigned base   = q384_layout::Second ? 8 : 1;

    if (prolog(ctx, base, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    switch (ctx.tileId) {
    case 0:
        runFirstPairedScoresTile<0, Stream>(ctx);
        break;
    case 1:
        runFirstPairedScoresTile<1, Stream>(ctx);
        break;
    case 2:
        runFirstPairedScoresTile<2, Stream>(ctx);
        break;
    case 3:
        runFirstPairedScoresTile<3, Stream>(ctx);
        break;
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 1, "cmd_bundle", 0, true, false)) {
        return;
    }
    constexpr GatherConfig gather{
        .scope   = GatherScope::Steady,
        .stream  = true,
        .reuse_v = ReuseValue,
    };
    switch (ctx.tileId) {
    case 0:
        runGatherTile<gather.for_tile(0)>(ctx);
        break;
    case 1:
        runGatherTile<gather.for_tile(1)>(ctx);
        break;
    case 2:
        runGatherTile<gather.for_tile(2)>(ctx);
        break;
    case 3:
        runGatherTile<gather.for_tile(3)>(ctx);
        break;
    }
    if (ctx.hartId % 4 == 0) {
        wait(231);
        wait(232);
        wait(233);
        wait(234);
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 3, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        online_softmax::shiftExpTransposeDeferredFirst();
        alignCore(ctx);
    }
    if constexpr (q384_layout::Second) {
        if (ctx.tileId == 0 && ctx.hartId % 4 == 0) {
            attention_input::key(ctx, 0, 204);
            attention_input::key(ctx, 1, 205);
            attention_input::key(ctx, 2, 206);
            attention_input::key(ctx, 3, 207);
        }
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 4, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        packFirstTwo();
        alignCore(ctx);
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 5, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    switch (ctx.tileId) {
    case 0:
        exchangeFirstPairedTile<0>(ctx);
        break;
    case 1:
        exchangeFirstPairedTile<1>(ctx);
        break;
    case 2:
        exchangeFirstPairedTile<2>(ctx);
        break;
    case 3:
        exchangeFirstPairedTile<3>(ctx);
        break;
    }
    if constexpr (q384_layout::Second) {
        if (ctx.hartId % 4 == 0) {
            wait(204);
            wait(205);
            wait(206);
            wait(207);
        }
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 6, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    switch (ctx.tileId) {
    case 0:
        restoreFirstPairedTile<0>(ctx);
        break;
    case 1:
        restoreFirstPairedTile<1>(ctx);
        break;
    case 2:
        restoreFirstPairedTile<2>(ctx);
        break;
    case 3:
        restoreFirstPairedTile<3>(ctx);
        break;
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 7, "cmd_bundle", 0, true, false)) {
        return;
    }
    switch (ctx.tileId) {
    case 0:
        multiplyAndFinishFirstTile<0>(ctx);
        break;
    case 1:
        multiplyAndFinishFirstTile<1>(ctx);
        break;
    case 2:
        multiplyAndFinishFirstTile<2>(ctx);
        break;
    case 3:
        multiplyAndFinishFirstTile<3>(ctx);
        break;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    epilog(ctx, 0, 0, false);
}

} // namespace q384
