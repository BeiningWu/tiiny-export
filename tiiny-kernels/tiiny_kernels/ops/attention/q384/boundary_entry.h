#pragma once
#include <tiiny/xh2/isa/target.h>

// Entry templates for Q384 first, prefetch, and tail boundary blocks.
namespace q384 {

template<>
struct GatherOps<GatherScope::FirstBlock> {
    template<unsigned Tile, bool Stream>
    static TK_DEVICE_INLINE void finishMask(Context &ctx) {
        first_block::finishMask<Tile, Stream, 0, 1, 2, 3>(ctx);
    }

    template<unsigned Tile, bool Stream>
    static TK_DEVICE_INLINE void finishGather(Context &ctx) {
        first_block::finishGather<Tile, Stream>(ctx);
    }
};

template<>
struct GatherOps<GatherScope::Boundary> {
    template<unsigned Tile, bool Stream>
    static TK_DEVICE_INLINE void finishMask(Context &ctx) {
        boundary::finishMask<Tile, Stream, 0, 1, 2, 3>(ctx);
    }

    template<unsigned Tile, bool Stream>
    static TK_DEVICE_INLINE void finishGather(Context &ctx) {
        boundary::finishGather<Tile, Stream>(ctx);
    }
};

template<unsigned Tile>
TK_DEVICE_INLINE void runFirstScoresTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    constexpr int64_t query = q384_layout::QueryBase, score = 0xc000, key = first_block::Key;
    if constexpr (Tile == 0 && !q384_layout::Second) {
        first_block::loadKey(ctx, 0);
    }
    first_block::packQuery<0>();
    first_block::packQuery<1>();
    if constexpr (!q384_layout::Second) {
        for (int64_t head = 0; head < 3; ++head) {
            wait(210);
            alignCore(ctx);
            if constexpr (Tile == 0) {
                first_block::loadKey(ctx, head + 1);
            }
        }
    }
    wait(211);
    wait(212);
    if constexpr (!q384_layout::Second) {
        wait(210);
    }
    alignCore(ctx);
    if constexpr (Tile == 0 && !q384_layout::Second) {
        attention_input::value(ctx);
    }
    if constexpr (!q384_layout::Second) {
        wait(210);
    }
    product::prepareZero<0>(ctx);
    qk::transfer<Tile, 0>(ctx, key);
    product::queryKey<0>(tiiny::cmd::Target::from(ctx).auto_map(false), query, score);
    product::prepareZero<1>(ctx);
    runQKLoop<Tile, false, key>(ctx);
    first_block::lastStripe<Tile, 13>(ctx);
    first_block::lastStripe<Tile, 14>(ctx);
    first_block::lastStripe<Tile, 15>(ctx);
}

template<unsigned Tile, bool First>
TK_DEVICE_INLINE void runTailExchangeTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    for (int64_t pair = 0; pair < 2; ++pair) {
        for (int64_t bank = 0; bank < 2; ++bank) {
            const int64_t src  = bank * 8192 + 8192 + pair * 16384;
            const int64_t fp16 = bank * -8192 + 0x1a000;
            boundary::transpose(src, fp16);
            const int64_t hmfp8 = bank * -4096 + 0x1d000;
            boundary::packHalf<0>(bank * -8192 + 0x1a000, hmfp8);
            boundary::packHalf<1>(bank * -8192 + 0x1b000, bank * -4096 + 0x1d800);
            wait(210);
            wait(211);
            boundary::sendSlice<Tile, false>(ctx, bank, pair);
        }
    }
    boundary::transpose(5 * 8192, 0x1a000);
    boundary::packSlice(0x1a000, 0x1d000);
    for (int64_t bank = 0; bank < 2; ++bank) {
        boundary::sendSlice<Tile, true>(ctx, bank, 2);
    }
    if constexpr (First) {
        product::prepareZero<0>(ctx);
        first_block::multiply<Tile>(ctx);
    } else {
        alignCore(ctx);
        boundary::exchangeState<Tile, false>(ctx);
    }
}

template<bool Single>
TK_DEVICE_INLINE void runFirst(Context &ctx) {
    constexpr bool Stream = false, First = true;
    constexpr unsigned base   = Single ? 8 : 1;
    constexpr unsigned signal = Single ? 210 : 211;
    constexpr unsigned done   = Single ? 210 : 215;
    if (prolog(ctx, base, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    switch (ctx.tileId) {
    case 0:
        runFirstScoresTile<0>(ctx);
        break;
    case 1:
        runFirstScoresTile<1>(ctx);
        break;
    case 2:
        runFirstScoresTile<2>(ctx);
        break;
    case 3:
        runFirstScoresTile<3>(ctx);
        break;
    }
    if (ctx.hartId % 4 == 0) {
        wait(7);
        product::queryKey<1>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase + 0x900, 0x15018);
        wait(7);
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 1, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    constexpr GatherConfig gather{
        .scope   = GatherScope::FirstBlock,
        .stream  = Stream,
        .reuse_v = q384_layout::Second,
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
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 2, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        for (int64_t group = 0; group < 2; ++group) {
            first_block::maxima<false, 0, 1, 2, 3>(group);
        }
        first_block::maxima<true, 0, 1, 2, 3>(2);
        boundary::matrixPass<false, 0, 1, 2, 3>(first_block::Max);
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 3, "cmd_bundle", 0, true, false)) {
        return;
    }
    if constexpr (!Single) {
        if (ctx.hartId % 4 == 0) {
            boundary::exponent(ctx);
            alignCore(ctx);
        }
        if (ctx.tileId == 0 && ctx.hartId % 4 == 0) {
            attention_input::key(ctx, 0);
        }
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (Single) {
            boundary::exponent(ctx);
        }
        for (int64_t group = 0; group < 2; ++group) {
            boundary::sumRows<false, first_block::Total, signal, 0, 1, 2, 3>(group);
        }
        boundary::sumRows<true, first_block::Total, signal, 0, 1, 2, 3>(2);
        boundary::invertSum<done, first_block::Total>();
        if constexpr (Single) {
            boundary::normalize<0>();
        }
    }
    epilog(ctx, 0, 0, false);

    if constexpr (Single) {
        if (prolog(ctx, base + 4, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            boundary::normalize<1, 2, 3>();
            boundary::convert<210, 0, 1, 2, 3>();
            boundary::transpose(0, 0x18000);
            boundary::packSlice(0x18000, 0x1c000);
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 5, "cmd_bundle", 0, true, false)) {
            return;
        }
        switch (ctx.tileId) {
        case 0:
            runTailExchangeTile<0, First>(ctx);
            break;
        case 1:
            runTailExchangeTile<1, First>(ctx);
            break;
        case 2:
            runTailExchangeTile<2, First>(ctx);
            break;
        case 3:
            runTailExchangeTile<3, First>(ctx);
            break;
        }
        if (ctx.hartId % 4 == 0) {
            first_block::finish(ctx);
        }
        epilog(ctx, 0, 0, false);
    } else {
        using Pipeline = boundary::Prefetch<true>;
        if (prolog(ctx, base + 4, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            boundary::normalize<0, 1, 2, 3>();
            boundary::convert<216, 0, 1, 2, 3>();
            Pipeline::transpose<0>();
            Pipeline::pack<0>();
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 5, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            Pipeline::transpose<1>();
            wait(210);
            alignCore(ctx);
        }
        Pipeline::dispatch(ctx);
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 6, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            product::prepareZero<0>(ctx);
        }
        switch (ctx.tileId) {
        case 0:
            if (ctx.hartId % 4 == 0) {
                first_block::multiply<0>(ctx);
            }
            break;
        case 1:
            if (ctx.hartId % 4 == 0) {
                first_block::multiply<1>(ctx);
            }
            break;
        case 2:
            if (ctx.hartId % 4 == 0) {
                first_block::multiply<2>(ctx);
            }
            break;
        case 3:
            if (ctx.hartId % 4 == 0) {
                first_block::multiply<3>(ctx);
            }
            break;
        }
        if (ctx.hartId % 4 == 0) {
            first_block::finish(ctx);
        }
        epilog(ctx, 0, 0, false);
    }
}

template<bool Pong, bool Tail>
TK_DEVICE_INLINE void runContinuation(Context &ctx) {
    constexpr bool Stream = false;
    constexpr ScoreConfig score{};
    constexpr bool ReuseValue = false, First = false;
    constexpr unsigned base = (Pong ? 14 : 33) + (Tail ? 10 : 0);

    if (prolog(ctx, base, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    switch (ctx.tileId) {
    case 0:
        runScoresTile<score.for_tile(0)>(ctx);
        break;
    case 1:
        runScoresTile<score.for_tile(1)>(ctx);
        break;
    case 2:
        runScoresTile<score.for_tile(2)>(ctx);
        break;
    case 3:
        runScoresTile<score.for_tile(3)>(ctx);
        break;
    }
    if (ctx.hartId % 4 == 0) {
        wait(226);
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 1, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        boundary::mask<0, 1, 2, 3>();
    }
    constexpr GatherConfig gather{
        .scope   = GatherScope::Boundary,
        .stream  = Stream,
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
        row_max::roundRobin<0>();
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 2, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        boundary::maxima<1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>();
        online_softmax::Window<!Pong>::updateMax();
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 3, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        boundary::shift<Pong>(ctx);
    }
    epilog(ctx, 0, 0, false);

    if constexpr (Tail) {
        if (prolog(ctx, base + 4, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            boundary::exponent(ctx);
            for (int64_t group = 0; group < 2; ++group) {
                boundary::sumRows<false, online_softmax::Sum, 210, 0, 1, 2, 3>(group);
            }
            boundary::sumRows<true, online_softmax::Sum, 210, 0, 1, 2, 3>(2);
            boundary::reciprocal<Pong>();
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 5, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            for (int64_t step = 0; step < 2; ++step) {
                boundary::factor<Pong>(step);
            }
            boundary::matrixPass<true, 0, 1, 2, 3>(online_softmax::Scratch);
            boundary::transpose(0, 0x18000);
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 6, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            boundary::packSlice(0x18000, 0x1c000);
        }
        switch (ctx.tileId) {
        case 0:
            runTailExchangeTile<0, First>(ctx);
            break;
        case 1:
            runTailExchangeTile<1, First>(ctx);
            break;
        case 2:
            runTailExchangeTile<2, First>(ctx);
            break;
        case 3:
            runTailExchangeTile<3, First>(ctx);
            break;
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 7, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            attention_state::rescale();
            alignCore(ctx);
        }
        switch (ctx.tileId) {
        case 0:
            if (ctx.hartId % 4 == 0) {
                boundary::multiply<0>(ctx);
            }
            break;
        case 1:
            if (ctx.hartId % 4 == 0) {
                boundary::multiply<1>(ctx);
            }
            break;
        case 2:
            if (ctx.hartId % 4 == 0) {
                boundary::multiply<2>(ctx);
            }
            break;
        case 3:
            if (ctx.hartId % 4 == 0) {
                boundary::multiply<3>(ctx);
            }
            break;
        }
        if (ctx.hartId % 4 == 0) {
            wait(7);
            product::probabilityValue<3>(ctx);
            wait(7);
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 8, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            attention_state::convert<0, true>();
            attention_state::convert<1, true>();
            attention_state::convert<2, true>();
            attention_state::convert<3, true>();
            wait(210);
            wait(211);
            wait(212);
            wait(213);
        }
        epilog(ctx, 0, 0, false);
    } else {
        using namespace online_softmax;
        using State    = Window<!Pong>;
        using Pipeline = boundary::Prefetch<false>;
        if (prolog(ctx, base + 4, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            boundary::exponent(ctx);
            alignCore(ctx);
        }
        if (ctx.tileId == 0 && ctx.hartId % 4 == 0) {
            attention_input::key(ctx, 0);
        }
        if (ctx.hartId % 4 == 0) {
            for (int64_t group = 0; group < 2; ++group) {
                boundary::sumRows<false, Sum, 211, 0, 1, 2, 3>(group);
            }
            boundary::sumRows<true, Sum, 211, 0, 1, 2, 3>(2);
            binary<0>(Add, Sum, Scratch, State::NewSum);
            saturate<0>(State::NewSum, 215);
            wait(215);
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 5, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            boundary::invertSum<216, State::NewSum>();
            binary<0>(Mul, State::OldSum, Scratch, PreviousWeight);
            saturate<0>(PreviousWeight, 217);
            wait(217);
            binary<0>(Mul, PreviousWeight, Scale, PreviousWeight);
            saturate<0>(PreviousWeight, 218);
            wait(218);
            boundary::normalize<0, 1, 2, 3>();
            boundary::convert<219, 0, 1, 2, 3>();
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 6, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            Pipeline::transpose<0>();
            Pipeline::pack<0>();
            Pipeline::transpose<1>();
            wait(210);
            alignCore(ctx);
        }
        if (ctx.tileId == 0 && ctx.hartId % 4 == 0) {
            attention_input::key(ctx, 1);
        }
        if (ctx.hartId % 4 == 0) {
            Pipeline::pack<1>();
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 7, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            alignCore(ctx);
        }
        Pipeline::dispatch(ctx);
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 8, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            alignCore(ctx);
        }
        Schedule<false, false>::dispatch<Phase::Restore>(ctx);
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 9, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            product::prepareZero<0>(ctx);
        }
        Schedule<false, false>::dispatch<Phase::Multiply>(ctx);
        if (ctx.hartId % 4 == 0) {
            finish<false>(ctx);
        }
        epilog(ctx, 0, 0, false);
    }
}

} // namespace q384
