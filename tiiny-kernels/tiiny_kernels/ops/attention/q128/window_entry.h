#pragma once
#include <tiiny/xh2/isa/target.h>

// Entry templates for Q128 short-window attention translation units.
namespace q128 {

template<unsigned Tile, bool First>
TK_DEVICE_INLINE void runScores(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    constexpr int64_t key = First ? first_block::Key : qk::KeyBase;
    if constexpr (First) {
        if constexpr (Tile == 0) {
            first_block::loadKey(ctx, 0);
        }
        first_block::packQuery<0>();
        first_block::packQuery<1>();
        for (int64_t head = 0; head < 3; ++head) {
            wait(210);
            alignCore(ctx);
            if constexpr (Tile == 0) {
                first_block::loadKey(ctx, head + 1);
            }
        }
        wait(211);
        wait(212);
        wait(210);
        alignCore(ctx);
    }
    if constexpr (Tile == 0) {
        attention_input::value(ctx);
    }
    wait(210);
    product::prepareZero<0>(ctx);
    qk::transfer<Tile, 0>(ctx, key);
    product::queryKey<0>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase, 0xc000);
    product::prepareZero<1>(ctx);
    for (int64_t head = 0; head < 3; ++head) {
        for (int64_t pair = 0; pair < 2; ++pair) {
            qk::transfer<Tile, 1>(ctx, key + qk::Stripe, pair, head);
            wait(7);
            const auto oddMap = tiiny::cmd::Target::from(ctx).auto_map(false);
            product::queryKey<1>(oddMap, head * 256 + q384_layout::QueryBase, pair * 16 + 0xc008 + head * 4096);
            qk::transfer<Tile, 0>(ctx, key + 2 * qk::Stripe, pair, head);
            wait(7);
            const auto evenMap = tiiny::cmd::Target::from(ctx).auto_map(false);
            product::queryKey<0>(evenMap, pair * 256 + q384_layout::QueryBase + head * 256, pair * 4080 + 0xc010 + head * 4096);
        }
    }
    if constexpr (First) {
        first_block::lastStripe<Tile, 13>(ctx);
        first_block::lastStripe<Tile, 14>(ctx);
        first_block::lastStripe<Tile, 15>(ctx);
    } else {
        finishScores<Tile>(ctx);
    }
}

template<unsigned Tile, bool First>
TK_DEVICE_INLINE void runGather(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    if constexpr (First) {
        startGather<Tile>(ctx);
        wait(226);
        applyMask<227, 0, 1, 2, 3>();
    }
    if constexpr (Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18800, 0x28200);
    }
    wait(227);
    wait(228);
    wait(229);
    wait(230);
    applyMask<231, 0, 1, 2, 3>();
    // Finish the previous pair before reusing the receive buffer.
#if SPLIT_KV
    if constexpr (tiled::GqaGroup == 1u) {
#endif
        for (int64_t pair = 0; pair < 3; ++pair) {
            if constexpr (Tile < 2) {
                wait(218);
                product::gatherValue(ctx, 0x18c00, pair * 4096 + 0x28300);
            }
            tile_sync::releaseValue<Tile>(ctx);
            product::transposeValue<Tile, Tile % 2, false>(pair * product::PairStride + product::NextStripe<Tile % 2>);
            product::transposeValue<Tile, 1 - Tile % 2, false>(pair * product::PairStride + product::NextStripe<1 - Tile % 2>);
            tile_sync::Exchange<{.tile = Tile, .first = 210, .receivers = 2}>::run(ctx);
            if constexpr (Tile < 2) {
                for (int64_t lane = 0; lane < 2; ++lane) {
                    product::gatherValue(ctx, 0x18000 + lane * 1024, lane * 256 + 0x29000 + pair * 4096);
                    wait(218);
                }
                product::gatherValue(ctx, 0x18800, pair * 4096 + 0x29200);
            }
        }
        if constexpr (Tile < 2) {
            wait(218);
            product::gatherValue(ctx, 0x18c00, 0x2b300);
        }
#if SPLIT_KV
    } else {
        if constexpr (Tile < 2) {
            wait(218);
            product::gatherValue(ctx, 0x18c00, 0x28300);
        }
    }
#endif
    wait(231);
    wait(232);
    wait(233);
    wait(234);
    tile_sync::releaseValue<Tile>(ctx);
    alignCore(ctx);
    sendScores<Tile, 0, 1, 2, 3>();
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
}

struct ExchangeStepConfig {
    unsigned tile = 0;
    bool first    = false;
    bool more     = false;
    unsigned sent = 0;

    constexpr ExchangeStepConfig for_tile(unsigned t) const {
        ExchangeStepConfig copy = *this;
        copy.tile               = t;
        return copy;
    }
};

struct WindowConfig {
    unsigned base = 0;
    bool first    = false;
    bool more     = false;
    bool pong     = false;
};

template<ExchangeStepConfig Config>
    requires(Config.tile < 4)
TK_DEVICE_INLINE void runExchange(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    distribute<Config.tile, Config.sent, 0, 1, 2, 3>(ctx);
    if constexpr (Config.more) {
        for (int64_t head = 0; head < 2; ++head) {
            wait(210);
            alignCore(ctx);
            if constexpr (Config.tile == 0) {
                attention_input::key(ctx, head + 2);
            }
        }
    }
    tile_sync::Exchange<{.tile = Config.tile, .first = Config.sent}>::run(ctx);
    if constexpr (!Config.first) {
        if constexpr (Config.more) {
            wait(210);
        }
        alignCore(ctx);
        exchangeState<Config.tile, false, 0, 1, 2, 3>(ctx);
    } else if constexpr (!Config.more) {
        product::prepareZero<0>(ctx);
        multiplyHeads<Config.tile, false>(ctx);
    }
}

template<unsigned Tile, bool First>
TK_DEVICE_INLINE void runHeads(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    if constexpr (!First) {
        exchangeState<Tile, true, 0, 1, 2, 3>(ctx);
        product::prepareZero<0>(ctx);
    }
    multiplyHeads<Tile, !First>(ctx);
}

template<WindowConfig Config>
TK_DEVICE_INLINE void runWindow(Context &ctx) {
    constexpr unsigned base = Config.base;
    constexpr bool First    = Config.first;
    constexpr bool More     = Config.more;
    constexpr bool Pong     = Config.pong;
    using State             = Running<Pong>;

    if (prolog(ctx, base, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        alignCore(ctx);
    }
    switch (ctx.tileId) {
    case 0:
        runScores<0, First>(ctx);
        break;
    case 1:
        runScores<1, First>(ctx);
        break;
    case 2:
        runScores<2, First>(ctx);
        break;
    case 3:
        runScores<3, First>(ctx);
        break;
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (First) {
            wait(7);
            product::queryKey<1>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase + 0x300, 0xf018);
            wait(7);
        } else {
            wait(226);
        }
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 1, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (First) {
            alignCore(ctx);
        } else {
            applyMask<227, 0, 1, 2, 3>();
        }
    }
    switch (ctx.tileId) {
    case 0:
        runGather<0, First>(ctx);
        break;
    case 1:
        runGather<1, First>(ctx);
        break;
    case 2:
        runGather<2, First>(ctx);
        break;
    case 3:
        runGather<3, First>(ctx);
        break;
    }
    if constexpr (!First) {
        if (ctx.hartId % 4 == 0) {
            row_max::issue<0, 0, 210>();
        }
    }
    epilog(ctx, 0, 0, false);

    if constexpr (First) {
        if (prolog(ctx, base + 2, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            initialMax<0>();
            initialMax<1>();
            initialMax<2>();
            initialMax<3>();
            wait(210);
            wait(211);
            wait(212);
            wait(213);
            subtract<0, 1, 2, 3>(first_block::Max);
            convertMatrix<210, 0, 1, 2, 3>();
        }
        epilog(ctx, 0, 0, false);
    } else {
        if (prolog(ctx, base + 2, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            row_max::issue<1, 1, 211>();
            row_max::issue<2, 2, 212>();
            row_max::issue<3, 3, 213>();
            wait(210);
            wait(211);
            wait(212);
            wait(213);
            State::mergeMax();
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 3, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            exponent(ctx, Scratch, Scale, 4);
            rowOp(Mul, State::OldSum, Scale, Scratch);
            convertRows(Scratch, 210);
            subtract<0, 1, 2, 3>(State::NewMax);
            convertMatrix<210, 0, 1, 2, 3>();
        }
        epilog(ctx, 0, 0, false);
    }

    constexpr unsigned reduction = base + (First ? 3 : 4);
    if (prolog(ctx, reduction, "cmd_bundle", 0, true, false)) {
        return;
    }
    if constexpr (More) {
        if (ctx.hartId % 4 == 0) {
            exponent(ctx, 0, 0xc000, 4096);
            alignCore(ctx);
        }
        if (ctx.tileId == 0 && ctx.hartId % 4 == 0) {
            attention_input::key(ctx, 0);
        }
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (!More) {
            exponent(ctx, 0, 0xc000, 4096);
        }
        sumRows<First ? first_block::Total : Sum, More ? 211 : 210, 0, 1, 2, 3>();
        if constexpr (First) {
            invertSum(first_block::Total, More ? 215 : 210);
            if constexpr (!More) {
                normalize<0>();
            }
        } else {
            rowOp(Add, Sum, Scratch, State::NewSum);
            convertRows(State::NewSum, More ? 215 : 210);
            if constexpr (!More) {
                invertSum(State::NewSum, 210);
            }
        }
    }
    epilog(ctx, 0, 0, false);

    constexpr unsigned ready  = More ? (First ? 220 : 223) : 210;
    constexpr unsigned packed = More ? ready + 16 : 210;
    constexpr unsigned sent   = More ? packed + 2 : 210;

    if (prolog(ctx, reduction + 1, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (!First && More) {
            invertSum(State::NewSum, 216);
            rowOp(Mul, State::OldSum, Scratch, PreviousWeight);
            convertRows(PreviousWeight, 217);
            rowOp(Mul, PreviousWeight, Scale, PreviousWeight);
            convertRows(PreviousWeight, 218);
        }
        if constexpr (!First && !More) {
            for (int64_t step = 0; step < 2; ++step) {
                State::factor(step);
            }
        }
        if constexpr (First && !More) {
            normalize<1, 2, 3>();
        } else {
            normalize<0, 1, 2, 3>();
        }
        convertMatrix<More ? (First ? 216 : 219) : 210, 0, 1, 2, 3>();
        if constexpr (First || !More) {
            transpose<ready>();
        }
        if constexpr (First && More) {
            wait(210);
            alignCore(ctx);
        }
        if constexpr (!More) {
            wait(ready);
            if constexpr (First) {
                pack<0, packed>();
            }
        }
    }
    if constexpr (!First && More) {
        epilog(ctx, 0, 0, false);
        if (prolog(ctx, reduction + 2, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            transpose<ready>();
            wait(210);
            alignCore(ctx);
        }
    }
    if constexpr (More) {
        if (ctx.tileId == 0 && ctx.hartId % 4 == 0) {
            attention_input::key(ctx, 1);
        }
        if (ctx.hartId % 4 == 0) {
            wait(ready);
            if constexpr (!First) {
                pack<0, packed>();
                pack<1, packed + 1>();
                wait(packed);
                wait(packed + 1);
            }
        }
    }
    epilog(ctx, 0, 0, false);

    constexpr unsigned exchangeIndex = reduction + (!First && More ? 3 : 2);
    if (prolog(ctx, exchangeIndex, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (First || !More) {
            if constexpr (!First || More) {
                pack<0, packed>();
            }
            pack<1, packed + 1>();
            wait(packed);
            wait(packed + 1);
        }
        alignCore(ctx);
    }
    constexpr ExchangeStepConfig exchangeStep{
        .first = First,
        .more  = More,
        .sent  = sent,
    };
    switch (ctx.tileId) {
    case 0:
        runExchange<exchangeStep.for_tile(0)>(ctx);
        break;
    case 1:
        runExchange<exchangeStep.for_tile(1)>(ctx);
        break;
    case 2:
        runExchange<exchangeStep.for_tile(2)>(ctx);
        break;
    case 3:
        runExchange<exchangeStep.for_tile(3)>(ctx);
        break;
    }
    if constexpr (First && More) {
        if (ctx.hartId % 4 == 0) {
            wait(210);
        }
    }
    if constexpr (First && !More) {
        if (ctx.hartId % 4 == 0) {
            lastHead<false>(ctx);
        }
    }
    if constexpr (!First && More) {
        if (ctx.hartId % 4 == 0) {
            reweight<0>();
        }
    }
    epilog(ctx, 0, 0, false);

    // A single KV block finishes PV in the exchange bundle.
    if constexpr (!First || More) {
        if (prolog(ctx, exchangeIndex + 1, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            if constexpr (First) {
                product::prepareZero<0>(ctx);
            } else {
                if constexpr (!More) {
                    reweight<0>();
                }
                reweight<1>();
                reweight<2>();
                reweight<3>();
                finishOutput<false, 0, 1, 2, 3>();
                alignCore(ctx);
            }
        }
        switch (ctx.tileId) {
        case 0:
            runHeads<0, First>(ctx);
            break;
        case 1:
            runHeads<1, First>(ctx);
            break;
        case 2:
            runHeads<2, First>(ctx);
            break;
        case 3:
            runHeads<3, First>(ctx);
            break;
        }
        if (ctx.hartId % 4 == 0) {
            lastHead<!First>(ctx);
        }
        epilog(ctx, 0, 0, false);
    }

    if constexpr (!First) {
        if (prolog(ctx, exchangeIndex + 2, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            finishOutput<true, 0, 1, 2, 3>();
        }
        epilog(ctx, 0, 0, false);
    }
}

} // namespace q128
