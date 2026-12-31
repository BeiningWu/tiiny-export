#pragma once
#include <tiiny/xh2/isa/target.h>

// Entry templates for Q384 steady-state callbacks (and shared QK/gather loops).
namespace q384 {
using tiiny::attention::BlockSlots;

enum class GatherScope { Steady,
                         FirstBlock,
                         Boundary };

template<GatherScope Scope>
struct GatherOps;

template<>
struct GatherOps<GatherScope::Steady> {
    template<unsigned Tile, bool Stream>
    static TK_DEVICE_INLINE void finishMask(Context &ctx) {
        q384::finishMask<Tile, Stream, 0, 1, 2, 3>(ctx);
    }

    template<unsigned Tile, bool Stream>
    static TK_DEVICE_INLINE void finishGather(Context &ctx) {
        q384::finishGather<Tile, Stream>(ctx);
    }
};

template<unsigned Tile, bool Stream, int64_t Key>
TK_DEVICE_INLINE void runQKLoop(Context &ctx) {
    constexpr int64_t query = q384_layout::QueryBase;
    constexpr int64_t score = 0xc000;
    // Four K stripes per head. The second pair starts the next head in bank zero.
    for (int64_t head = 0; head < 3; ++head) {
        for (int64_t pair = 0; pair < 2; ++pair) {
            qk::transfer<Tile, 1>(ctx, Key + qk::Stripe, pair, head);
            wait(7);
            const auto oddMap = tiiny::cmd::Target::from(ctx).auto_map(false);
            product::queryKey<1>(oddMap, head * 768 + query, pair * 16 + score + 8 + head * 12288);
            if constexpr (Stream) {
                if (ctx.variableMemSpaces[BlockSlots::StreamMode] && pair == 0) {
                    if (head == 1) {
                        sendScore<Tile, 0>();
                    }
                    if (head == 2) {
                        sendScore<Tile, 1>();
                    }
                }
            }
            qk::transfer<Tile, 0>(ctx, Key + 2 * qk::Stripe, pair, head);
            wait(7);
            const auto evenMap = tiiny::cmd::Target::from(ctx).auto_map(false);
            product::queryKey<0>(evenMap, pair * 768 + query + head * 768, pair * 12272 + score + 16 + head * 12288);
            if constexpr (Stream) {
                if (pair == 1) {
                    switch (head) {
                    case 0:
                        convertScore<Tile, 0>(ctx);
                        break;
                    case 1:
                        convertScore<Tile, 1>(ctx);
                        break;
                    case 2:
                        convertScore<Tile, 2>(ctx);
                        break;
                    }
                }
            }
        }
    }
}

struct CallbackConfig {
    bool stream;
    bool ping;
};

constexpr CallbackConfig STREAM_PING{.stream = true, .ping = true};
constexpr CallbackConfig STREAM_PONG{.stream = true, .ping = false};
constexpr CallbackConfig FULL_PING{.stream = false, .ping = true};
constexpr CallbackConfig FULL_PONG{.stream = false, .ping = false};

template<ScoreConfig Config>
    requires(Config.tile < 4)
TK_DEVICE_INLINE void runScoresTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    startScores<Config>(ctx);
    if constexpr (q384_layout::Paired && Config.overlap) {
        runQKLoopPaired<Config.tile, Config.stream>(ctx);
    } else {
        runQKLoop<Config.tile, Config.stream, qk::KeyBase>(ctx);
    }
    finishScores<Config>(ctx);
}

struct GatherConfig {
    GatherScope scope = GatherScope::Steady;
    unsigned tile     = 0;
    bool stream       = false;
    bool reuse_v      = false;

    constexpr GatherConfig for_tile(unsigned t) const {
        GatherConfig copy = *this;
        copy.tile         = t;
        return copy;
    }
};

template<GatherConfig Config>
    requires(Config.tile < 4)
TK_DEVICE_INLINE void runGatherTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    GatherOps<Config.scope>::template finishMask<Config.tile, Config.stream>(ctx);
    if constexpr (!Config.reuse_v) {
#if SPLIT_KV
        if constexpr (tiled::GqaGroup == 1u) {
#endif
            for (int64_t pair = 0; pair < 3; ++pair) {
                tile_sync::releaseValue<Config.tile>(ctx);
                product::transposeValue<Config.tile, Config.tile % 2, false>(pair * product::PairStride +
                                                                             product::NextStripe<Config.tile % 2>);
                product::transposeValue<Config.tile, 1 - Config.tile % 2, false>(
                    pair * product::PairStride + product::NextStripe<1 - Config.tile % 2>);
                tile_sync::Exchange<{.tile = Config.tile, .first = 210, .receivers = 2}>::run(ctx);
                if constexpr (Config.tile < 2) {
                    for (int64_t lane = 0; lane < 3; ++lane) {
                        product::gatherValue(ctx, 0x18000 + lane * 1024, lane * 256 + 0x29000 + pair * 4096);
                        wait(218);
                    }
                    product::gatherValue(ctx, 0x18c00, 0x29300 + pair * 4096);
                }
            }
#if SPLIT_KV
        }
#endif
    }
    GatherOps<Config.scope>::template finishGather<Config.tile, Config.stream>(ctx);
}

template<CallbackConfig Config>
TK_DEVICE_INLINE void runCallback(Context &ctx) {
    constexpr bool ReuseValue = q384_layout::Second;
    constexpr ScoreConfig score{
        .stream  = Config.stream,
        .overlap = true,
        .wide    = true,
        .reuse_v = ReuseValue,
    };
    constexpr bool Pipelined = score.pipelined();
    constexpr unsigned base  = Config.ping ? 33 : 14;

    // Keep both loops in the entry function. Outlining changes XH2 loop layout and register allocation.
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
    if constexpr (!Pipelined) {
        if (ctx.hartId % 4 == 0) {
            wait(226);
        }
    }
    epilog(ctx, 0, 0, false);

    if (prolog(ctx, base + 1, "cmd_bundle", 0, true, false)) {
        return;
    }
    if (ctx.hartId % 4 == 0) {
        if constexpr (Pipelined) {
            if (ctx.variableMemSpaces[BlockSlots::StreamMode] == 4) {
                streamMax<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>();
            }
        } else {
            addMask<0, 1, 2, 3>(ctx);
        }
    }
    constexpr GatherConfig gather{
        .scope   = GatherScope::Steady,
        .stream  = Pipelined,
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
        if constexpr (!Pipelined) {
            if (ctx.variableMemSpaces[BlockSlots::StreamMode] == 1) {
                splitMax<0, 1, 2, 3, 4, 5, 6, 7>();
            }
        }
        reduce<Pipelined, 0>(ctx);
    }
    epilog(ctx, 0, 0, false);
    Schedule<Pipelined, score.wide>::template complete<Config.ping>(ctx);
}

} // namespace q384
