#pragma once
#include <tiiny/xh2/isa/target.h>
// Deferred-norm score schedule:
//  - Left window pipelines K staging into persistent [0x26000..0x27e00) + [0x22a00..0x23900)
//  - Right window reuses staged K directly (zero stageWeight in right steady QK)
//  - Boundary right_tail (Overlap == false) falls back to lastStripe reading fresh K from qk::KeyBase
//  - Steady blocks omit redundant prepareZero<0/1> (WB zero-point slots persist from first_block)
//  - Zero-mask streamed paired blocks send FP16 QK scores directly without an extra saturate SM pass
#include <tiiny/xh2/isa/sm_dma.h>

namespace qk {

constexpr uint64_t stagedKeyDst(unsigned idx) {
    return idx <= 10 ? (tiled::Sm::StagedKey / 16 + (idx - 1) * 768ULL) : (tiled::Sm::StagedKeyTail / 16 + (idx - 11) * 768ULL);
}

template<unsigned Idx, unsigned Sig>
TK_DEVICE_INLINE void stageKey(Context &ctx) {
    static_assert(Idx >= 1 && Idx < 16 && Sig < 512);
    constexpr uint64_t src = qk::KeyBase + Idx * qk::Stripe;
    constexpr uint64_t dst = stagedKeyDst(Idx);
    tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src, dst, Sig), WeightTransfer::staged(128),
                            WeightTransfer::rows(128), tiiny::cmd::SmDmaCmd::buffers(src, dst));
}

} // namespace qk

namespace q384 {
using tiiny::attention::BlockSlots;
using tiiny::sync::wait;

TK_DEVICE_INLINE void alignCore(Context &ctx) {
    device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
}

template<uint64_t DstBase, unsigned... I>
TK_DEVICE_INLINE void streamMaxTo() {
    wait(235);
    wait(236);
    wait(237);
    wait(238);
    (row_max::roundRobin<I, 231, DstBase>(), ...);
}

template<unsigned... I>
TK_DEVICE_INLINE void streamMax() {
    streamMaxTo<3006464 / 16, I...>();
}

template<unsigned... I>
TK_DEVICE_INLINE void splitMax() {
    (row_max::split<I>(), ...);
}

template<unsigned Tile, unsigned Head>
TK_DEVICE_INLINE void sendScore() {
    wait(231 + Head);
    score_dma::streamed<Tile, Head>();
}

template<unsigned Tile, unsigned Head>
TK_DEVICE_INLINE void convertScore(Context &ctx) {
    score_mask::Stripe<Head>::template convert<231>();
    if (!ctx.variableMemSpaces[BlockSlots::StreamMode]) {
        sendScore<Tile, Head>();
    }
}

template<unsigned Tile>
TK_DEVICE_INLINE void prepareQuery(Context &ctx) {
    qk::transfer<Tile, 0>(ctx, qk::KeyBase);
}

template<unsigned Tile, unsigned Index>
TK_DEVICE_INLINE void lastStripe(Context &ctx) {
    constexpr unsigned bank = Index % 2;
    qk::transfer<Tile, bank>(ctx, qk::KeyBase + qk::Stripe * Index);
    wait(7);
    product::queryKey<bank>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase + 0x900,
                            0x15000 + (Index - 12) * 8);
}

struct ScoreConfig {
    unsigned tile    = 0;
    bool stream      = false;
    bool overlap     = false;
    bool wide        = false;
    bool reuse_v     = false;
    uint64_t max_dst = 3006464 / 16;

    constexpr bool pipelined() const {
        return stream || (q384_layout::Paired && overlap);
    }

    constexpr ScoreConfig for_tile(unsigned t) const {
        ScoreConfig copy = *this;
        copy.tile        = t;
        return copy;
    }
};

template<ScoreConfig Config>
    requires(Config.tile < 4)
TK_DEVICE_INLINE void startScores(Context &ctx) {
    if constexpr (Config.tile == 0 && !q384_layout::Second) {
        attention_input::value(ctx);
        if constexpr (q384_layout::Paired && Config.overlap && !Config.stream) {
            attention_input::mask<attention_input::PairedMaskAddr>(ctx);
        }
    }
    if constexpr (!Config.overlap && !q384_layout::Second) {
        wait(210);
    }
    if (!Config.wide || !(ctx.variableMemSpaces[BlockSlots::Flags] & 1)) {
        prepareQuery<Config.tile>(ctx);
    }
    constexpr int64_t query = q384_layout::QueryBase;
    constexpr int64_t score = 0xc000;
    product::queryKey<0>(tiiny::cmd::Target::from(ctx).auto_map(false), query, score);
}

template<unsigned Tile, bool Stream, unsigned Idx>
TK_DEVICE_INLINE void qkStepPaired(Context &ctx) {
    static_assert(Idx >= 1 && Idx < 16);
    constexpr unsigned bank = Idx % 2;
    constexpr unsigned head = Idx / 4;
    constexpr unsigned sub  = Idx % 4;
    constexpr int64_t query = q384_layout::QueryBase + head * 768;
    constexpr int64_t score = 0xc000 + head * 12288 + sub * 8;
    if constexpr (!q384_layout::Second) {
        wait(57 + ((Idx - 1) & 1));
        if constexpr (Idx < 15) {
            qk::stageKey<Idx + 1, 57 + (Idx & 1)>(ctx);
        }
    }
    qk::loadLanesFrom<Tile, bank, qk::stagedKeyDst(Idx)>(ctx);
    wait(7);
    product::queryKey<bank>(tiiny::cmd::Target::from(ctx).auto_map(false), query, score);
    if constexpr (Stream) {
        if constexpr (Idx == 4) {
            score_dma::streamed<Tile, 0>();
        }
        if constexpr (Idx == 8) {
            score_dma::streamed<Tile, 1>();
        }
        if constexpr (Idx == 12) {
            score_dma::streamed<Tile, 2>();
        }
    } else {
        if constexpr (Idx == 4) {
            if constexpr (!q384_layout::Second) {
                wait(226);
            }
            score_mask::Stripe<0>::template addMask<attention_input::PairedMaskAddr>();
            score_mask::Stripe<0>::template convert<227>();
        }
        if constexpr (Idx == 6) {
            wait(227);
            score_mask::Stripe<0>::template addMask<attention_input::PairedMaskAddr>();
            score_mask::Stripe<0>::template convert<231>();
        }
        if constexpr (Idx == 8) {
            score_mask::Stripe<1>::template addMask<attention_input::PairedMaskAddr>();
            score_mask::Stripe<1>::template convert<227>();
            wait(231);
            score_dma::streamed<Tile, 0>();
        }
        if constexpr (Idx == 10) {
            wait(228);
            score_mask::Stripe<1>::template addMask<attention_input::PairedMaskAddr>();
            score_mask::Stripe<1>::template convert<231>();
        }
        if constexpr (Idx == 12) {
            score_mask::Stripe<2>::template addMask<attention_input::PairedMaskAddr>();
            score_mask::Stripe<2>::template convert<227>();
            wait(232);
            score_dma::streamed<Tile, 1>();
        }
        if constexpr (Idx == 14) {
            wait(229);
            score_mask::Stripe<2>::template addMask<attention_input::PairedMaskAddr>();
            score_mask::Stripe<2>::template convert<231>();
        }
    }
}

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void runQKLoopPaired(Context &ctx) {
    if constexpr (!q384_layout::Second) {
        qk::stageKey<1, 57>(ctx);
    }
    qkStepPaired<Tile, Stream, 1>(ctx);
    qkStepPaired<Tile, Stream, 2>(ctx);
    qkStepPaired<Tile, Stream, 3>(ctx);
    qkStepPaired<Tile, Stream, 4>(ctx);
    qkStepPaired<Tile, Stream, 5>(ctx);
    qkStepPaired<Tile, Stream, 6>(ctx);
    qkStepPaired<Tile, Stream, 7>(ctx);
    qkStepPaired<Tile, Stream, 8>(ctx);
    qkStepPaired<Tile, Stream, 9>(ctx);
    qkStepPaired<Tile, Stream, 10>(ctx);
    qkStepPaired<Tile, Stream, 11>(ctx);
    qkStepPaired<Tile, Stream, 12>(ctx);
}

template<ScoreConfig Config>
    requires(Config.tile < 4)
TK_DEVICE_INLINE void finishScores(Context &ctx) {
    constexpr bool Pipelined = Config.pipelined();
    // Overlap is true for steady/paired windows and false for unpipelined boundary blocks.
    if constexpr (q384_layout::Paired && Config.overlap) {
        qkStepPaired<Config.tile, Config.stream, 13>(ctx);
        qkStepPaired<Config.tile, Config.stream, 14>(ctx);
        qkStepPaired<Config.tile, Config.stream, 15>(ctx);
    } else {
        lastStripe<Config.tile, 13>(ctx);
        if constexpr (Config.stream) {
            if (ctx.variableMemSpaces[BlockSlots::StreamMode]) {
                sendScore<Config.tile, 2>();
            }
        }
        lastStripe<Config.tile, 14>(ctx);
        lastStripe<Config.tile, 15>(ctx);
    }
    wait(7);
    if constexpr (q384_layout::Paired && Config.overlap && !Config.stream) {
        score_mask::Stripe<3>::template addMask<attention_input::PairedMaskAddr>();
        score_mask::Stripe<3>::template convert<227>();
        wait(233);
        score_dma::streamed<Config.tile, 2>();
        wait(230);
        score_mask::Stripe<3>::template addMask<attention_input::PairedMaskAddr>();
        score_mask::Stripe<3>::template convert<231>();
        wait(234);
        score_dma::streamed<Config.tile, 3>();
    } else if constexpr (Config.stream) {
        if constexpr (q384_layout::Paired && Config.overlap) {
            score_dma::streamed<Config.tile, 3>();
        } else {
            score_mask::Stripe<3>::convert<231>();
            sendScore<Config.tile, 3>();
        }
    }
    if constexpr (Pipelined) {
        if (ctx.variableMemSpaces[BlockSlots::StreamMode] == 2) {
            streamMaxTo<Config.max_dst, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>();
        }
    }
    if constexpr (Config.overlap && !q384_layout::Second) {
        wait(210);
    }
    if constexpr (!(Config.reuse_v && Pipelined)) {
        alignCore(ctx);
    }
    if constexpr (!Config.reuse_v) {
        product::transposeValue<Config.tile, Config.tile % 2, true>();
        product::transposeValue<Config.tile, 1 - Config.tile % 2, true>();
    }
    if constexpr (Pipelined) {
        if (ctx.variableMemSpaces[BlockSlots::StreamMode] == 3) {
            streamMaxTo<Config.max_dst, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>();
        }
    } else if constexpr (Config.tile == 0) {
        attention_input::mask(ctx);
    }
    if constexpr (Config.reuse_v) {
        return;
    }
    tile_sync::Exchange<{.tile = Config.tile, .first = 210, .receivers = 2}>::run(ctx);
    if constexpr (Config.tile < 2) {
        product::gatherValue(ctx, 0x18000, 0x28000);
        wait(218);
        product::gatherValue(ctx, 0x18400, 0x28100);
    }
}

template<unsigned... I>
TK_DEVICE_INLINE void addMask(Context &ctx) {
    (score_mask::Stripe<I>::add(ctx), ...);
}

template<unsigned Tile, bool Stream, unsigned... I>
TK_DEVICE_INLINE void finishMask(Context &ctx) {
    if constexpr (!q384_layout::Second && Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18800, 0x28200);
    }
    if constexpr (!Stream) {
        (score_mask::Stripe<I>::first(ctx), ...);
    }
    if constexpr (!q384_layout::Second && Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18c00, 0x28300);
    }
    if constexpr (!Stream) {
        (score_mask::Stripe<I>::waitFirst(ctx), ...);
        addMask<I...>(ctx);
        (score_mask::Stripe<I>::template convert<231>(), ...);
    }
}

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void finishGather(Context &ctx) {
    if constexpr (!Stream) {
        wait(231);
        wait(232);
        wait(233);
        wait(234);
    }
    if constexpr (!q384_layout::Second) {
        tile_sync::releaseValue<Tile>(ctx);
    }
    if constexpr (!(q384_layout::Second && Stream)) {
        alignCore(ctx);
    }
    if constexpr (Stream) {
        tile_sync::Exchange<{.tile = Tile, .first = 210, .deferred = true, .ready = 235}>::run(ctx);
    } else {
        if (!ctx.variableMemSpaces[BlockSlots::StreamMode]) {
            score_dma::round<Tile, 0, 12, 210>();
        } else {
            score_dma::round<Tile, 0, 8, 235>();
            score_dma::round<Tile, 8, 4, 210>();
            wait(235);
            wait(236);
            wait(237);
            wait(238);
            if (ctx.variableMemSpaces[BlockSlots::StreamMode] >= 2) {
                splitMax<0, 1, 2, 3, 4, 5, 6, 7>();
            }
        }
        tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
    }
}

template<bool Stream, unsigned I>
TK_DEVICE_INLINE void reduce(Context &ctx) {
    if (ctx.variableMemSpaces[BlockSlots::StreamMode] == unsigned(Stream)) {
        row_max::roundRobin<I>();
    }
}

template<bool Stream, unsigned I>
TK_DEVICE_INLINE void waitMax(Context &ctx) {
    if (!Stream || ctx.variableMemSpaces[BlockSlots::StreamMode] == 1) {
        wait(210 + I);
    } else {
        wait(231 + I);
    }
}

} // namespace q384
