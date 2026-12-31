#pragma once
#include "../weight_transfer.h"

// Repack one head of V into six local stripes, then multicast each pair to two WB consumers.
namespace pv {
using tiiny::sync::wait;

using tiiny::attention::WeightTransfer;
using tiiny::cmd::WeightBufferCmd;
#if SPLIT_KV
constexpr unsigned GqaGroup = tiled::GqaGroup;
#else
constexpr unsigned GqaGroup = 1;
#endif

struct TransferConfig {
    unsigned head   = 0;
    unsigned sender = 0;
    bool wide       = false;
    uint64_t base   = 0x18000;
    bool stage      = true;
};

// The persistent right window reads a complete, previously staged head without waiting on new SM copies.
template<TransferConfig Config>
    requires(Config.head < 4 && Config.sender < 2 && (Config.stage || Config.wide))
struct Transfer {
    static constexpr unsigned KvHead  = Config.head / GqaGroup;
    static constexpr unsigned Bank    = Config.head % 2;
    static constexpr unsigned Mask    = Config.sender ? 10 : 5;
    static constexpr unsigned First   = 59 + 48 * Bank + 12 * Config.sender;
    static constexpr unsigned Lane[4] = {0, 2, 1, 3};
    static constexpr unsigned Slot[3] = {0, 2, 1};

    // Each pair occupies 24 KiB. The ordinary schedule reuses pair zero for pair two.
    static constexpr uint64_t base(unsigned pair) {
        return Config.base + (Config.wide ? pair : pair % 2) * 1536;
    }

    static constexpr unsigned ready(unsigned index) {
        return Config.wide ? 200 + index : 57 + index % 2;
    }

    template<unsigned Index>
    static TK_DEVICE_INLINE void stage(Context &ctx) {
        static_assert(Index < 6);
        constexpr uint64_t src = 0x28000 + KvHead * 4096 + Index * 768;
        constexpr uint64_t dst = base(Index / 2) + (Index % 2) * 768;
        // Five full 192-row stripes and one final 64-row stripe cover KV1024.
        constexpr unsigned rows = Index == 5 ? 64 : 192;
        tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src, dst, ready(Index)), WeightTransfer::staged(rows),
                                WeightTransfer::rows(rows), tiiny::cmd::SmDmaCmd::buffers(src, dst));
    }

    template<unsigned Pair, unsigned Part>
    static TK_DEVICE_INLINE void load(Context &ctx) {
        constexpr uint64_t src  = base(Pair) + Part * WeightTransfer::SLOT_WORDS;
        constexpr unsigned done = First + 3 * Lane[Part] + Slot[Pair];
        constexpr unsigned rows = Pair == 2 && Part >= 2 ? 32 : 96;
        tiiny::dma::loadWeight<Mask>(ctx, WeightBufferCmd::target(Bank, Lane[Part]),
                                     WeightTransfer::control(src, Slot[Pair], done), WeightTransfer::rows(rows),
                                     WeightBufferCmd::buffer(src));
        if constexpr (!Config.wide) {
            wait(done);
        }
    }

    template<unsigned Pair>
    static TK_DEVICE_INLINE void consume(Context &ctx) {
        if constexpr (Config.stage) {
            wait(ready(2 * Pair));
            wait(ready(2 * Pair + 1));
        }
        if constexpr (!Config.wide && Pair < 2) {
            stage<2 * Pair + 2>(ctx);
            stage<2 * Pair + 3>(ctx);
        }
        load<Pair, 0>(ctx);
        load<Pair, 1>(ctx);
        load<Pair, 2>(ctx);
        load<Pair, 3>(ctx);
    }

    static TK_DEVICE_INLINE void issue(Context &ctx) {
        if constexpr (Config.stage) {
            stage<0>(ctx);
            stage<1>(ctx);
            if constexpr (Config.wide) {
                stage<2>(ctx);
                stage<3>(ctx);
                stage<4>(ctx);
                stage<5>(ctx);
            }
        }
        consume<0>(ctx);
        consume<1>(ctx);
        consume<2>(ctx);
    }

    template<unsigned Pair>
    static TK_DEVICE_INLINE void waitPair() {
        wait(First + Slot[Pair]);
        wait(First + Slot[Pair] + 6);
        wait(First + Slot[Pair] + 3);
        wait(First + Slot[Pair] + 9);
    }

    static TK_DEVICE_INLINE void finish() {
        waitPair<0>();
        waitPair<1>();
        waitPair<2>();
    }
};

} // namespace pv

namespace pv_deferred {
constexpr uint64_t StagedVBase = 0x1e200;

// Only the first query head of a GQA group stages V in the left window.
// The remaining heads and the right window reuse the same six 768-word stripes.
template<unsigned Head, unsigned Sender, bool Stage>
using PersistentVTransfer = pv::Transfer<{
    .head   = Head,
    .sender = Sender,
    .wide   = true,
    .base   = StagedVBase + (Head / pv::GqaGroup) * 4608,
    .stage  = Stage && Head % pv::GqaGroup == 0,
}>;
} // namespace pv_deferred
