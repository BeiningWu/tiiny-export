#pragma once
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/mem/weight_dma.h>

namespace tiiny::te {
// After expansion in SM, W4 and W8 share four WB macros per tile. Each macro
// uses three mantissa bands followed by a bias, exponent and scale record.
// The source can place a whole macro contiguously or interleave bands in groups
// of two or four macros. All offsets count 16-byte words.
struct WeightPanel {
    enum class Order { Contiguous,
                       Interleaved2,
                       Interleaved4 };
    static constexpr unsigned MACROS       = 4;
    static constexpr unsigned MACRO_WORDS  = cmd::WbLayout::BIAS.value;
    static constexpr unsigned BAND_WORDS   = MACRO_WORDS / 3;
    static constexpr unsigned RECORD_WORDS = cmd::WbLayout::SCALE.value - MACRO_WORDS + 9 * 4;
    static constexpr unsigned PAGE_WORDS   = MACROS * MACRO_WORDS;

    template<unsigned Done>
    static TK_DEVICE_INLINE void records(Context &ctx, unsigned bank, cmd::SmWord base) {
        using WB = cmd::WeightBufferCmd;
        // Local constexpr objects keep HDPL from materializing global WB addresses.
        constexpr auto BIAS = cmd::WbLayout::BIAS;
#pragma unroll
        for (unsigned i = 0; i < MACROS; ++i) {
            const cmd::SmWord src{base.value + RECORD_WORDS * i};
            dma::loadWeight<0>(ctx, WB::target(bank, i), WB::control(src, BIAS, Done + i),
                               cmd::linearLayout(RECORD_WORDS), WB::buffer(src));
        }
    }

    // Drain the first macro before issuing the last. All eight signals are
    // consumed on return, leaving the selected WB bank ready for TE.
    template<Order Layout, unsigned Done = signals::kPanelStageBase>
    static TK_DEVICE_INLINE void stage(Context &ctx, unsigned bank, cmd::SmWord weights, cmd::SmWord fields) {
        using WB              = cmd::WeightBufferCmd;
        constexpr auto WEIGHT = cmd::WbLayout::WEIGHT;
        static_assert(Done + 2 * MACROS <= signals::kIndicatorCount);
        constexpr unsigned RING   = Layout == Order::Contiguous     ? MACRO_WORDS
                                    : Layout == Order::Interleaved2 ? PAGE_WORDS / 2
                                                                    : PAGE_WORDS;
        constexpr unsigned STRIDE = Layout == Order::Contiguous ? MACRO_WORDS : BAND_WORDS;
        constexpr uint64_t SHAPE  = cmd::TensorLayout<1, 3, BAND_WORDS, 2 * RING / 3>::bits;
#pragma unroll
        for (unsigned i = 0; i < MACROS; ++i) {
            if (i == MACROS - 1) {
                sync::wait(Done);
            }
            const unsigned offset = (Layout == Order::Interleaved2 && i >= 2) ? 4 * BAND_WORDS : 0;
            const cmd::SmWord src{weights.value + i * STRIDE + offset};
            dma::loadWeight<0>(ctx, WB::target(bank, i), WB::control(src, WEIGHT, Done + i),
                               SHAPE, WB::buffer(src, RING));
        }
        records<Done + MACROS>(ctx, bank, fields);
        sync::waitAll<Done + 1, 2 * MACROS - 1>();
    }
};
} // namespace tiiny::te
