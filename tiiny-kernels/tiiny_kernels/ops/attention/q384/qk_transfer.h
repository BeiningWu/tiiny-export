#pragma once
#include "../weight_transfer.h"

namespace qk {
using tiiny::sync::wait;
using tiiny::attention::WeightTransfer;
using tiiny::cmd::WeightBufferCmd;
constexpr int64_t KeyBase = 0x24000;
constexpr int64_t Stripe  = 512;

// Each tile writes two lanes. Senders 0/1 target tiles 0 and 2, senders 2/3 target 1 and 3.
// A sender outside its destination mask must also request local completion.
template<unsigned Tile, unsigned Bank, unsigned Lane, uint64_t StagedBase>
TK_DEVICE_INLINE void laneFrom(Context &ctx) {
    constexpr unsigned owner  = Lane / 2;
    constexpr unsigned signal = 59 + Bank * 48 + Lane * 3;
    if constexpr (Tile == owner) {
        constexpr unsigned mask    = owner < 2 ? 5 : 10;
        constexpr uint64_t src     = StagedBase + (Lane % 2) * WeightTransfer::SLOT_WORDS;
        constexpr bool local       = !(mask & (1U << Tile));
        constexpr uint64_t control = WeightTransfer::control(src, 0, signal, local);
        tiiny::dma::loadWeight<mask>(ctx, WeightBufferCmd::target(Bank, Lane % 4), control,
                                     WeightTransfer::rows(64), WeightBufferCmd::buffer(src));
    }
    if constexpr (Tile == owner || Tile % 2 == owner / 2) {
        wait(signal);
    }
}

template<unsigned Tile, unsigned Bank, uint64_t StagedBase>
TK_DEVICE_INLINE void loadLanesFrom(Context &ctx) {
    laneFrom<Tile, Bank, 0, StagedBase>(ctx);
    laneFrom<Tile, Bank, 1, StagedBase>(ctx);
    laneFrom<Tile, Bank, 2, StagedBase>(ctx);
    laneFrom<Tile, Bank, 3, StagedBase>(ctx);
    laneFrom<Tile, Bank, 4, StagedBase>(ctx);
    laneFrom<Tile, Bank, 5, StagedBase>(ctx);
    laneFrom<Tile, Bank, 6, StagedBase>(ctx);
    laneFrom<Tile, Bank, 7, StagedBase>(ctx);
}

template<unsigned Tile, unsigned Bank>
TK_DEVICE_INLINE void transfer(Context &ctx, uint64_t src, int64_t inner = 0, int64_t outer = 0) {
    static_assert(Tile < 4 && Bank < 2);
    constexpr uint64_t dst = 0x18000;
    tiiny::dma::stageWeight<{
        .set_source   = true,
        .inner_stride = 2 * Stripe,
        .outer_stride = 4 * Stripe,
    }>(
        ctx, WeightTransfer::stage_control(0, dst, 57), WeightTransfer::staged(128), WeightTransfer::rows(128),
        tiiny::cmd::SmDmaCmd::buffers(0, dst), src, 0, inner, outer);
    wait(57);
    loadLanesFrom<Tile, Bank, dst>(ctx);
}

} // namespace qk
