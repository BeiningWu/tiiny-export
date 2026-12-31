#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/core/route_load.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#include <tiiny/xh2/mem/feature_sync.h>
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::te {
// FP16 rows from GM, packed into four-tile 256C G32E8 input in SM.
template<unsigned K, unsigned InputBase, unsigned Scratch, bool DistributeInput = true>
struct PackInput {
    static constexpr unsigned Rows = 256;
    static_assert(K && K % 256 == 0 && K / 2 <= 4096);
    static_assert(!(InputBase % 64 || Scratch % 64) && Scratch + Rows * K / 2 <= mem::kSmLimitBytes);

    // Tile 0 reads contiguous FP16 rows. Each 256-channel group sends 128 bytes to each tile.
    // Two planes keep the width within the 12-bit descriptor.
    static HDPL_KEYWORD_DEVICE void distribute(Context &ctx, uint64_t gm) {
        if (ctx.tileId == 0) {
            constexpr uint64_t groups = Rows * K / 256 / 2;
            constexpr uint64_t stride = 128 / 16;
            constexpr uint64_t shape  = (1ULL << 62) | (groups * stride << 45) | (stride << 28) | (1ULL << 24) | (1ULL << 20) |
                                        ((groups - 1) << 8) | (512 / 16 - 1);
            uint64_t src = 0, chip = (Rows * K * 2ULL - 1) << 36;
            uint64_t control = tiiny::signals::kInputLoadDone | cmd::GmDmaCmd::DestinationSync | cmd::GmDmaCmd::distribute(2);
            tiiny::dma::routeLoad(ctx, gm, Scratch / 16, 15, control, shape, src, chip);
        }
    }

    template<unsigned Count>
    static HDPL_KEYWORD_DEVICE void load(Context &ctx, uint64_t source, unsigned first = 0) {
        static_assert(Count && Count % Rows == 0);
        for (unsigned row = first; row < first + Count; row += Rows) {
            const uint64_t gm = source + row * K * 2;
            if constexpr (DistributeInput) {
                distribute(ctx, gm);
            } else {
                constexpr uint64_t groups = Rows * K / 256 / 2;
                tiiny::dma::loadLocal(ctx, gm + ctx.tileId * 128, Scratch / 16, cmd::linearLayout(Rows * K / 32),
                                      ((groups - 1) << 52) | (8ULL << 32), tiiny::signals::kInputLoadDone,
                                      (127ULL << 36) | (1ULL << 24) | (groups * 8));
            }
            tiiny::sync::wait(tiiny::signals::kInputLoadDone);
            tiiny::feature::pack256C<Rows, K>(ctx, Scratch, InputBase + row * K / 4);
            tiiny::feature::sync(ctx);
        }
    }
};
} // namespace tiiny::te
