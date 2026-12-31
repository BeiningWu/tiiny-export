#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/hdpl.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/sm_copy.h>

namespace tiiny::ffn {
// Each tile owns every fourth row. Down needs every fourth 64-channel group.
template<unsigned Rows, unsigned Stripe, unsigned Shard, unsigned Packed, unsigned Input>
struct GatherProduct {
    using Copy = tiiny::cmd::RowTo256C<Rows, Stripe, Shard>;
    using Cmd  = tiiny::cmd::SmDmaCmd;
    static_assert(Packed % 16 == 0 && Input % 16 == 0);
    static constexpr unsigned Done = signals::kGatherBase;

    static TK_DEVICE void gather(Context &ctx, unsigned col) {
        // Keep dynamic fields in issue order to preserve the scalar instruction schedule.
#pragma unroll
        for (unsigned step = 1; step <= 4; ++step) {
            const unsigned target  = (ctx.tileId + step) & 3U;
            const uint64_t src     = Packed / 16 + target * Copy::GroupUnits;
            const uint64_t dst     = Input / 16 + col / 64 + ctx.tileId * Copy::RowUnits;
            const uint64_t route   = (1ULL << (48 + target * 2 + ctx.corePhyId)) | (1ULL << (56 + ctx.chipId));
            const uint64_t signal  = target == ctx.tileId ? Cmd::Local : Cmd::Remote;
            const uint64_t control = (Done + ctx.tileId) | signal | (src << 12) | Copy::Mode | (dst << 38);
            tiiny::dma::issueRowCopy(route, control, Copy::output, Copy::input, (src << 14) | (dst << 46));
        }
        tiiny::sync::waitAll<Done, 4>();
        barrier::alignCmdInThisCore(ctx);
    }
};
} // namespace tiiny::ffn
