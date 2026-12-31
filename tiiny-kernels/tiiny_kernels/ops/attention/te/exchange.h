#include <tiiny/xh2/mem/sm_copy.h>

namespace tiles {
// Keep the original TE helper symbol and the SDK's tracked synchronization.
TK_DEVICE void syncUnit(Context &ctx, uint64_t id) {
    tiiny::sync::waitUnit(ctx, id);
}

TK_DEVICE_INLINE void gather(Context &ctx, unsigned src, unsigned dst) {
    // Each tile contributes 32 FP16 columns. Broadcast 64 rows with a 256-byte output pitch.
    // XH2 SM2SM uses 16-byte address units. Each sender signals all receivers.
    // Xh2SyncBits.h reserves 47..52 for inter-tile broadcasts. 19..22 are barrier signals.
    constexpr unsigned firstSignal = 47;
    using Cmd                      = tiiny::cmd::SmDmaCmd;
    const uint64_t in = src / 16, out = dst / 16 + 4 * ctx.tileId;
    const auto tiles          = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{0xf}, ctx.tileId, ctx.corePhyId);
    const uint64_t route      = Cmd::route(tiles, 1ULL << ctx.chipId);
    const uint64_t control    = Cmd::addresses(in, out) | Cmd::Remote | (firstSignal + ctx.tileId);
    constexpr uint64_t input  = tiiny::cmd::TensorLayout<1, 64, 4, 4>::bits;
    constexpr uint64_t output = tiiny::cmd::TensorLayout<1, 64, 4, 16>::bits;
    ctx.preLaunchDMA();
    tiiny::dma::issueRowCopy(route, control, output, input, Cmd::buffers(in, out));
    for (int i = 0; i < 4; i++) {
        syncUnit(ctx, firstSignal + i);
    }
    barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace tiles
