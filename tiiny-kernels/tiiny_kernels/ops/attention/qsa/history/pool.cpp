#include "mean.h"

namespace tiiny::qsa_history {
constexpr unsigned GROUP_BYTES  = GROUP * ROW_BYTES;
constexpr unsigned RESULT_BYTES = 2 * ROW_BYTES;
constexpr unsigned RESULT       = GROUPS_PER_TILE * GROUP_BYTES;

HDPL_KEYWORD_DEVICE inline void mean(unsigned src, unsigned dst) {
    mean_rows(src, src + ROW_BYTES, src + 2 * ROW_BYTES, src + 3 * ROW_BYTES, dst);
}

HDPL_KEYWORD_DEVICE inline void decode(Context &ctx, unsigned lane) {
    using namespace cmd;
    const auto *gm          = ctx.variableMemSpaces;
    const unsigned angles   = (RESULT + ROW_BYTES) / WORD;
    constexpr unsigned LOAD = signals::kPipelineLoadBase;
    if (lane == GROUP - 1) {
        LoadCmd<LinearDma<3 * ROW_BYTES>>::issue(ctx, gm[2], 0, LOAD);
        LoadCmd<LinearDma<ROW_BYTES>>::issue(ctx, gm[0], 3 * ROW_BYTES / WORD, LOAD + 1);
        LoadCmd<LinearDma<ROW_BYTES>>::issue(ctx, gm[2] + 3 * ROW_BYTES, angles, LOAD + 2);
        sync::waitAll<LOAD, 3>();
        device::barrier::rvWaitForSyncCmdDone(ctx);
        mean(0, RESULT);
    } else {
        LoadCmd<LinearDma<ROW_BYTES>>::issue(ctx, gm[0], 0, LOAD);
        if (lane == 0) {
            LoadCmd<LinearDma<ROW_BYTES>>::issue(ctx, gm[0] + ROW_BYTES, angles, LOAD + 1);
            sync::wait(LOAD + 1);
            StoreCmd<LinearDma<ROW_BYTES>>::issue(ctx, angles, gm[2] + 3 * ROW_BYTES, signals::kStoreDone);
            sync::wait(signals::kStoreDone);
        }
        sync::wait(LOAD);
        StoreCmd<LinearDma<ROW_BYTES>>::issue(ctx, 0, gm[2] + lane * ROW_BYTES, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
        device::barrier::rvWaitForSyncCmdDone(ctx);
        for (unsigned off = 0; off < RESULT_BYTES; off += 2 * vec::lanes) {
            vec::write(RESULT + off, vec::splat(0.f));
        }
    }
}

HDPL_KEYWORD_DEVICE inline void prefill(Context &ctx, unsigned first) {
    using namespace cmd;
    constexpr unsigned LOAD = signals::kPipelineLoadBase;
    using Keys              = LocalDma<{GROUPS_PER_TILE * GROUP, ROW_BYTES, RESULT_BYTES}>;
    using Angles            = LocalDma<{GROUPS_PER_TILE, ROW_BYTES, GROUP * RESULT_BYTES},
                                       {GROUPS_PER_TILE, ROW_BYTES, RESULT_BYTES}>;
    // Each tile owns eight groups. All RVs widen and add in the original
    // order, each on two independent groups, before RV0 publishes the block.
    const unsigned rv = ctx.hartId % 4;
    if (rv == 0) {
        const auto base = ctx.variableMemSpaces[0] + first * GROUP * RESULT_BYTES;
        LoadCmd<Keys>::issue(ctx, base, 0, LOAD);
        LoadCmd<Angles>::issue(ctx, base + ROW_BYTES, (RESULT + ROW_BYTES) / WORD, LOAD + 1);
        sync::waitAll<LOAD, 2>();
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
    for (unsigned i = rv; i < GROUPS_PER_TILE; i += 4) {
        mean(i * GROUP_BYTES, RESULT + i * RESULT_BYTES);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);
}
} // namespace tiiny::qsa_history

TK_KERNEL() {
    using namespace tiiny;
    using namespace tiiny::qsa_history;
    static_assert(TIINY_NUM_INPUTS == 3);
    const auto old = readScalarInGm(ctx, device::GM_MEMSPACE_START + 1, 4, 0, false);
    if (!supported(ctx, old)) {
        return;
    }
    const unsigned first = (ctx.coreId * 4 + ctx.tileId) * GROUPS_PER_TILE;
    if constexpr (ROWS == 256) {
        prefill(ctx, first);
    }
    if (ctx.hartId % 4 == 0 && (ROWS != 1 || first == 0)) {
        if constexpr (ROWS == 1) {
            decode(ctx, old % GROUP);
            device::barrier::rvWaitForRvvDone(ctx);
        }
        const auto output = ctx.variableMemSpaces[TIINY_OUTPUT_SLOT] + first * RESULT_BYTES;
        cmd::StoreCmd<cmd::LinearDma<GROUPS_PER_TILE * RESULT_BYTES>>::issue(ctx, RESULT / WORD, output, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
    }
    device::barrierForTilesInAllCores(ctx);
}
