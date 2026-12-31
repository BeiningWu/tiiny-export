#include "history.h"

namespace tiiny::qsa_history {
HDPL_KEYWORD_DEVICE inline void publish(Context &ctx, unsigned old) {
    using namespace cmd;
    const auto *gm      = ctx.variableMemSpaces;
    const unsigned tile = ctx.coreId * 4 + ctx.tileId;
    // A real data dependency on the query output orders selection after
    // all index-key writes, including on steps that complete a group.
    constexpr unsigned COUNT       = ROWS == 1 ? 1 : ROWS / 2;
    constexpr unsigned QUERY_BYTES = COUNT * ROW_BYTES;
    using Queries                  = LocalDma<{COUNT, ROW_BYTES, HEADS * ROW_BYTES}>;
    const auto source              = gm[0] + (ctx.coreId * COUNT * HEADS + ctx.tileId) * ROW_BYTES;
    const auto output              = gm[TIINY_OUTPUT_SLOT] + (ctx.tileId * ROWS + ctx.coreId * COUNT) * ROW_BYTES;
    LoadCmd<Queries>::issue(ctx, source, 0, signals::kInputLoadDone);
    if (ROWS != 1 || (tile == 0 && old % GROUP == GROUP - 1)) {
        using Keys            = LinearDma<GROUPS_PER_TILE * ROW_BYTES>;
        const unsigned offset = tile * GROUPS_PER_TILE * ROW_BYTES;
        LoadCmd<Keys>::issue(ctx, gm[1] + offset, QUERY_BYTES / WORD, signals::kParamLoadDone);
        sync::wait(signals::kParamLoadDone);
        StoreCmd<Keys>::issue(ctx, QUERY_BYTES / WORD, gm[3] + (old / GROUP) * ROW_BYTES + offset, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
    }
    sync::wait(signals::kInputLoadDone);
    StoreCmd<LinearDma<QUERY_BYTES>>::issue(ctx, 0, output, signals::kStoreDone);
    sync::wait(signals::kStoreDone);
}
} // namespace tiiny::qsa_history

TK_KERNEL() {
    using namespace tiiny::qsa_history;
    static_assert(TIINY_NUM_INPUTS == 4);
    const auto old = readScalarInGm(ctx, device::GM_MEMSPACE_START + 2, 4, 0, false);
    if (!supported(ctx, old)) {
        return;
    }
    if (ctx.hartId % 4 == 0 && (ROWS != 1 || ctx.coreId == 0)) {
        publish(ctx, old);
    }
    device::barrierForTilesInAllCores(ctx);
}
