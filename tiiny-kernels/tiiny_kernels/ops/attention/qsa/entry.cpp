#include "indexed.h"

namespace tiiny::qsa {
HDPL_KEYWORD_DEVICE inline void decode(Context &ctx, unsigned length) {
    cmd::LoadCmd<cmd::LinearDma<FLAGS>>::issue(ctx, ctx.variableMemSpaces[INPUT_COUNT], MASK, signals::kInputLoadDone);
    begin_decode<COLUMNS>(ctx);
    sync::wait(signals::kInputLoadDone);
    decode_pages(ctx, length, MASK);
}
} // namespace tiiny::qsa

TK_KERNEL() {
    using namespace tiiny::causal;
    static_assert(TIINY_NUM_INPUTS == INPUT_COUNT + 1 && TIINY_NCORE == 2);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2) {
        ctx.unsupported("QSA requires two ECO2 cores");
        return;
    }
    constexpr unsigned GM = device::GM_MEMSPACE_START;
    const auto old        = readScalarInGm(ctx, GM + OLD_LENGTH, 4, 0, false);
    if (old >= CAPACITY || readScalarInGm(ctx, GM + NEW_LENGTH, 4, 0, false, device::nullopt, 1) != 1) {
        ctx.unsupported("Expected one token and a valid causal prefix");
        return;
    }
    if (ctx.hartId % 4 == 0) {
        append(ctx, old);
    }
    device::barrierForTilesInThisCore(ctx, true);
    if (ctx.hartId % 4 == 0) {
        tiiny::qsa::decode(ctx, old + 1);
    }
    device::barrierForRVsInThisTile(ctx);
}
