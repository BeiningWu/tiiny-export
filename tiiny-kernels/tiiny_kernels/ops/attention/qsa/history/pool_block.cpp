#include "mean.h"

namespace tiiny::qsa_history {
static_assert(ROWS == 2 || ROWS == GROUP || ROWS == 2 * GROUP);

constexpr unsigned RECORD     = 2 * ROW_BYTES;
constexpr unsigned INPUT      = GROUP * ROW_BYTES;
constexpr unsigned RESULT     = INPUT + ROWS * RECORD;
constexpr unsigned RESULTS    = ROWS < GROUP ? 1 : ROWS / GROUP;
constexpr unsigned TAIL_BYTES = GROUP * ROW_BYTES;

HDPL_KEYWORD_DEVICE inline void copy_row(unsigned src, unsigned dst) {
    for (unsigned offset = 0; offset < ROW_BYTES; offset += 2 * vec::lanes) {
        vec::write(dst + offset, vec::read(src + offset));
    }
}

// Positions 0..lane-1 come from the old tail. New records include their own RoPE angles.
HDPL_KEYWORD_DEVICE inline void pool_block(Context &ctx, unsigned lane) {
    using namespace cmd;
    const auto *gm = ctx.variableMemSpaces;
    LoadCmd<LinearDma<ROWS * RECORD>>::issue(ctx, gm[0], INPUT / WORD, signals::kInputLoadDone);
    // With two input rows even an empty prefix leaves some physical tail
    // slots untouched. Keep their old bytes, matching two single-token calls.
    if (lane || ROWS < GROUP) {
        LoadCmd<LinearDma<TAIL_BYTES>>::issue(ctx, gm[2], 0, signals::kParamLoadDone);
        sync::wait(signals::kParamLoadDone);
    }
    sync::wait(signals::kInputLoadDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    const auto key = [lane](unsigned i) {
        return i < lane ? i * ROW_BYTES : INPUT + (i - lane) * RECORD;
    };
    for (unsigned i = 0; i < ROWS; i += GROUP) {
        const unsigned dst = RESULT + i / GROUP * RECORD;
        if (i + GROUP > lane + ROWS) {
            // T2 with no complete group. The next stage ignores this key.
            for (unsigned j = 0; j < RECORD; j += 2 * vec::lanes) {
                vec::write(dst + j, vec::splat(0.f));
            }
            break;
        }
        mean_rows(key(i), key(i + 1), key(i + 2), key(i + 3), dst);
        copy_row(i < lane ? 3 * ROW_BYTES : key(i) + ROW_BYTES, dst + ROW_BYTES);
    }
    // Replay only the final quartet's writes after consuming the original
    // keys and angles. Lane three closes a group without changing the tail.
    for (unsigned i = ROWS > GROUP ? ROWS - GROUP : 0; i < ROWS; ++i) {
        const unsigned slot = (lane + i) % GROUP;
        const unsigned src  = INPUT + i * RECORD;
        if (slot == 0) {
            copy_row(src + ROW_BYTES, (GROUP - 1) * ROW_BYTES);
        }
        if (slot != GROUP - 1) {
            copy_row(src, slot * ROW_BYTES);
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
    StoreCmd<LinearDma<TAIL_BYTES>>::issue(ctx, 0, gm[2], signals::kStoreDone);
    StoreCmd<LinearDma<RESULTS * RECORD>>::issue(ctx, RESULT / WORD, gm[TIINY_OUTPUT_SLOT], signals::kPipelineStoreBase);
    sync::wait(signals::kStoreDone);
    sync::wait(signals::kPipelineStoreBase);
}
} // namespace tiiny::qsa_history

TK_KERNEL() {
    using namespace tiiny::qsa_history;
    static_assert(TIINY_NUM_INPUTS == 4 && TIINY_NCORE == 2);
    constexpr unsigned GM = device::GM_MEMSPACE_START;
    const auto old        = readScalarInGm(ctx, GM + 1, 4, 0, false);
    const auto count      = readScalarInGm(ctx, GM + 3, 4, 0, false, device::nullopt, ROWS);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2 || old > 8192 - ROWS || count != ROWS) {
        ctx.unsupported("Expected a complete QSA short block within 8192 positions on two ECO2 cores");
        return;
    }
    if (ctx.coreId == 0 && ctx.tileId == 0 && ctx.hartId % 4 == 0) {
        pool_block(ctx, old % GROUP);
    }
    device::barrierForTilesInAllCores(ctx);
}
