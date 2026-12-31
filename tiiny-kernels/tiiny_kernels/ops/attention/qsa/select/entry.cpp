#include <tiiny/kernel.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/sm_copy.h>

#include "score.h"

namespace tiiny::qsa_select {
constexpr unsigned QUERY  = 0;
constexpr unsigned KEY    = QUERY + HEADS * ROW_BYTES;
constexpr unsigned SCORES = KEY + PART * ROW_BYTES;
constexpr unsigned FLAGS  = SCORES + GROUPS * sizeof(float);
static_assert(FLAGS + GROUPS <= mem::kSmLimitBytes);

HDPL_KEYWORD_DEVICE inline void compute(Context &ctx, unsigned groups, unsigned base) {
    const auto *ports    = ctx.variableMemSpaces;
    const unsigned rv    = ctx.hartId % RVS;
    const unsigned count = groups - base < PART ? groups - base : PART;
    load_inputs<1, QUERY, KEY>(ctx, ports[0], ports[1], groups, base, count);
    score_keys(rv, count, QUERY, KEY, SCORES);
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);
    if (base != 0 && rv == 0) {
        // Both physical cores participate. Target the first tile on logical core 0.
        using Copy        = cmd::SmDmaCmd;
        const auto root   = score_root(ctx.coreId, ctx.corePhyId);
        const auto dst    = (SCORES + base * sizeof(float)) / WORD;
        const auto layout = cmd::linearLayout(((count + LANES - 1) / LANES) * LANES * sizeof(float) / WORD);
        const auto ctrl   = Copy::Remote | Copy::addresses(SCORES / WORD, dst) | (signals::kGatherBase + base / PART);
        dma::issueCopy(Copy::route(root, 1ULL << ctx.chipId), ctrl, layout, layout, Copy::buffers(SCORES / WORD, dst));
    }
}

HDPL_KEYWORD_DEVICE inline void publish(Context &ctx, unsigned length) {
    const unsigned groups = length / GROUP;
    if (groups > BUDGET) {
        for (unsigned tile = 1; tile * PART < groups; ++tile) {
            sync::wait(signals::kGatherBase + tile);
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    select(SCORES, FLAGS, length);
    device::barrier::rvWaitForRvvDone(ctx);
    cmd::StoreCmd<cmd::LinearDma<GROUPS>>::issue(ctx, FLAGS / WORD, ctx.variableMemSpaces[TIINY_OUTPUT_SLOT], signals::kStoreDone);
    sync::wait(signals::kStoreDone);
}
} // namespace tiiny::qsa_select

TK_KERNEL() {
    using namespace tiiny::qsa_select;
    static_assert(TIINY_NUM_INPUTS == 3 && TIINY_NCORE == 2);
    constexpr unsigned GM = device::GM_MEMSPACE_START;
    const auto old        = readScalarInGm(ctx, GM + 2, 4, 0, false);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2 || old >= GROUPS * GROUP) {
        ctx.unsupported("QSA selection requires two ECO2 cores and a valid prefix");
        return;
    }
    const unsigned length = old + 1;
    const unsigned groups = length / GROUP;
    const unsigned base   = (ctx.coreId * CORE_TILES + ctx.tileId) * PART;
    if (groups > BUDGET && base < groups) {
        compute(ctx, groups, base);
    }
    if (base == 0 && ctx.hartId % RVS == 0) {
        publish(ctx, length);
    }
    device::barrierForTilesInAllCores(ctx);
}
