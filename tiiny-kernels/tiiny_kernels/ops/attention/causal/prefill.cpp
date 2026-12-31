#include "prefill_cache.h"
#include "prefill_softmax.h"

namespace tiiny::causal {
HDPL_KEYWORD_DEVICE inline void segment(Context &ctx, Segment span, bool last) {
    if (ctx.hartId % 4 == 0) {
        load_lanes(ctx, span, last);
        sync::wait(done::KEY_LANES);
        for (unsigned i = 0; i < span.blocks(); ++i) {
            query_key(ctx, i, span.blocks());
        }
        exchange<false>(ctx, span.blocks());
        normalize(ctx, span, last);
        sync::wait(done::VALUE_LANES);
        device::barrier::rvWaitForAllCmd(ctx);
    }
    // All VP work is drained before the four harts mask disjoint query rows.
    if (last) {
        device::barrierForRVsInThisTile(ctx);
        causal_mask(ctx, span.length);
        device::barrierForRVsInThisTile(ctx);
    }
    if (ctx.hartId % 4 == 0) {
        pack_probabilities(span.length);
        exchange<true>(ctx, span.blocks());
        probability_value(ctx, span.start ? sm::NEXT_OUTPUT : sm::OUTPUT, span.length);
    }
}
} // namespace tiiny::causal

TK_KERNEL() {
    using namespace tiiny::causal;
    static_assert(TIINY_NUM_INPUTS == INPUT_COUNT && TIINY_NCORE == 2);
    // Read immutable length inputs only. Appending a partial group needs the T1 path.
    constexpr auto GM = device::GM_MEMSPACE_START;
    const auto old    = readScalarInGm(ctx, GM + OLD_LENGTH, 4, 0, false);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2 || old + QUERIES > CAPACITY || old % QUERIES ||
        readScalarInGm(ctx, GM + NEW_LENGTH, 4, 0, false, device::nullopt, QUERIES) != QUERIES) {
        ctx.unsupported("T256 requires dense aligned appends");
        return;
    }
    if (ctx.hartId % 4 == 0) {
        append(ctx, old);
    }
    device::barrierForTilesInThisCore(ctx, true);
    const unsigned length = old + QUERIES;
    segment(ctx, {0, length > SEGMENT ? SEGMENT : length}, length <= SEGMENT);
    if (length > SEGMENT) {
        segment(ctx, {SEGMENT, length - SEGMENT}, true);
    }
    if (ctx.hartId % 4 == 0) {
        if (length > SEGMENT) {
            merge(ctx);
        }
        store_output(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}
