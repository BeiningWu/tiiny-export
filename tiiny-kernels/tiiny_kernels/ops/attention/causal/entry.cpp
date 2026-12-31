#include "decode.h"

namespace tiiny::causal {
static_assert(CAPACITY == 2 * SEGMENT);

HDPL_KEYWORD_DEVICE inline void segment(Context &ctx, Segment span, bool last) {
    load_lanes(ctx, span, last);
    sync::wait(done::KEY_LANES);
    for (unsigned i = 0; i < span.blocks(); ++i) {
        query_key(ctx, i);
    }
    exchange<false>(ctx, span.blocks());
    softmax(span);
    exchange<true>(ctx, span.blocks());
    sync::wait(done::VALUE_LANES);
    probability_value(ctx, span.start == 0 ? sm::OUTPUT : sm::NEXT_OUTPUT, span.padded());
}

HDPL_KEYWORD_DEVICE inline void decode(Context &ctx, unsigned length) {
    begin_decode(ctx);
    segment(ctx, {0, length > SEGMENT ? SEGMENT : length}, length <= SEGMENT);
    if (length > SEGMENT) {
        segment(ctx, {SEGMENT, length - SEGMENT}, true);
        merge(ctx);
    }

    store_output(ctx);
}
} // namespace tiiny::causal

TK_KERNEL() {
    using namespace tiiny::causal;
    static_assert(TIINY_NUM_INPUTS == INPUT_COUNT && TIINY_NCORE == 2);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2) {
        ctx.unsupported("Causal decode requires two ECO2 cores");
        return;
    }
    // Both lengths are immutable graph inputs. No upstream stage writes their addresses.
    constexpr unsigned GM = device::GM_MEMSPACE_START;
    const auto old        = readScalarInGm(ctx, GM + OLD_LENGTH, 4, 0, false);
    if (old >= CAPACITY || readScalarInGm(ctx, GM + NEW_LENGTH, 4, 0, false, device::nullopt, 1) != 1) {
        ctx.unsupported("Expected one token and a valid dense prefix");
        return;
    }
    if (ctx.hartId % 4 == 0) {
        append(ctx, old);
    }
    // K is written by channel owners and then read by sequence owners.
    device::barrierForTilesInThisCore(ctx, true);
    if (ctx.hartId % 4 == 0) {
        decode(ctx, old + 1);
    }
    device::barrierForRVsInThisTile(ctx);
}
