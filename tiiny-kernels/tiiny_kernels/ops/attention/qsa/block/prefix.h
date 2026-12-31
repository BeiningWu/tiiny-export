#pragma once
#include "indexed.h"
#include "prefill_softmax.h"

namespace tiiny::qsa::prefix {
static_assert(PAGE_BATCH == 2 || PAGE_BATCH == 4 || PAGE_BATCH == 8);

// T1 writes just the first token in each buffer. Subsequent prefix results
// stay in place until their own mutable suffix is ready to be merged.
TK_DEVICE inline void restore(Context &ctx, unsigned token) {
    using namespace cmd;
    const unsigned result = sm::OUTPUT + token * OUTPUT_WORDS;
    constexpr auto row    = linearLayout(OUTPUT_WORDS);
    const auto copy       = Copy::Local | Copy::addresses(result, sm::OUTPUT) | done::ROW;
    dma::stageWeight(ctx, copy, row, row, Copy::buffers(result, sm::OUTPUT));

    const unsigned maximum = sm::FIRST_MAX + token * SCALAR_WORDS;
    constexpr auto stats   = VectorLayout<1, 2, SCALAR_WORDS, sm::FIRST_SUM - sm::FIRST_MAX>::bits;
    const auto control     = Copy::Local | Copy::addresses(maximum, sm::FIRST_MAX) | (done::ROW + 1);
    dma::stageWeight(ctx, control, stats, stats, Copy::buffers(maximum, sm::FIRST_MAX));
    sync::waitAll<done::ROW, 2>();
}

// Pack all queries once. Only complete pages preceding the first append
// share their WB loads. Each query keeps its own mask and FP16 page state.
TK_DEVICE inline void run(Context &ctx, unsigned end, bool masked) {
    using namespace cmd;
    const unsigned hart = ctx.hartId % 4;
    const bool leader   = hart == 0;
    const bool bulk     = end >= BULK_THRESHOLD;
    if (leader) {
        constexpr GmShape rows{.rows = HEADS, .row_bytes = 2 * TILE_BYTES, .pitch_bytes = FP16_ROW, .planes = PAGE_BATCH, .plane_pitch_bytes = 2 * HEADS * FP16_ROW};
        using Queries  = LocalDma<rows>;
        const auto src = ctx.variableMemSpaces[QUERY] + ctx.coreId * HEADS * FP16_ROW + 2 * ctx.tileId * TILE_BYTES;
        LoadCmd<Queries>::issue(ctx, src, sm::QUERY_ROW, done::QUERY);
        sync::wait(done::QUERY);
        begin_decode<COLUMNS, PAGE_BATCH>(ctx);
        if (bulk) {
            load_pages(ctx, end, false);
        }
    }
    for (unsigned start = 0; start < end; start += SEGMENT) {
        const Segment span{start, SEGMENT};
        if (leader) {
            prepare_lanes(ctx, span, false, bulk);
            sync::wait(done::KEY_LANES);
            query_pair<PAGE_BATCH>(ctx, 0, sm::PACKED_QUERY);
            query_pair<PAGE_BATCH>(ctx, 1, sm::PACKED_QUERY);
            exchange<false, PAGE_BATCH>(ctx, SEGMENT / WIDTH);
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        if (masked) {
            for (unsigned token = hart; token < PAGE_BATCH; token += 4) {
                mask_scores(ctx, span, MASK + token * (FLAGS / WORD_BYTES), token);
            }
            device::barrierForRVsInThisTile(ctx);
        }
        normalize<4>(ctx, span, false);
        if (leader) {
            pack_probabilities(SEGMENT);
            exchange<true, PAGE_BATCH>(ctx, SEGMENT / WIDTH);
            sync::wait(done::VALUE_LANES);
            probability_value<PAGE_BATCH>(ctx, start ? sm::NEXT_OUTPUT : sm::OUTPUT, SEGMENT);
            if (start) {
                merge<PAGE_BATCH>(ctx);
                advance<PAGE_BATCH>(ctx);
            }
        }
    }
    if (leader) {
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}
} // namespace tiiny::qsa::prefix
