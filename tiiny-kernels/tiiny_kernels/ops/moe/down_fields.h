#pragma once
#include "expert.h"

namespace tiiny::moe::expert {
// Zero-bias prefill only. The packer puts the four source tiles in WB
// macro order. Fill the records in place, leaving group five and the bias
// zero from the beginning of the window. No field crosses tiles at runtime.
struct TileDownFields {
    using W = W4Layout;
    using S = ExpertSignals;

    static constexpr unsigned RECORDS = W::BLOCKS * W::MACROS;
    static constexpr unsigned HEAD = 5, TAIL = 3;
    static constexpr unsigned EXP_WORDS  = 32 / SM_WORD;
    static constexpr unsigned SIG_WORDS  = 64 / SM_WORD;
    static constexpr unsigned BASE       = Gate - W::BLOCKS * W::FIELD_WORDS;
    static constexpr unsigned EXP        = BASE + W::EXPONENT_OFFSET_BYTES / SM_WORD;
    static constexpr unsigned SIG        = BASE + W::SIGNIFICAND_OFFSET_BYTES / SM_WORD;
    static constexpr unsigned CLEAR_ROWS = (Gate - Bias) * SM_WORD / W::DOWN_BIAS_BYTES;
    // The zero-bias path can use the bias-load signal for the last subplane.
    static constexpr unsigned TAIL_DONE = S::LOAD_BIAS;

    static_assert(HEAD + 1 + TAIL == W::GROUPS_PER_MACRO);
    static_assert(RECORDS * (HEAD + TAIL) * EXP_WORDS * SM_WORD == W::EXPONENT_BYTES);
    static_assert(RECORDS * (HEAD + TAIL) * SIG_WORDS * SM_WORD == W::SIGNIFICAND_BYTES);
    static_assert(Params + (W::BLOCKS - 1) * W::SIGNIFICAND_BLOCK_WORDS + W::SIGNIFICAND_RING_WORDS <= BASE);
    static_assert(EXP + W::GROUPS_PER_MACRO * EXP_WORDS <= SIG);
    static_assert(SIG + W::GROUPS_PER_MACRO * SIG_WORDS == BASE + W::RECORD_WORDS);
    static_assert(CLEAR_ROWS * W::DOWN_BIAS_BYTES == (Gate - Bias) * SM_WORD);

    template<unsigned Groups>
    using SignificandLoad = cmd::LocalDma<{.row_bytes = RECORDS * Groups * SIG_WORDS * SM_WORD},
                                          {.rows = RECORDS, .row_bytes = Groups * SIG_WORDS * SM_WORD, .pitch_bytes = W::RECORD_BYTES}>;

    static HDPL_KEYWORD_DEVICE inline void load(Context &ctx, const ProjectionWeights &weights) {
        using namespace cmd;
        constexpr unsigned offset = RECORDS * HEAD * SIG_WORDS * SM_WORD;
        LoadCmd<LinearDma<W::EXPONENT_BYTES>>::issue(ctx, weights.exponent, Scale, S::LOAD_EXPONENT);
        LoadCmd<SignificandLoad<HEAD>>::issue(ctx, weights.significand, SIG, S::LOAD_SIGNIFICAND);
        LoadCmd<SignificandLoad<TAIL>>::issue(ctx, weights.significand + offset, SIG + (HEAD + 1) * SIG_WORDS, TAIL_DONE);
    }

    static HDPL_KEYWORD_DEVICE inline void prepare(Context &ctx) {
        using cmd::VectorLayout;
        constexpr unsigned pitch = (HEAD + TAIL) * EXP_WORDS;
        constexpr unsigned first = HEAD * EXP_WORDS;
        constexpr unsigned last  = TAIL * EXP_WORDS;
        sync::waitAll<S::LOAD_EXPONENT, 2>();
        wait(TAIL_DONE);
        // The exponent gap is 32 bytes. GM loads require 64-byte atoms,
        // so insert the gap with two tile-local 32-byte strided copies.
        copy(ctx, ctx.tileId, S::EXPONENT_BASE, Scale, EXP, VectorLayout<1, RECORDS, first, W::RECORD_WORDS>::bits,
             VectorLayout<1, RECORDS, first, pitch>::bits, Copy::C16x16);
        copy(ctx, ctx.tileId, S::EXPONENT_BASE + 1, Scale + first, EXP + first + EXP_WORDS,
             VectorLayout<1, RECORDS, last, W::RECORD_WORDS>::bits, VectorLayout<1, RECORDS, last, pitch>::bits, Copy::C16x16);
        sync::waitAll<S::EXPONENT_BASE, 2>();
    }

    static HDPL_KEYWORD_DEVICE constexpr unsigned records(unsigned block) {
        return BASE + (W::BLOCKS - 1 - block) * W::FIELD_WORDS;
    }
};
} // namespace tiiny::moe::expert
