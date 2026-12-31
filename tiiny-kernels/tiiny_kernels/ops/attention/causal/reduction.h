#pragma once
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/isa/vector_cmd.h>

#include "layout.h"
#include "product.h"

namespace tiiny::causal {
using Vector          = cmd::VectorCmd;
constexpr auto SCALAR = cmd::linearLayout(4);

// Preserve the FP16 compare, select, subtraction and LUT order of the two-segment
// FlashAttention update. A VP0 completion covers the preceding VP0 commands.
template<unsigned Batch = 1>
TK_DEVICE inline void previous_segment() {
    constexpr auto REDUCTION = cmd::linearLayout(SCALAR_WORDS * Batch);
    Vector::binary<0>(Vector::CompareMax, sm::FIRST_MAX, sm::NEXT_MAX, sm::MASK, REDUCTION, REDUCTION, Vector::Compare);
    vector::issueSplit<0>(Vector::Convert, Vector::MaskToFp16 | Vector::addresses(sm::MASK, sm::MASK),
                          REDUCTION, REDUCTION, Vector::buffers(sm::MASK, sm::MASK));
    Vector::binary<0>(Vector::Mul, sm::FIRST_MAX, sm::MASK, sm::MAXIMUM, REDUCTION, REDUCTION);
    vector::issueSplit<0>(Vector::OneMinus, Vector::FP16 | Vector::addresses(sm::MASK, sm::MASK),
                          REDUCTION, REDUCTION, Vector::buffers(sm::MASK, sm::MASK));
    Vector::binary<0>(Vector::Mul, sm::NEXT_MAX, sm::MASK, sm::MASK, REDUCTION, REDUCTION);
    Vector::binary<0>(Vector::Add, sm::MAXIMUM, sm::MASK, sm::MAXIMUM, REDUCTION, REDUCTION);
    Vector::binary<0>(Vector::Sub, sm::FIRST_MAX, sm::MAXIMUM, sm::EXP_DELTA, REDUCTION, REDUCTION,
                      Vector::FP16, Vector::Sync | done::RESULT);
    sync::wait(done::RESULT);
    nl::applyInPlace(sm::EXP_DELTA, PER_TILE * Batch, done::RESULT);
    sync::wait(done::RESULT);
    Vector::binary<0>(Vector::Mul, sm::FIRST_SUM, sm::EXP_DELTA, sm::SCALED_SUM, REDUCTION, REDUCTION);
}

template<unsigned Batch = 1>
TK_DEVICE inline void invert_sum(bool second) {
    constexpr auto REDUCTION = cmd::linearLayout(SCALAR_WORDS * Batch);
    if (second) {
        Vector::binary<0>(Vector::Add, sm::NEXT_SUM, sm::SCALED_SUM, sm::TOTAL, REDUCTION, REDUCTION);
    }
    const unsigned sum = second ? sm::TOTAL : sm::FIRST_SUM;
    const auto inv     = Vector::FP16 | Vector::addresses(sum, sm::INVERSE) | Vector::Sync | done::RESULT;
    vector::issueSplit<0>(Vector::Reciprocal, inv, REDUCTION, REDUCTION, Vector::buffers(sum, sm::INVERSE));
    sync::wait(done::RESULT);
    if (second) {
        // The first segment's correction rounds after each multiply.
        Vector::binary<0>(Vector::Mul, sm::FIRST_SUM, sm::INVERSE, sm::FACTOR, REDUCTION, REDUCTION);
        Vector::binary<0>(Vector::Mul, sm::FACTOR, sm::EXP_DELTA, sm::FACTOR, REDUCTION, REDUCTION);
    }
}

HDPL_KEYWORD_DEVICE inline void finish_pack() {
    // Match the SDK's terminal HMFP8 conversion and fixed-zero add on packed integer bits.
    constexpr auto addr = Vector::addresses(sm::PACKED_ROWS, sm::PACKED_ROWS);
    vector::issueSplit<0>(Vector::AddZero, Vector::Select | addr | Vector::Sync | done::RESULT,
                          SCALAR, SCALAR, Vector::buffers(sm::PACKED_ROWS, sm::PACKED_ROWS));
    sync::wait(done::RESULT);
}

// Decode stores two heads per token per tile, prefill stores a contiguous
// span of all queries for those heads. Reconstruct the TE row order in SM.
template<unsigned Batch = 1>
TK_DEVICE inline void merge(Context &ctx) {
    using namespace cmd;
    constexpr auto input  = linearLayout(SCALAR_WORDS * Batch);
    const auto tile       = ctx.tileId;
    const unsigned dst    = sm::ALL_FACTORS + tile * (QUERIES == 1 ? TILE_WORDS : SCALAR_WORDS);
    const auto target     = physical_mask(TileMask{(1u << TILES) - 1}, tile, ctx.corePhyId);
    const auto control    = Copy::addresses(sm::FACTOR, dst) | Copy::Remote | (done::EXCHANGE + tile);
    constexpr auto output = QUERIES == 1 ? VectorLayout<1, 2 * Batch, 4, 16>::bits : input;
    dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), control, output, input, Copy::buffers(sm::FACTOR, dst));
    sync::waitAll<done::EXCHANGE, TILES>();
    fence(ctx);
    if constexpr (QUERIES == 1 && Batch == 1) {
        for (unsigned i = 0; i < HEADS; ++i) {
            const unsigned row = sm::OUTPUT + i * 8;
            Vector::binary<0>(Vector::Mul | Vector::BroadcastScalar, row, sm::ALL_FACTORS + i * 4, row, input, input);
        }
    } else {
        constexpr auto shape   = VectorLayout<2, PER_CORE * Batch, 4, 8, 4, Consecutive::Channels, 8>::bits;
        constexpr auto scalars = VectorLayout<2, PER_CORE * Batch, 4, 4, 0, Consecutive::Channels, 8>::bits;
        Vector::binary<0>(Vector::Mul, sm::OUTPUT, sm::ALL_FACTORS, sm::OUTPUT, shape, scalars);
    }
    constexpr auto span = linearLayout(OUTPUT_WORDS * Batch);
    Vector::binary<0>(Vector::Add, sm::OUTPUT, sm::NEXT_OUTPUT, sm::OUTPUT, span, span, Vector::FP16, Vector::Sync | done::RESULT);
    sync::wait(done::RESULT);
}

// Carry the FP16 maximum and unnormalized sum to the next page.
template<unsigned Batch = 1>
TK_DEVICE inline void advance(Context &ctx) {
    using namespace cmd;
    constexpr auto src    = sm::MAXIMUM;
    constexpr auto dst    = sm::FIRST_MAX;
    constexpr auto input  = VectorLayout<1, 2, SCALAR_WORDS * Batch, sm::TOTAL - src>::bits;
    constexpr auto output = VectorLayout<1, 2, SCALAR_WORDS * Batch, sm::FIRST_SUM - dst>::bits;
    const auto control    = Copy::Local | Copy::addresses(src, dst) | done::RESULT;
    dma::stageWeight(ctx, control, output, input, Copy::buffers(src, dst));
    sync::wait(done::RESULT);
}
} // namespace tiiny::causal
