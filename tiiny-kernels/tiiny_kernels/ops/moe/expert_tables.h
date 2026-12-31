#pragma once
#include "expert.h"

namespace tiiny::moe::routed {
// WeightLayout.expert stores mantissas by expert, then the two scale planes
// by tile and expert. Bias is zero for all three Qwen4 projections.
template<unsigned Bits = 4>
HDPL_KEYWORD_DEVICE constexpr expert::Weights weights_for(const uint64_t *tables, unsigned id, unsigned tile) {
    using W              = expert::ExpertLayout<Bits>;
    const unsigned shard = tile * W::EXPERTS + id;
    auto projection      = [&](uint64_t base) {
        return expert::ProjectionWeights{
            base + id * W::MANTISSA_BYTES,
            base + W::GM_EXPONENT + shard * W::EXPONENT_BYTES,
            base + W::GM_SIGNIFICAND + shard * W::SIGNIFICAND_BYTES,
        };
    };
    return {projection(tables[0]), projection(tables[1]), projection(tables[2]), 0, 0};
}

} // namespace tiiny::moe::routed
