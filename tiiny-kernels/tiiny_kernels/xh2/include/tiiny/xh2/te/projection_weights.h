#pragma once
#include <cstdint>

namespace tiiny::te {
// In GM each projection stores both cores' mantissas, eight tile-local field
// arrays and one zero page. The array can span multiple output stripes.
template<class Projection, unsigned Stripes = 1>
struct PackedWeights {
    static_assert(Stripes > 0);
    static constexpr unsigned CoreBytes  = Stripes * Projection::Blocks * Projection::BlockBytes;
    static constexpr unsigned TileBytes  = Stripes * Projection::FieldBytes;
    static constexpr unsigned ZeroOffset = 2 * CoreBytes + 8 * TileBytes;
    static constexpr unsigned Bytes      = ZeroOffset + 73728;

    static HDPL_KEYWORD_DEVICE uint64_t zeros(uint64_t weights) {
        return weights + ZeroOffset;
    }

    static HDPL_KEYWORD_DEVICE typename Projection::Weights at(Context &ctx, uint64_t weights, unsigned col = 0) {
        const uint64_t fields = weights + 2 * CoreBytes + (ctx.coreId * 4 + ctx.tileId) * TileBytes;
        return {weights + ctx.coreId * CoreBytes + (col / 256) * Projection::BlockBytes,
                fields + (col / 256) * Projection::BlockFields};
    }
};
} // namespace tiiny::te
