#pragma once
#include "expert.h"

namespace tiiny::moe::expert {
// Four macro records per block. As on the native path, each record is
// three 96-byte groups for exponents and three 192-byte groups for scales.
struct TileInputFields {
    using W = W4Layout;
    using S = ExpertSignals;
    // The last probability page ends here. The 16 Gate/Up records keep
    // their own zero bias, independent of the Down records below Gate.
    static constexpr unsigned BASE_BYTES = mem::kSmLimitBytes - 96 * KIB;
    static constexpr unsigned BASE       = BASE_BYTES / SM_WORD;
    static constexpr unsigned BYTES      = W::BLOCKS * W::FIELD_WORDS * SM_WORD;
    static constexpr unsigned RECORD     = W::RECORD_WORDS;
    static constexpr unsigned CLEAR_ROWS = BYTES / W::DOWN_BIAS_BYTES;
    static constexpr unsigned BANDS      = 3;
    static_assert(BASE_BYTES + BYTES <= mem::kSmLimitBytes);
    static_assert(CLEAR_ROWS * W::DOWN_BIAS_BYTES == BYTES);
    static_assert(W::GROUPS_PER_MACRO == BANDS * BANDS);
    static_assert(S::EXPONENT_BASE + BANDS * W::PAIRS <= S::SIGNIFICAND_BASE);

    static HDPL_KEYWORD_DEVICE constexpr unsigned records(unsigned block) {
        return BASE + (W::BLOCKS - 1 - block) * W::FIELD_WORDS;
    }

    template<bool Split, bool Sig, unsigned Blocks = W::BLOCKS, unsigned Source = Sig ? Params : Scale>
    static TK_DEVICE inline void transpose(Context &ctx) {
        using cmd::VectorLayout;
        constexpr unsigned factor   = Sig ? 2 : 1;
        constexpr unsigned fragment = BANDS * (32 / SM_WORD) * factor;
        static_assert(Blocks == W::BLOCKS || (!Split && Blocks == 2 * W::BLOCKS));
        constexpr unsigned target  = BASE + (Sig ? W::SIGNIFICAND_OFFSET_BYTES : W::EXPONENT_OFFSET_BYTES) / SM_WORD;
        constexpr unsigned done    = Sig ? S::SIGNIFICAND_BASE : S::EXPONENT_BASE;
        constexpr uint64_t control = Sig ? 0 : Copy::C16x16;
        const unsigned tile        = ctx.tileId;
        if constexpr (Split) {
            // Preserve the two source tiles per macro pair. The first two
            // dimensions select the block and partial reduction respectively.
            constexpr unsigned pitch = W::EXPONENT_BLOCK_WORDS / 2 * factor;
            constexpr unsigned band  = 2 * fragment;
            constexpr auto from      = VectorLayout<2, 2, band, pitch, 4 * pitch>::bits;
            constexpr auto to        = VectorLayout<W::BLOCKS, 2, fragment, RECORD, W::FIELD_WORDS>::bits;
#pragma unroll
            for (unsigned group = 0; group < BANDS; ++group) {
#pragma unroll
                for (unsigned pair = 0; pair < W::PAIRS; ++pair) {
                    const auto src = Source + 2 * pair * pitch + (2 * group % BANDS) * band;
                    const auto dst = target + (tile % 2) * 2 * RECORD + group * fragment;
                    copy(ctx, tile / 2 + 2 * pair, done + 2 * group + tile % 2, src, dst, to, from, control);
                }
            }
        } else {
            // The original per-block circular copy reads the three bands
            // in order 0,2,1. Bands 0 and 1 share one affine destination.
            constexpr unsigned pitch = W::EXPONENT_BLOCK_WORDS * factor;
            constexpr unsigned band  = W::MACROS * fragment;
            constexpr unsigned count = Blocks * W::MACROS;
            copy(ctx, tile, done, Source, target,
                 VectorLayout<2, count, fragment, RECORD, 2 * fragment>::bits,
                 VectorLayout<2, Blocks, band, pitch, band>::bits, control);
            // Shorten the tile ID's live range in the two-projection path.
            // Keep the original single-projection instruction schedule.
            copy(ctx, Blocks == W::BLOCKS ? tile : ctx.tileId, done + 1, Source + 2 * band, target + fragment,
                 VectorLayout<1, count, fragment, RECORD>::bits,
                 VectorLayout<1, Blocks, band, pitch>::bits, control);
        }
    }

    template<bool Split>
    static HDPL_KEYWORD_DEVICE inline void prepare(Context &ctx) {
        transpose<Split, false>(ctx);
        transpose<Split, true>(ctx);
        constexpr unsigned count = Split ? BANDS * W::PAIRS : 2;
        sync::waitAll<S::EXPONENT_BASE, count>();
        sync::waitAll<S::SIGNIFICAND_BASE, count>();
    }
};
} // namespace tiiny::moe::expert
