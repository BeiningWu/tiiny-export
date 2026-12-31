#pragma once

namespace tiiny::moe::expert {
// At 16 rows HMCC splits the reduction in half. Keep the first partial
// in FP32 and round once after adding the second half.
template<unsigned Bits = 4>
HDPL_KEYWORD_DEVICE inline void fetchHalf(Context &ctx, uint64_t base, unsigned block, unsigned first_slot = 0) {
    if (ctx.tileId) {
        return;
    }
    using W                  = ExpertLayout<Bits>;
    using Load               = MantissaLoad<Bits>;
    constexpr unsigned SLICE = Load::SLICE;
    constexpr auto LOCAL     = Load::template split<false>();
    constexpr auto OTHERS    = Load::template split<true>();
    const unsigned slot      = (first_slot + block) % W::SLOTS;
    // The first tile is local. The other three consume consecutive slices.
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const auto &load    = i ? OTHERS : LOCAL;
        const unsigned done = ExpertSignals::MANTISSA_BASE + 1 + slot * 2 - i;
        const auto offset   = (1 - block / 2) * 2 * W::BLOCK_LINES + (1 - block % 2) * (SLICE / W::GM_LINE_BYTES);
        load.issue(ctx, cmd::TileMask{i ? 0b1110U : 0b0001U}, base, offset, i, slot, done);
    }
}

HDPL_KEYWORD_DEVICE inline void halfFields(Context &ctx, unsigned block) {
    using W = W4Layout;
    using S = ExpertSignals;
    using cmd::VectorLayout;
    constexpr unsigned RECORD = W::RECORD_WORDS;
    const unsigned tile       = ctx.tileId;
    const uint64_t dst        = (block % W::SLOTS) * Slot + Fields;
    if (!(block & 1)) {
        // Only the final reduction step adds the bias.
        cmd::VectorCmd::clear_bytes<0>(dst, VectorLayout<1, W::MACROS, 8, RECORD>::bits, S::BIAS_BASE);
        wait(S::BIAS_BASE);
    } else {
        for (unsigned i = 0; i < W::PAIRS; ++i) {
            copy(ctx, 2 * (tile % 2) + i, S::BIAS_BASE + tile / 2, Bias + (1 - block / 2) * 8 + i * 2,
                 dst + tile / 2 * 2, VectorLayout<2, W::MACROS, 2, RECORD, 4>::bits,
                 VectorLayout<2, W::MACROS, 2, 0, 4>::bits, Copy::C16x16);
        }
        wait(S::BIAS_BASE);
        wait(S::BIAS_BASE + 1);
    }
    const unsigned index = (1 - block / 2) * 128 + (1 - block % 2) * 32;
    for (unsigned i = 0; i < W::PAIRS; ++i) {
        copy(ctx, tile / 2 + 2 * i, S::SPLIT_EXPONENT_BASE + tile % 2, Scale + index + i * 64,
             dst + W::EXPONENT_OFFSET_BYTES / W::SM_WORD_BYTES + 2 * RECORD * (tile % 2), VectorLayout<3, 2, 6, RECORD, 6>::bits,
             VectorLayout<1, 3, 12, 24>::bits, Copy::C16x16, RECORD / 2);
    }
    wait(S::SPLIT_EXPONENT_BASE);
    wait(S::SPLIT_EXPONENT_BASE + 1);
    for (unsigned i = 0; i < W::PAIRS; ++i) {
        copy(ctx, tile / 2 + 2 * i, S::SPLIT_SIGNIFICAND_BASE + tile % 2, Params + index * 2 + i * 128,
             dst + W::SIGNIFICAND_OFFSET_BYTES / W::SM_WORD_BYTES + 2 * RECORD * (tile % 2), VectorLayout<3, 2, 12, RECORD, 12>::bits,
             VectorLayout<1, 3, 24, 48>::bits, 0, RECORD);
    }
    wait(S::SPLIT_SIGNIFICAND_BASE);
    wait(S::SPLIT_SIGNIFICAND_BASE + 1);
}

HDPL_KEYWORD_DEVICE inline void splitProjection(Context &ctx, uint64_t gm, uint64_t input, uint64_t output) {
    using W = W4Layout;
    using namespace cmd;
    constexpr TensorOperand PART   = {SPLIT_TEMP, TensorStrides<16, 16>::bits};
    constexpr uint64_t SHAPE       = TensorShape<16, 16, 1>::bits;
    constexpr uint64_t STRIDE      = TensorStrides<0, W::INPUT_WORDS>::bits;
    constexpr uint64_t COPY_LAYOUT = VectorLayout<16, 1, 2, 0, 16>::bits;
    constexpr unsigned DONE        = ExpertSignals::SPLIT_COPY_BASE;
    const unsigned tile            = ctx.tileId;
    device::barrier::alignCmdInThisCore(ctx);
    fetchHalf(ctx, gm, 0);
    halfFields(ctx, 0);
#pragma unroll
    for (unsigned b = 0; b < W::BLOCKS; ++b) {
        if (b + 1 < W::BLOCKS) {
            device::barrier::alignCmdInThisCore(ctx);
            fetchHalf(ctx, gm, b + 1);
        }
        stage<false, true>(ctx, b);
        if (b + 1 < W::BLOCKS) {
            halfFields(ctx, b + 1);
        }
        const bool last     = b & 1;
        constexpr auto high = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
            SHAPE, {0, STRIDE}, PART);
        constexpr auto low = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C16x16, true>(
            SHAPE, {0, STRIDE}, PART, PART, true, 1);
        const auto &op = last ? low : high;
        const auto src = input + (last ? 0 : W::INPUT_WORDS / 2);
        op.issue_from<true>(src);
        wait(signals::kTensorDone);
        if (last) {
            device::barrier::alignCmdInThisCore(ctx);
            for (unsigned i = 0; i < W::TILES; ++i) {
                copy(ctx, tile / 2 + 2 * (i % 2), DONE + tile % 2 + 2 * (i / 2), SPLIT_TEMP + 4 * i,
                     output + (1 - b / 2) * 8 + 2 * (tile % 2) + 4 * (i / 2), COPY_LAYOUT, COPY_LAYOUT, Copy::C16x16);
            }
            sync::waitAll<DONE, W::TILES>();
            device::barrier::alignCmdInThisCore(ctx);
        }
    }
}
} // namespace tiiny::moe::expert
