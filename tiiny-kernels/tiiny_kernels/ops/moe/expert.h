#pragma once
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/te/weight_panel.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include "expert_layout.h"

namespace tiiny::moe::expert {
using Copy = cmd::SmDmaCmd;
using sync::wait;

// Merged tasks inherit the reduction of each original expert call, even after crossing eight rows.
enum class Reduction { Native,
                       FullK };

TK_DEVICE inline void copy(Context &ctx, unsigned tile, unsigned signal, uint64_t from, uint64_t to,
                           uint64_t output, uint64_t input, uint64_t ctrl = 0, uint64_t ring = 0) {
    dma::copyRows(ctx, tile, signal, from, to, output, input, ctrl, ring);
}

// Both formats deliver 64 signed mantissas per group in SM. Only the GM
// strides and transfer mode differ. Split-K keeps the first group local.
template<unsigned Bits>
struct MantissaLoad {
    using W                         = ExpertLayout<Bits>;
    static constexpr uint64_t ROUTE = Bits == 4 ? cmd::GmDmaCmd::W4 : cmd::GmDmaCmd::Raw;
    static constexpr unsigned SLICE = W::BLOCK_BYTES / 8;
    uint64_t shape, stride, extent, control;

    template<cmd::GmShape Shape>
    static consteval HDPL_KEYWORD_DEVICE MantissaLoad encode(bool distribute = true) {
        static_assert(Shape.row_bytes % W::GM_GROUP_BYTES == 0);
        using Source              = cmd::GmRows<Shape>;
        using Load                = cmd::GmDmaCmd;
        constexpr unsigned PLANES = Shape.planes;
        constexpr unsigned WORDS  = Source::Bytes * (8 / Bits) / W::SM_WORD_BYTES / PLANES;
        constexpr auto SHAPE      = cmd::VectorLayout<PLANES, 1, WORDS, 0, Fields / PLANES>::bits;
        return {SHAPE, Source::Gm, Source::Extent, Load::DestinationSync | Load::distribute(Shape.row_bytes / W::GM_GROUP_BYTES, distribute)};
    }

    template<bool Down>
    static consteval HDPL_KEYWORD_DEVICE MantissaLoad full() {
        constexpr unsigned PITCH = W::BLOCK_BYTES / W::TILES;
        constexpr unsigned ROW   = Down ? PITCH / W::TILES : PITCH;
        return encode<{
            .rows              = 2,
            .row_bytes         = ROW,
            .pitch_bytes       = PITCH,
            .planes            = Down ? W::TILES : 1,
            .plane_pitch_bytes = ROW,
        }>();
    }

    template<bool Remote>
    static consteval HDPL_KEYWORD_DEVICE MantissaLoad split() {
        return encode<{
            .rows              = Remote ? 3U : 1U,
            .row_bytes         = SLICE,
            .pitch_bytes       = Remote ? 4 * SLICE : 0,
            .planes            = 2,
            .plane_pitch_bytes = 2 * SLICE,
        }>(Remote);
    }

    // Expand the static mask on core zero before shifting to the issuing core.
    TK_DEVICE_INLINE void issue(
        Context &ctx, cmd::TileMask tiles, uint64_t base, uint64_t offset_lines, unsigned pair, unsigned slot, unsigned done) const {
        using Load     = cmd::GmDmaCmd;
        uint64_t route = ROUTE, buf = 0;
        uint64_t destination = control | done, gm = stride, chip = extent;
        Load::chipMask(1ULL << ctx.chipId, route);
        Load::sourceChip(ctx.chipId, chip);
        Load::targets(cmd::physical_mask(tiles, 0, 0).value << ctx.corePhyId, route);
        Load::gmLine(cmd::GmLine::from_bytes(cmd::Bytes{base}).value + offset_lines + pair * W::PAIR_LINES, gm);
        Load::loadDestination(slot * Slot, destination);
        Load::buffer(slot * Slot, buf);
        Load::issue(chip, buf, shape, gm, route, destination);
    }
};

// Tile zero dispatches two disjoint tile pairs. Decoders may stage a logical
// block in a different physical slot while preserving the original WB bank.
template<bool Down, unsigned Bits = 4>
HDPL_KEYWORD_DEVICE inline void fetch(Context &ctx, uint64_t base, unsigned block, unsigned slot) {
    if (ctx.tileId != 0) {
        return;
    }
    using W             = ExpertLayout<Bits>;
    constexpr auto LOAD = MantissaLoad<Bits>::template full<Down>();
#pragma unroll
    for (unsigned i = 0; i < W::PAIRS; ++i) {
        const unsigned pair = W::PAIRS - 1 - i;
        const unsigned done = ExpertSignals::MANTISSA_BASE + W::PAIRS * slot + pair;
        const auto offset   = (W::BLOCKS - 1 - block) * W::BLOCK_LINES;
        LOAD.issue(ctx, cmd::TileMask{0b11U << (2 * pair)}, base, offset, pair, slot, done);
    }
}

template<bool Down, unsigned Bits = 4>
HDPL_KEYWORD_DEVICE inline void fetch(Context &ctx, uint64_t base, unsigned block) {
    fetch<Down, Bits>(ctx, base, block, block % ExpertLayout<Bits>::SLOTS);
}

template<bool Down>
HDPL_KEYWORD_DEVICE inline void fields(Context &ctx, unsigned block) {
    using W = W4Layout;
    using S = ExpertSignals;
    using cmd::VectorLayout;
    constexpr unsigned RECORD     = W::RECORD_WORDS;
    constexpr unsigned BIAS_WORDS = (Down ? W::OUTPUT_WORDS : W::HIDDEN_ROW_WORDS) / W::BLOCKS;
    const unsigned tile           = ctx.tileId;
    const uint64_t dst            = (block % W::SLOTS) * Slot + Fields;
    const uint64_t exponent       = dst + W::EXPONENT_OFFSET_BYTES / W::SM_WORD_BYTES;
    const uint64_t significand    = dst + W::SIGNIFICAND_OFFSET_BYTES / W::SM_WORD_BYTES;
    const unsigned index          = W::BLOCKS - 1 - block;
    copy(ctx, tile, S::BIAS_BASE, Bias + index * BIAS_WORDS, dst,
         VectorLayout<1, W::MACROS, BIAS_WORDS, RECORD>::bits, VectorLayout<1, W::MACROS, BIAS_WORDS>::bits);
    wait(S::BIAS_BASE);
    if constexpr (!Down) {
        copy(ctx, tile, S::EXPONENT_BASE, Scale + index * W::EXPONENT_BLOCK_WORDS, exponent,
             VectorLayout<3, W::MACROS, 6, RECORD, 6>::bits, VectorLayout<1, 3, 24, 48>::bits, Copy::C16x16, W::EXPONENT_RING_WORDS);
        wait(S::EXPONENT_BASE);
        copy(ctx, tile, S::SIGNIFICAND_BASE, Params + index * W::SIGNIFICAND_BLOCK_WORDS, significand,
             VectorLayout<3, W::MACROS, 12, RECORD, 12>::bits, VectorLayout<1, 3, 48, 96>::bits, 0, W::SIGNIFICAND_RING_WORDS);
        wait(S::SIGNIFICAND_BASE);
    } else {
        // Transpose the four per-tile groups directly into the WB field layout.
#pragma unroll
        for (unsigned t = 0; t < W::TILES; ++t) {
            copy(ctx, t, S::EXPONENT_BASE + W::TILES * t + tile, Scale + index * W::EXPONENT_BLOCK_WORDS + 16 * t, exponent + RECORD * tile,
                 VectorLayout<1, W::MACROS, 6, 6>::bits, VectorLayout<2, 2, 6, 12, 6>::bits, Copy::C16x16,
                 Copy::primary_words(16));
        }
        for (unsigned i = 0; i < W::TILES; ++i) {
            wait(S::EXPONENT_BASE + W::TILES * tile + i);
        }
        device::barrier::alignCmdInThisCore(ctx);
#pragma unroll
        for (unsigned t = 0; t < W::TILES; ++t) {
            copy(ctx, t, S::SIGNIFICAND_BASE + W::TILES * t + tile, Params + index * W::SIGNIFICAND_BLOCK_WORDS + 32 * t,
                 significand + RECORD * tile, VectorLayout<3, 1, 12, RECORD, 12>::bits,
                 VectorLayout<1, 3, 12, 24>::bits, 0, RECORD / 2);
        }
        for (unsigned i = 0; i < W::TILES; ++i) {
            wait(S::SIGNIFICAND_BASE + W::TILES * tile + i);
        }
    }
}

template<bool Down, bool Half = false>
TK_DEVICE_INLINE void stage_from_sm(Context &ctx, unsigned block, uint64_t base, uint64_t records_sm16) {
    using Panel = te::WeightPanel;
    static_assert(!(Down && Half));
    static_assert(Panel::PAGE_WORDS == Fields && Panel::RECORD_WORDS == W4Layout::RECORD_WORDS);
    constexpr auto ORDER = Down   ? Panel::Order::Contiguous
                           : Half ? Panel::Order::Interleaved2
                                  : Panel::Order::Interleaved4;
    Panel::stage<ORDER, ExpertSignals::WB_BASE>(ctx, block % 2, cmd::SmWord{base}, cmd::SmWord{records_sm16});
}

template<bool Down, bool Half = false>
TK_DEVICE_INLINE void stage_at(Context &ctx, unsigned block, unsigned slot, uint64_t records_sm16) {
    wait(ExpertSignals::MANTISSA_BASE + slot * W4Layout::PAIRS + (Half ? ctx.tileId == 0 : ctx.tileId >> 1));
    stage_from_sm<Down, Half>(ctx, block, slot * Slot, records_sm16);
}

template<bool Down, bool Half = false>
HDPL_KEYWORD_DEVICE inline void stage(Context &ctx, unsigned block) {
    const unsigned slot = block % W4Layout::SLOTS;
    stage_at<Down, Half>(ctx, block, slot, slot * Slot + Fields);
}

} // namespace tiiny::moe::expert

#include "expert16.h"

namespace tiiny::moe::expert {
template<unsigned Rows, bool Down>
HDPL_KEYWORD_DEVICE inline void tensor(uint64_t src, uint64_t dst, unsigned block) {
    using W = W4Layout;
    using namespace cmd;
    constexpr unsigned INPUT_WORDS  = Down ? W::PRODUCT_WORDS : W::INPUT_WORDS;
    constexpr unsigned OUTPUT_WORDS = Down ? W::OUTPUT_WORDS : W::HIDDEN_ROW_WORDS;
    constexpr unsigned KERNELS      = Down ? 32 : 8;
    // Up/Gate have 32 K groups and need the 8/4/12 selector. A singleton uses no row stride.
    constexpr auto SHAPE  = Down ? TensorShape<W::PRODUCT_WORDS, Rows, 1>::bits
                                 : TensorShape<W::INPUT_WORDS, Rows, 1, 12, 8>::bits;
    constexpr auto INPUT  = TensorStrides < 0, Rows == 1 ? 0 : INPUT_WORDS > ::bits;
    constexpr auto OUTPUT = TensorStrides < 0, Rows == 1 ? 0 : OUTPUT_WORDS > ::bits;
    const auto op         = TensorCmd::encode<KERNELS, TensorInput::C64C, TensorOutput::C32x16, true>(
        SHAPE, {src, INPUT}, {dst, OUTPUT}, {}, false, block & 1);
    TensorCmd::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
}

template<unsigned Rows, bool Down, Reduction Order = Reduction::Native>
HDPL_KEYWORD_DEVICE inline void project(Context &ctx, uint64_t weights, uint64_t input, uint64_t output) {
    if constexpr (Rows == 16 && !Down && Order == Reduction::Native) {
        return splitProjection(ctx, weights, input, output);
    }
    using W                         = W4Layout;
    constexpr unsigned INPUT_WORDS  = Down ? W::PRODUCT_WORDS : W::INPUT_WORDS;
    constexpr unsigned OUTPUT_WORDS = Down ? W::OUTPUT_WORDS : W::HIDDEN_ROW_WORDS;
    device::barrier::alignCmdInThisCore(ctx);
    fetch<Down>(ctx, weights, 0);
    fields<Down>(ctx, 0);
#pragma unroll
    for (unsigned i = 0; i < W::BLOCKS; ++i) {
        if (i + 1 < W::BLOCKS) {
            device::barrier::alignCmdInThisCore(ctx);
            fetch<Down>(ctx, weights, i + 1);
        }
        stage<Down>(ctx, i);
        if (i + 1 < W::BLOCKS) {
            fields<Down>(ctx, i + 1);
        }
        if (i) {
            wait(signals::kTensorDone);
        }
        const auto dst = output + (W::BLOCKS - 1 - i) * (OUTPUT_WORDS / W::BLOCKS);
        if constexpr (Rows == 32) {
            // Keep this WB bank live across two 16-row issues. Retire the first completion before reusing 7.
            tensor<16, Down>(input, dst, i);
            wait(signals::kTensorDone);
            tensor<16, Down>(input + 16 * INPUT_WORDS, dst + 16 * OUTPUT_WORDS, i);
        } else {
            tensor<Rows, Down>(input, dst, i);
        }
    }
    wait(signals::kTensorDone);
}

template<unsigned Capacity, unsigned First = 0>
HDPL_KEYWORD_DEVICE inline void pack(Context &ctx) {
    using W  = W4Layout;
    using S  = ExpertSignals;
    using VP = cmd::VectorCmd;
    using cmd::VectorLayout;
    using Slots             = Activations<Capacity>;
    constexpr unsigned ROWS = Capacity == 32 ? 16 : Capacity;
    static_assert(ROWS <= 16 && First + ROWS <= Capacity);
    constexpr uint64_t GATE    = Gate + First * W::HIDDEN_ROW_WORDS;
    constexpr uint64_t UP      = Slots::UP + First * W::HIDDEN_ROW_WORDS;
    constexpr uint64_t PRODUCT = Slots::PRODUCT + First * W::HIDDEN_ROW_WORDS;
    constexpr uint64_t PACKED  = Slots::PACKED + First * W::PRODUCT_WORDS;
    constexpr uint64_t LINEAR  = cmd::linearLayout(ROWS * W::HIDDEN_ROW_WORDS);
    VP::binary<0>(VP::Mul, GATE, UP, GATE, LINEAR, LINEAR);
    VP::saturate<0>(GATE, LINEAR, S::PRODUCT_DONE);
    wait(S::PRODUCT_DONE);
    device::barrier::alignCmdInThisCore(ctx);

    // Transform four 128C fragments per row into two 256C halves.
    const unsigned tile     = ctx.tileId;
    constexpr uint64_t FROM = VectorLayout<ROWS, 2, 4, 8, W::HIDDEN_ROW_WORDS>::bits;
    constexpr uint64_t TO   = VectorLayout<1, 2 * ROWS, 4, 8, 0, cmd::Consecutive::Channels, 12>::bits;
    for (unsigned i = 0; i < W::PAIRS; ++i) {
        copy(ctx, tile / 2 + 2 * i, S::PAIR_BASE + tile % 2, GATE + 4 * i, PRODUCT + (tile % 2) * 4, TO, FROM);
    }
    wait(S::PAIR_BASE);
    wait(S::PAIR_BASE + 1);
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::Sync | S::PACK_DONE | VP::addresses(PRODUCT, PACKED),
                          VectorLayout<1, ROWS, W::PRODUCT_WORDS, W::PRODUCT_WORDS>::bits,
                          VectorLayout<1, ROWS, W::HIDDEN_ROW_WORDS, W::HIDDEN_ROW_WORDS>::bits, VP::buffers(PRODUCT, PACKED));
    wait(S::PACK_DONE);
}

// GM byte addresses for one expert. The scale fields are already local to this tile.
struct ProjectionWeights {
    uint64_t mantissa;
    uint64_t exponent;
    uint64_t significand;
};

struct Weights {
    ProjectionWeights gate, up, down;
    uint64_t gate_bias, down_bias;
};

HDPL_KEYWORD_DEVICE inline void load_scales(Context &ctx, const ProjectionWeights &weights) {
    using namespace cmd;
    LoadCmd<LinearDma<W4Layout::EXPONENT_BYTES>>::issue(ctx, weights.exponent, Scale, ExpertSignals::LOAD_EXPONENT);
    LoadCmd<LinearDma<W4Layout::SIGNIFICAND_BYTES>>::issue(ctx, weights.significand, Params, ExpertSignals::LOAD_SIGNIFICAND);
}

// RV0 issues the projections. Input and output are SM addresses in 16-byte units.
template<unsigned Rows, Reduction Order, bool LoadBias>
HDPL_KEYWORD_DEVICE inline void compute(Context &ctx, const Weights &weights, uint64_t input, uint64_t output) {
    static_assert(Rows >= 1 && (Rows <= 16 || (Rows == 32 && Order == Reduction::FullK)));
    using Slots = Activations<Rows>;
    using W     = W4Layout;
    using S     = ExpertSignals;
    using namespace cmd;
    if constexpr (LoadBias) {
        LoadCmd<LinearDma<W::GATE_BIAS_BYTES>>::issue(ctx, weights.gate_bias, Bias, S::LOAD_BIAS);
    }
    load_scales(ctx, weights.gate);
    sync::waitAll<S::LOAD_EXPONENT, 2>();
    if constexpr (LoadBias) {
        wait(S::LOAD_BIAS);
    }
    project<Rows, false, Order>(ctx, weights.gate.mantissa, input, Gate);
    load_scales(ctx, weights.up);
    nl::applyInPlace(Gate, Rows * W::HIDDEN_ROW_BYTES / W::GM_LINE_BYTES, signals::kNlTableDone);
    sync::waitAll<S::LOAD_EXPONENT, 2>();
    wait(signals::kNlTableDone);
    project<Rows, false, Order>(ctx, weights.up.mantissa, input, Slots::UP);
    if constexpr (LoadBias) {
        LoadCmd<LinearDma<W::DOWN_BIAS_BYTES>>::issue(ctx, weights.down_bias, Bias, S::LOAD_BIAS);
    }
    load_scales(ctx, weights.down);
    pack<Rows>(ctx);
    if constexpr (Rows == 32) {
        pack<Rows, 16>(ctx);
    }
    sync::waitAll<S::LOAD_EXPONENT, 2>();
    if constexpr (LoadBias) {
        wait(S::LOAD_BIAS);
    }
    project<Rows, true>(ctx, weights.down.mantissa, Slots::PACKED, output);
}

// RV0 on each tile calls this before another expert may reuse Params. The
// final Down transpose waits at each destination, leaving remote reads of
// the local source outstanding. BARRIER4T drains all four command streams.
HDPL_KEYWORD_DEVICE inline void finish_down(Context &ctx) {
    sync::command_barrier_4t(ctx);
}
} // namespace tiiny::moe::expert
