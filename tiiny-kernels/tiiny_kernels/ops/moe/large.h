#pragma once
#include <type_traits>
#include "expert.h"
#include "down_fields.h"
#include "input_fields.h"
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>

namespace tiiny::moe::expert {
HDPL_KEYWORD_DEVICE inline Weights tile_weights(Context &ctx, ProjectionWeights gate, ProjectionWeights up,
                                                ProjectionWeights down, uint64_t gate_bias, uint64_t down_bias) {
    constexpr uint64_t EXPERTS = W4Layout::EXPERTS;
    auto local                 = [&](ProjectionWeights projection) {
        projection.exponent += ctx.tileId * EXPERTS * W4Layout::EXPONENT_BYTES;
        projection.significand += ctx.tileId * EXPERTS * W4Layout::SIGNIFICAND_BYTES;
        return projection;
    };
    return {local(gate), local(up), local(down), gate_bias + ctx.tileId * EXPERTS * W4Layout::GATE_BIAS_BYTES,
            down_bias + ctx.tileId * EXPERTS * W4Layout::DOWN_BIAS_BYTES};
}

// A 1x1 TE takes [K groups, rows, 1]. Full-K uses the 8/8/8 descriptor for 32 groups.
// Split-K and Down need 12 width bits for the 384-row schedule.
template<unsigned Groups, typename Layout = Compact>
HDPL_KEYWORD_DEVICE constexpr uint64_t expert_shape(unsigned rows) {
    static_assert(Groups == 8 || Groups == 16 || Groups == 32);
    if constexpr (Groups == 32) {
        return cmd::TensorShape<Groups, 1, 1, 8, 8>::with_width(rows);
    } else {
        return cmd::TensorShape<Groups, 1, 1, cmd::channel_bits_for_width(Layout::ROWS)>::with_width(rows);
    }
}

template<unsigned C, unsigned Pitch, unsigned ChannelBits = 12>
HDPL_KEYWORD_DEVICE constexpr uint64_t stripe_shape(unsigned n) {
    return cmd::VectorLayout<1, 1, C, Pitch, 0, cmd::Consecutive::Channels, ChannelBits>::with_width(n);
}

// The pipelined prefill windows reserve three mantissa slots per tile and
// prepare all four parameter records before issuing TE.
template<typename Layout>
inline constexpr bool pipelined = Layout::PIPELINE;

// Continue the three-slot ring across Gate, Up and Down. The fourth
// block of each projection reuses its own first slot and releases the
// second for the next projection. WB banks still follow the block index.
struct ProjectionSlots {
    static constexpr unsigned UP   = W4Layout::BLOCKS % W4Layout::SLOTS;
    static constexpr unsigned DOWN = (UP + W4Layout::BLOCKS) % W4Layout::SLOTS;
    static_assert(W4Layout::SLOTS == 3 && W4Layout::BLOCKS == 4);
};

// The optional callback keeps the decode and multi-stripe calling conventions
// unchanged. A single-stripe Down can start exactly one lookahead after its
// third TE, once the block-2 join has released slot zero on every receiver.
template<typename Layout, bool Enabled, typename... Lookahead>
TK_DEVICE_INLINE constexpr void advance_expert(unsigned block, const Lookahead &...prefetch) {
    if constexpr (sizeof...(Lookahead)) {
        static_assert(sizeof...(Lookahead) == 1 && Enabled);
        static_assert(Layout::PIPELINE && Layout::ROWS == Compact::ROWS && Layout::ROUTED_BITS == 4);
        if (block == 2) {
            (prefetch(), ...);
        }
    }
}

struct NextProjection {
    const ProjectionWeights *scales = nullptr;
    bool activate_gate              = false;

    TK_DEVICE_INLINE void issue(Context &ctx, unsigned rows) const {
        if (activate_gate) {
            nl::applyInPlace(Gate, rows * (W4Layout::HIDDEN_ROW_BYTES / 64), signals::kNlActivateDone);
            if (scales) {
                TileDownFields::load(ctx, *scales);
            }
        } else if (scales) {
            load_scales(ctx, *scales);
        }
    }
};

template<typename Layout>
TK_DEVICE_INLINE void stage_half(Context &ctx, uint64_t gm, unsigned block, unsigned first_slot = 0) {
    constexpr unsigned SLOTS = W4Layout::SLOTS;
    if (block + 1 < W4Layout::BLOCKS) {
        // The projection entry aligns all three free slots. A second join
        // is needed only before block 3 recycles block 0's mantissas.
        if (!pipelined<Layout> || block + 1 >= SLOTS) {
            device::barrier::alignCmdInThisCore(ctx);
        }
        fetchHalf<Layout::ROUTED_BITS>(ctx, gm, block + 1, first_slot);
    }
    if constexpr (Layout::WB_ORDER) {
        stage_at<false, true>(ctx, block, (first_slot + block) % SLOTS, TileInputFields::records(block));
    } else {
        stage<false, true>(ctx, block);
        if (block + 1 < W4Layout::BLOCKS) {
            halfFields(ctx, block + 1);
        }
    }
}

template<typename Layout = Compact, bool Prefetched = false>
HDPL_KEYWORD_DEVICE inline void split_k(Context &ctx, unsigned rows, uint64_t gm, uint64_t output, NextProjection next = {}) {
    using namespace cmd;
    using TE                     = TensorCmd;
    constexpr TensorOperand PART = {Layout::PARTIAL, TensorStrides<16, 16>::bits};
    const uint64_t shape         = expert_shape<16, Layout>(rows);
    constexpr uint64_t STRIDE    = TensorStrides<0, W4Layout::INPUT_WORDS>::bits;
    const uint64_t copy_layout   = stripe_shape<2, 16, cmd::channel_bits_for_width(Layout::ROWS)>(rows);
    const unsigned first_slot    = Prefetched && next.activate_gate ? ProjectionSlots::UP : 0;
    if constexpr (!Prefetched) {
        device::barrier::alignCmdInThisCore(ctx);
        fetchHalf<Layout::ROUTED_BITS>(ctx, gm, 0);
    }
    if constexpr (Layout::WB_ORDER) {
        TileInputFields::prepare<true>(ctx);
    } else {
        halfFields(ctx, 0);
    }
    if constexpr (pipelined<Layout>) {
        stage_half<Layout>(ctx, gm, 0, first_slot);
    }
#pragma unroll
    for (unsigned block = 0; block < W4Layout::BLOCKS; ++block) {
        if constexpr (!pipelined<Layout>) {
            stage_half<Layout>(ctx, gm, block);
        }
        // Retain the upper K half in FP32 until the lower half has been added. Round once to FP16.
        const bool last = block & 1;
        const auto high = TE::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
            shape, {Layout::INPUT + 16, STRIDE}, PART);
        const auto low = TE::encode<16, TensorInput::C64C, TensorOutput::C16x16, true>(
            shape, {Layout::INPUT, STRIDE}, PART, PART, true);
        const auto &op = last ? low : high;
        TE::issue<true>(op.control | TE::bankBit(last), op.feature, op.layout, op.shape, op.residual, op.buffers);
        if constexpr (pipelined<Layout>) {
            // The first low-K scatter ends with a local copy and drains the
            // outgoing scale transposes before the next load overwrites Params.
            if (block == 2) {
                next.issue(ctx, rows);
            }
            // Fill the opposite WB bank while TE owns the current bank.
            if (block + 1 < W4Layout::BLOCKS) {
                stage_half<Layout>(ctx, gm, block + 1, first_slot);
            } else if constexpr (Prefetched) {
                // The join before block 3 released block 1 on all receivers.
                if (next.activate_gate) {
                    fetch<true, Layout::ROUTED_BITS>(ctx, next.scales->mantissa, 0, ProjectionSlots::DOWN);
                } else {
                    fetchHalf<Layout::ROUTED_BITS>(ctx, next.scales->mantissa, 0, ProjectionSlots::UP);
                }
            }
        }
        wait(signals::kTensorDone);
        if (last) {
            if constexpr (Layout::WB_ORDER) {
                // Send 16C fragments straight to their final 64C pack groups.
                // Destination is disjoint from TE partials. Every tile receives
                // one fragment per peer. Local last also drains the sender.
                const unsigned tile = ctx.tileId;
                for (unsigned step = 1; step <= W4Layout::TILES; ++step) {
                    const unsigned target = (tile + step) % W4Layout::TILES;
                    copy(ctx, target, signals::kRowTransferBase + tile,
                         Layout::PARTIAL + 4 * target, output + (1 - block / 2) * 8 + 2 * tile, copy_layout, copy_layout, Copy::C16x16);
                }
            } else {
                device::barrier::alignCmdInThisCore(ctx);
                const unsigned tile = ctx.tileId;
                for (unsigned i = 0; i < 4; ++i) {
                    copy(ctx, tile / 2 + 2 * (i % 2), signals::kRowTransferBase + tile % 2 + 2 * (i / 2),
                         Layout::PARTIAL + 4 * i, output + (1 - block / 2) * 8 + 2 * (tile % 2) + 4 * (i / 2), copy_layout, copy_layout,
                         Copy::C16x16);
                }
            }
            sync::waitAll<signals::kRowTransferBase, 4>();
            device::barrier::alignCmdInThisCore(ctx);
        }
    }
}

// Standalone calls keep constant addresses without passing row offsets.
struct ImmediateDown {
    static constexpr unsigned reserve = 0, held = 0;
};

// A split-K tail reserves a prefix for the next full-K batch of the same
// expert. The next call fills that prefix and issues Down for [full, split].
struct DownBatch {
    unsigned reserve = 0;
    unsigned held    = 0;

    template<typename Layout>
    HDPL_KEYWORD_DEVICE constexpr bool valid(unsigned rows, bool full_k) const {
        if (!rows || rows > (full_k ? FULL_K_ROWS : Layout::ROWS)) {
            return false;
        }
        if (full_k) {
            return !reserve && (!held || (held > 8 && held <= Layout::ROWS - rows));
        }
        return !held && (!reserve || (rows > 8 && reserve <= FULL_K_ROWS && reserve <= Layout::ROWS - rows));
    }
};

// Only the grouped projection can choose the final pack layout at runtime.
template<typename Layout = Compact, typename Batch = ImmediateDown>
HDPL_KEYWORD_DEVICE inline void pack_product(Context &ctx, unsigned rows, Batch down = {}, bool split = false) {
    const bool direct = Layout::WB_ORDER && split;
    using namespace cmd;
    using VP          = VectorCmd;
    const uint64_t up = down.held ? Layout::PARTIAL : Layout::UP;
    const auto linear = linearLayout(rows * W4Layout::HIDDEN_ROW_WORDS);
    VP::binary<0>(VP::Mul, Gate, up, Gate, linear, linear);
    VP::saturate<0>(Gate, linear, signals::kVectorReduceBase);
    wait(signals::kVectorReduceBase);
    if (!direct) {
        device::barrier::alignCmdInThisCore(ctx);
        // Every second 64-byte segment goes to the other tile pair. The FP32
        // partial buffer is now free for the contiguous 256C product.
        const auto stripes  = stripe_shape<4, 8, 8>(2 * rows);
        const unsigned tile = ctx.tileId;
        for (unsigned i = 0; i < 2; ++i) {
            copy(ctx, tile / 2 + 2 * i, signals::kRowTransferBase + tile % 2, Gate + 4 * i, Layout::PARTIAL + (tile % 2) * 4,
                 stripes, stripes);
        }
        sync::waitAll<signals::kRowTransferBase, 2>();
    }
    const uint64_t source   = direct ? Gate : Layout::PARTIAL;
    constexpr unsigned DONE = signals::kPack256CBase;
    constexpr unsigned BITS = cmd::channel_bits_for_width(Layout::ROWS);
    const uint64_t dest     = Layout::UP + down.reserve * W4Layout::PRODUCT_WORDS;
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(source, dest) | VP::Sync | DONE,
                          stripe_shape<8, 8, BITS>(rows), stripe_shape<16, 16, BITS>(rows),
                          VP::buffers(source, dest));
    wait(DONE);
    device::barrier::alignCmdInThisCore(ctx);
}

template<bool Down, typename Layout = Compact, bool Prefetched = false, typename... Lookahead>
HDPL_KEYWORD_DEVICE inline void project_full(Context &ctx, unsigned rows, uint64_t gm, uint64_t output, NextProjection next = {}, Lookahead... prefetch) {
    using namespace cmd;
    using TE                       = TensorCmd;
    constexpr unsigned KERNELS     = Down ? 32 : 8;
    constexpr unsigned OUT_WORDS   = (Down ? W4Layout::OUTPUT_WORDS : W4Layout::HIDDEN_ROW_WORDS) / W4Layout::BLOCKS;
    constexpr unsigned INPUT_WORDS = Down ? W4Layout::PRODUCT_WORDS : W4Layout::INPUT_WORDS;
    constexpr TensorOperand INPUT  = {Down ? Layout::UP : Layout::INPUT, TensorStrides<0, INPUT_WORDS>::bits};
    constexpr uint64_t PITCH       = TensorStrides<0, 4 * OUT_WORDS>::bits;
    const auto shape               = expert_shape<Down ? 8 : 32, Layout>(rows);
    // pack_product already aligned all four tiles before Down.
    if constexpr (!Down) {
        device::barrier::alignCmdInThisCore(ctx);
    }
    static_assert(!Prefetched || Down);
    constexpr unsigned FIRST_SLOT = Prefetched ? ProjectionSlots::DOWN : 0;
    if constexpr (!Prefetched) {
        fetch<Down, Layout::ROUTED_BITS>(ctx, gm, 0);
    }
    if constexpr (!Layout::WB_ORDER) {
        fields<Down>(ctx, 0);
    } else if constexpr (!Down) {
        TileInputFields::prepare<false>(ctx);
    }
#pragma unroll
    for (unsigned block = 0; block < 4; ++block) {
        if (block < 3) {
            if (!pipelined<Layout> || block + 1 >= W4Layout::SLOTS) {
                device::barrier::alignCmdInThisCore(ctx);
            }
            fetch<Down, Layout::ROUTED_BITS>(ctx, gm, block + 1, (FIRST_SLOT + block + 1) % W4Layout::SLOTS);
        }
        if constexpr (Layout::WB_ORDER) {
            using BlockFields = std::conditional_t<Down, TileDownFields, TileInputFields>;
            stage_at<Down>(ctx, block, (FIRST_SLOT + block) % W4Layout::SLOTS, BlockFields::records(block));
        } else {
            stage<Down>(ctx, block);
            if (block < 3) {
                fields<Down>(ctx, block + 1);
            }
        }
        if (block) {
            wait(signals::kTensorDone);
        }
        const auto op = TE::encode<KERNELS, TensorInput::C64C, TensorOutput::C32x16, true>(
            shape, INPUT, {output + (3 - block) * OUT_WORDS, PITCH});
        TE::issue<true>(op.control | TE::bankBit(block % 2), op.feature, op.layout, op.shape, op.residual, op.buffers);
        advance_expert<Layout, Prefetched>(block, prefetch...);
        if constexpr (!Down && pipelined<Layout>) {
            // Full-K transposes are local. The source scales are free after prepare().
            if (!block) {
                next.issue(ctx, rows);
            }
        }
    }
    wait(signals::kTensorDone);
}

// A prefetched Gate enters after its first Split-K load and scale loads.
// Only the single-stripe path can guarantee an immediate Down in that case.
template<bool LoadBias, typename Layout = Compact, typename Batch = ImmediateDown, bool Prefetched = false, typename... Lookahead>
HDPL_KEYWORD_DEVICE inline void compute_rows(Context &ctx, const Weights &weights, unsigned rows, bool full_k,
                                             Batch down = {}, Lookahead... prefetch) {
    using W = W4Layout;
    using S = ExpertSignals;
    static_assert(!Layout::WB_ORDER || !LoadBias, "WB-ordered Down records require zero bias");
    static_assert(!Prefetched || (pipelined<Layout> && Layout::WB_ORDER && !LoadBias && std::is_same_v<Batch, ImmediateDown>));
    static_assert(!Prefetched || (Layout::ROWS == Compact::ROWS && Layout::ROUTED_BITS == 4));
    auto project_input = [&](uint64_t gm, uint64_t output, NextProjection next) {
        // Each contributing dispatch had at most eight rows when full_k was set.
        if (!Prefetched && (full_k || rows <= 8)) {
            project_full<false, Layout>(ctx, rows, gm, output, next);
        } else {
            split_k<Layout, Prefetched>(ctx, rows, gm, output, next);
        }
    };
    if constexpr (LoadBias) {
        cmd::LoadCmd<cmd::LinearDma<W::GATE_BIAS_BYTES>>::issue(ctx, weights.gate_bias, Bias, S::LOAD_BIAS);
    }
    if constexpr (!Prefetched) {
        load_scales(ctx, weights.gate);
    }
    sync::waitAll<S::LOAD_EXPONENT, 2>();
    if constexpr (LoadBias) {
        wait(S::LOAD_BIAS);
    }
    project_input(weights.gate.mantissa, Gate, {&weights.up});
    if constexpr (!pipelined<Layout>) {
        load_scales(ctx, weights.up);
        nl::applyInPlace(Gate, rows * (W::HIDDEN_ROW_BYTES / 64), signals::kNlActivateDone);
    }
    sync::waitAll<S::LOAD_EXPONENT, 2>();
    if constexpr (!pipelined<Layout>) {
        wait(signals::kNlActivateDone);
    }
    const uint64_t up = down.held ? Layout::PARTIAL : Layout::UP;
    project_input(weights.up.mantissa, up, {down.reserve ? nullptr : &weights.down, true});
    if constexpr (pipelined<Layout>) {
        wait(signals::kNlActivateDone);
    } else if (!down.reserve) {
        if constexpr (LoadBias) {
            cmd::LoadCmd<cmd::LinearDma<W::DOWN_BIAS_BYTES>>::issue(ctx, weights.down_bias, Bias, S::LOAD_BIAS);
        }
        if constexpr (Layout::WB_ORDER) {
            TileDownFields::load(ctx, weights.down);
        } else {
            load_scales(ctx, weights.down);
        }
    }
    pack_product<Layout>(ctx, rows, down, Layout::WB_ORDER && !full_k && rows > 8);
    if (down.reserve) {
        return;
    }
    if constexpr (Layout::WB_ORDER) {
        TileDownFields::prepare(ctx);
    } else {
        sync::waitAll<S::LOAD_EXPONENT, 2>();
        if constexpr (LoadBias) {
            wait(S::LOAD_BIAS);
        }
    }
    project_full<true, Layout, Prefetched>(ctx, rows + down.held, weights.down.mantissa, Layout::OUTPUT, {}, prefetch...);
}

// Enter after all four RVs have finished their gather. The caller must drain
// the MAC before starting the next gather, which aliases the previous result.
template<bool LoadBias, typename Layout, typename Batch>
HDPL_KEYWORD_DEVICE inline void run_compact(Context &ctx, const Weights &weights, unsigned rows, bool full_k, Batch down) {
    if (!DownBatch{down.reserve, down.held}.valid<Layout>(rows, full_k)) {
        ctx.unsupported("Invalid expert batch size");
        return;
    }
    if (ctx.hartId % 4 == 0) {
        compute_rows<LoadBias, Layout>(ctx, weights, rows, full_k, down);
        if (down.reserve) {
            // The next RVV gather reuses this projection's input.
            device::barrier::rvWaitForSyncCmdDone(ctx);
        } else {
            finish_down(ctx);
        }
    }
    device::barrierForRVsInThisTile(ctx);
}

template<bool LoadBias, typename Layout = Compact>
HDPL_KEYWORD_DEVICE inline void compact(Context &ctx, const Weights &weights, unsigned rows, bool full_k) {
    run_compact<LoadBias, Layout>(ctx, weights, rows, full_k, ImmediateDown{});
}

template<bool LoadBias, typename Layout>
HDPL_KEYWORD_DEVICE inline void compact(Context &ctx, const Weights &weights, unsigned rows, bool full_k, DownBatch down) {
    run_compact<LoadBias, Layout>(ctx, weights, rows, full_k, down);
}
} // namespace tiiny::moe::expert
