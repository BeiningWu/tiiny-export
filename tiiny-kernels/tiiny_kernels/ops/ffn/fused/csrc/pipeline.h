#pragma once
#include <tiiny/entry.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/te/projection.h>

#include "gather.h"
#include "layout.h"
#include "product.h"

namespace tiiny::ffn {
template<class Schedule>
struct FusedSwiGLU {
    using Layout                   = SwiGLULayout<Schedule>;
    static constexpr unsigned Rows = Layout::Rows, Stripe = Layout::Stripe, Shard = Layout::Shard;
    static constexpr unsigned DownStripe = Layout::DownStripe;
    static constexpr bool Early          = Schedule::prefetch != Prefetch::AfterGather;
    using Sm                             = typename Schedule::Sm;
    using Input                          = te::PackInput<Layout::Hidden, Sm::packed_input, Sm::input_staging>;
    using PairLayout                     = typename Layout::Pair;
    using DownLayout                     = typename Layout::Down;

    struct PairOutput {
        static TK_DEVICE void move(Context &ctx, unsigned block, uint64_t output) {
            barrier::alignCmdInThisCore(ctx);
            te::RowOutput<PairLayout, Schedule::GateParts>::move(ctx, block, output);
        }
    };

    using Pair        = te::StreamGemm<PairLayout, PairOutput>;
    using Down        = te::StreamGemm<DownLayout, te::RowOutput<DownLayout, Schedule::DownParts>>;
    using PairWeights = te::PackedWeights<Pair, Shard / Stripe>;
    using DownWeights = te::PackedWeights<Down, Layout::Hidden / DownStripe>;
    using Product     = SiluProduct<Layout::Gate / 16, Layout::Bytes, Layout::Bytes / 16>;
    using Gather      = GatherProduct<Rows, Stripe, Shard, Layout::Packed, DownLayout::Input>;

    static TK_DEVICE void projectPair(Context &ctx, uint64_t gate_weights, uint64_t up_weights, unsigned col) {
        constexpr uint64_t gate = Layout::Gate / 16, up = Layout::Up / 16;
        const auto first  = PairWeights::at(ctx, gate_weights, col);
        const auto second = PairWeights::at(ctx, up_weights, col);
        Pair::prime(ctx, first);
        Pair::compute(ctx, first, gate);
        Pair::template prime<true>(ctx, second);
        Pair::drain(ctx, gate);
        Product::activate();
        Pair::template compute<true>(ctx, second, up);
        Pair::drain(ctx, up);
        tiiny::sync::wait(tiiny::signals::kNlActivateDone);
        Product::template multiply<0>(gate, up);
        Product::template multiply<1>(gate, up);
        Product::template multiply<2>(gate, up);
        Product::template multiply<3>(gate, up);
        tiiny::sync::waitAll<tiiny::signals::kVectorReduceBase, 4>();
    }

    static TK_DEVICE void packProduct(Context &ctx) {
        feature::pack256C<Rows, Stripe>(ctx, Layout::Gate, Layout::Packed);
        feature::sync(ctx);
    }

    static TK_DEVICE void prepareDown(Context &ctx, uint64_t base) {
        // Full Down steps overwrite the live bytes and preserve the two 4 KiB zero gaps.
        if constexpr (Schedule::slots != Slots::Reuse) {
            Down::initialize(ctx, DownWeights::zeros(base));
        }
        Down::template prime<Early>(ctx, DownWeights::at(ctx, base));
    }

    static TK_DEVICE void run(Context &ctx) {
        if (ctx.hartId % 4 || !tiiny::feature::packSupported(ctx)) {
            return;
        }
        using Ports                 = typename Schedule::PortSlots;
        const uint64_t gate_weights = ctx.variableMemSpaces[Ports::GateWeight];
        uint64_t up_weights, down;
        if constexpr (Schedule::SplitWeights) {
            up_weights = ctx.variableMemSpaces[Ports::UpWeight];
            down       = ctx.variableMemSpaces[Ports::DownWeight];
        } else {
            up_weights = gate_weights + PairWeights::Bytes;
            down       = gate_weights + 2 * PairWeights::Bytes;
        }
        const uint64_t output = ctx.variableMemSpaces[Ports::Output];
        Input::template load<Rows>(ctx, ctx.variableMemSpaces[Ports::Hidden]);
        Pair::initialize(ctx, PairWeights::zeros(gate_weights));
        tiiny::nl::loadTable(ctx);
        tiiny::sync::wait(tiiny::signals::kNlTableDone);
        for (unsigned col = 0; col < Shard; col += Stripe) {
            projectPair(ctx, gate_weights, up_weights, col);
            if (Schedule::prefetch == Prefetch::BeforePack && col + Stripe == Shard) {
                prepareDown(ctx, down);
            }
            packProduct(ctx);
            if (Schedule::prefetch == Prefetch::BeforeGather && col + Stripe == Shard) {
                prepareDown(ctx, down);
            }
            Gather::gather(ctx, col);
        }
        for (unsigned col = 0; col < Layout::Hidden; col += DownStripe) {
            if (col == 0) {
                if constexpr (!Early) {
                    prepareDown(ctx, down);
                }
                Down::template compute<Early>(ctx, DownWeights::at(ctx, down, 0), Sm::down / 16);
            } else {
                Down::prime(ctx, DownWeights::at(ctx, down, col));
                Down::compute(ctx, DownWeights::at(ctx, down, col), Sm::down / 16);
            }
            Down::drain(ctx, Sm::down / 16);
            Layout::Reduction::reduce(ctx, output, col);
        }
    }
};
} // namespace tiiny::ffn
