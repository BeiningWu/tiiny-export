#pragma once
#include <tiiny/entry.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/te/projection.h>

namespace tiiny::linear {
template<typename Config>
struct Tile {
    using Sm                                 = typename Config::Sm;
    using Shape                              = te::GemmShape<{.rows = Config::Rows, .columns = Config::Columns, .depth = Config::Depth}>;
    static constexpr te::GemmOffsets OFFSETS = {
        .input    = Sm::packed_input,
        .temp     = Sm::temp,
        .slots    = Sm::slot0,
        .metadata = Sm::fields,
    };
    using Layout     = te::GemmPlan<Shape, OFFSETS>;
    using Input      = te::PackInput<Shape::Depth, Layout::Input, Sm::input_staging>;
    using Output     = te::RowOutput<Layout, Config::Parts>;
    using Projection = te::StreamGemm<Layout, Output>;
    using Weights    = te::PackedWeights<Projection>;

    // Each tile owns every fourth row. The two cores fill adjacent row halves.
    static constexpr unsigned ROW_BYTES = Shape::Columns * sizeof(uint16_t);
    using RowTransfer                   = cmd::LocalDma<{.rows = Shape::Rows / 4, .row_bytes = ROW_BYTES, .pitch_bytes = 8 * ROW_BYTES},
                                                        {.rows = Shape::Rows / 4, .row_bytes = ROW_BYTES, .pitch_bytes = ROW_BYTES}>;

    static constexpr unsigned OUTPUT_LINES = Shape::OutputBytes / 64;
    static_assert(Weights::Bytes == Config::WeightBytes);
    static_assert(Shape::Rows % Input::Rows == 0 && Shape::Rows / 4 <= 256);
    static_assert(Sm::slot1 == Sm::slot0 + Shape::SlotBytes && Sm::slot2 == Sm::slot1 + Shape::SlotBytes);
    // RowOutput reclaims the FP16 staging prefix after the final PackInput wait.
    static_assert(Sm::input_staging + Input::Rows * Shape::Depth / 2 <= Layout::Input);
    static_assert(Sm::output + Shape::OutputBytes <= Layout::Input);
    static_assert(Shape::OutputBytes % 64 == 0 && OUTPUT_LINES <= 65536);

    static TK_DEVICE void add_residual(Context &ctx, uint64_t residual_gm) {
        constexpr unsigned VP_UNITS = Shape::OutputBytes / (4 * 16);
        static_assert(Shape::OutputBytes % (4 * 16) == 0 && VP_UNITS <= 65536);
        static_assert(Sm::residual % 64 == 0 && Sm::residual + Shape::OutputBytes <= mem::kSmLimitBytes);
        const uint64_t src          = residual_gm + (ctx.coreId + ctx.tileId * 2) * ROW_BYTES;
        constexpr uint64_t res_sm16 = Sm::residual / 16;
        cmd::LoadCmd<RowTransfer>::issue(ctx, src, res_sm16, signals::kReduceLoadDone);
        sync::wait(signals::kReduceLoadDone);
        constexpr uint64_t out_sm16 = Sm::output / 16;
        constexpr uint64_t chunk    = cmd::linearLayout(VP_UNITS);
        using Vec                   = cmd::VectorCmd;
        Vec::binary<0>(Vec::MaskAdd, out_sm16 + 0 * VP_UNITS, res_sm16 + 0 * VP_UNITS, out_sm16 + 0 * VP_UNITS, chunk, chunk, Vec::FP16,
                       Vec::Sync | (signals::kVectorReduceBase + 0));
        Vec::binary<1>(Vec::MaskAdd, out_sm16 + 1 * VP_UNITS, res_sm16 + 1 * VP_UNITS, out_sm16 + 1 * VP_UNITS, chunk, chunk, Vec::FP16,
                       Vec::Sync | (signals::kVectorReduceBase + 1));
        Vec::binary<2>(Vec::MaskAdd, out_sm16 + 2 * VP_UNITS, res_sm16 + 2 * VP_UNITS, out_sm16 + 2 * VP_UNITS, chunk, chunk, Vec::FP16,
                       Vec::Sync | (signals::kVectorReduceBase + 2));
        Vec::binary<3>(Vec::MaskAdd, out_sm16 + 3 * VP_UNITS, res_sm16 + 3 * VP_UNITS, out_sm16 + 3 * VP_UNITS, chunk, chunk, Vec::FP16,
                       Vec::Sync | (signals::kVectorReduceBase + 3));
        sync::waitAll<signals::kVectorReduceBase, 4>();
    }

    static TK_DEVICE void store(Context &ctx, uint64_t output) {
        const uint64_t dst = output + (ctx.coreId + ctx.tileId * 2) * ROW_BYTES;
        cmd::StoreCmd<RowTransfer>::issue(ctx, Sm::output / 16, dst, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
        feature::sync(ctx);
    }
};
} // namespace tiiny::linear
