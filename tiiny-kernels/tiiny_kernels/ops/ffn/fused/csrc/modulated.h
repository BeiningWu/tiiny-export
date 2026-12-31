#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_layout.h>
#include <tiiny/xh2/tile/activation.h>
#include <tiiny/xh2/tile/norm.h>
#include <tiiny/xh2/tile/pack.h>

#include "pipeline.h"

namespace tiiny::ffn {
// Fuses RMSNorm + AdaLN(scale, shift) + Pack256C -> FusedSwiGLU -> Residual + Gate.
// Reuses the top-of-SM arena above Down::Input with zero intermediate DDR traffic.
template<class Schedule>
struct ModulatedFusedSwiGLU {
    using Ffn         = FusedSwiGLU<Schedule>;
    using Layout      = typename Ffn::Layout;
    using Pair        = typename Ffn::Pair;
    using Down        = typename Ffn::Down;
    using PairWeights = typename Ffn::PairWeights;
    using DownWeights = typename Ffn::DownWeights;
    using Input       = typename Ffn::Input;
    using Gather      = typename Ffn::Gather;
    using Reduction   = typename Layout::Reduction;
    using Cmd         = cmd::VectorCmd;
    using SmCmd       = cmd::SmDmaCmd;

    static constexpr unsigned Rows        = Layout::Rows;
    static constexpr unsigned Hidden      = Layout::Hidden;
    static constexpr unsigned Shard       = Layout::Shard;
    static constexpr unsigned Stripe      = Layout::Stripe;
    static constexpr unsigned DownStripe  = Layout::DownStripe;
    static constexpr unsigned ModRows     = Schedule::ModRows;
    static constexpr unsigned GroupTokens = Schedule::GroupTokens;
    static constexpr unsigned Groups      = Rows / GroupTokens;
    static constexpr unsigned BatchRows   = 256;

    static_assert(Rows == 1024 && Rows % BatchRows == 0 && Rows % GroupTokens == 0);
    static_assert(Groups <= 16 && GroupTokens == 64);
    static_assert(Hidden % 256 == 0 && DownStripe % 256 == 0 && Hidden % DownStripe == 0);
    static_assert(Schedule::exchange == Exchange::SM);

    static constexpr unsigned TILE_HIDDEN    = Hidden / 4;
    static constexpr unsigned TILE_ROW_BYTES = TILE_HIDDEN * sizeof(uint16_t);
    static constexpr unsigned FULL_ROW_BYTES = Hidden * sizeof(uint16_t);
    static constexpr unsigned TILE_UNITS     = TILE_HIDDEN / 8;
    static constexpr unsigned DOWN_UNITS     = DownStripe / 8;
    static constexpr unsigned PARTIAL_TILE   = BatchRows * 64;
    static constexpr unsigned PARTIAL_WORDS  = PARTIAL_TILE / 16;

    using Sm                               = typename Schedule::Sm;
    static constexpr unsigned PARTIAL_ADDR = Sm::norm_partial;
    static constexpr unsigned ARENA        = Layout::Down::Input + Layout::DownShape::InputBytes;
    static constexpr unsigned ROWS_ADDR    = Sm::row_ids;
    static constexpr unsigned GATE_ADDR    = Sm::mod_gate;
    static constexpr unsigned NORM_W_ADDR  = Sm::norm_weight;
    static constexpr unsigned SCALE_ADDR   = Sm::scale;
    static constexpr unsigned SHIFT_ADDR   = Sm::shift;
    static constexpr unsigned ARENA_END    = SHIFT_ADDR + ModRows * TILE_ROW_BYTES;

    // The partial buffer aliases the first bytes of Down input only during normalization.
    static_assert(PARTIAL_ADDR == Layout::Down::Input && ROWS_ADDR >= ARENA);
    static_assert(GATE_ADDR >= ROWS_ADDR + 256 && NORM_W_ADDR >= GATE_ADDR + ModRows * FULL_ROW_BYTES);
    static_assert(SCALE_ADDR >= NORM_W_ADDR + TILE_ROW_BYTES && SHIFT_ADDR >= SCALE_ADDR + ModRows * TILE_ROW_BYTES);
    static_assert(Layout::Gate + BatchRows * TILE_ROW_BYTES <= PARTIAL_ADDR,
                  "ModulatedFusedSwiGLU norm scratch overlaps PARTIAL_ADDR");
    static_assert(PARTIAL_ADDR + 4 * PARTIAL_TILE <= ARENA,
                  "ModulatedFusedSwiGLU PARTIAL_ADDR exceeds Down::Input");
    static_assert((ROWS_ADDR | GATE_ADDR | NORM_W_ADDR | SCALE_ADDR | SHIFT_ADDR | PARTIAL_ADDR) % 64 == 0);
    static_assert(ARENA_END <= mem::kSmLimitBytes, "ModulatedFusedSwiGLU SM arena exceeds 4 MiB");

    using RowsLoad  = cmd::LinearDma<256>;
    using GateLoad  = cmd::LinearDma<ModRows * FULL_ROW_BYTES>;
    using NormLoad  = cmd::LocalDma<{.rows = Hidden / 256, .row_bytes = 128, .pitch_bytes = 512}>;
    using ModLoad   = cmd::LocalDma<{.rows = ModRows * (Hidden / 256), .row_bytes = 128, .pitch_bytes = 512}>;
    using ResStripe = cmd::LocalDma<{.rows = Rows / 8, .row_bytes = DownStripe * 2, .pitch_bytes = 4 * FULL_ROW_BYTES}>;

    using NormTile = tiiny::tile::RmsNormAdaLn<{
        .rows              = Rows,
        .hidden            = Hidden,
        .group_tokens      = GroupTokens,
        .scratch_addr      = Sm::input_staging,
        .partial_addr      = PARTIAL_ADDR,
        .packed_input_addr = Sm::packed_input,
        .norm_w_addr       = NORM_W_ADDR,
        .scale_addr        = SCALE_ADDR,
        .shift_addr        = SHIFT_ADDR,
        .mod_rows          = ModRows,
    }>;

    static TK_DEVICE void issue_static_metadata(Context &ctx, uint64_t shift_gm, uint64_t scale_gm,
                                                uint64_t gate_gm, uint64_t norm_w_gm) {
        cmd::LoadCmd<GateLoad>::issue(ctx, gate_gm, GATE_ADDR / 16, signals::kPipelineLoadBase + 0);
        cmd::LoadCmd<NormLoad>::issue(ctx, norm_w_gm + ctx.tileId * 128, NORM_W_ADDR / 16,
                                      signals::kPipelineLoadBase + 1);
        cmd::LoadCmd<ModLoad>::issue(ctx, scale_gm + ctx.tileId * 128, SCALE_ADDR / 16,
                                     signals::kPipelineLoadBase + 2);
        cmd::LoadCmd<ModLoad>::issue(ctx, shift_gm + ctx.tileId * 128, SHIFT_ADDR / 16,
                                     signals::kPipelineLoadBase + 3);
    }

    static TK_DEVICE void load_static_metadata(Context &ctx, uint64_t shift_gm, uint64_t scale_gm,
                                               uint64_t gate_gm, uint64_t norm_w_gm) {
        issue_static_metadata(ctx, shift_gm, scale_gm, gate_gm, norm_w_gm);
        sync::waitAll<signals::kPipelineLoadBase, 4>();
    }

    static TK_DEVICE void load_window_groups(Context &ctx, uint64_t rows_gm, uint32_t *group_ids) {
        cmd::LoadCmd<RowsLoad>::issue(ctx, rows_gm, ROWS_ADDR / 16, signals::kParamLoadDone);
        sync::wait(signals::kParamLoadDone);
        barrier::rvWaitForSyncCmdDone(ctx);
        tiiny::tile::scalar::read_groups(ROWS_ADDR, group_ids, Groups);
        barrier::rvWaitForRvvDone(ctx);
    }

    static TK_DEVICE void load_metadata(Context &ctx, uint64_t rows_gm, uint64_t shift_gm, uint64_t scale_gm,
                                        uint64_t gate_gm, uint64_t norm_w_gm, uint32_t *group_ids) {
        load_static_metadata(ctx, shift_gm, scale_gm, gate_gm, norm_w_gm);
        load_window_groups(ctx, rows_gm, group_ids);
    }

    static TK_DEVICE void normalize_and_pack(Context &ctx, uint64_t residual_gm, const uint32_t *group_ids,
                                             float eps) {
        NormTile::normalize_and_pack(ctx, residual_gm, group_ids, eps);
    }

    static TK_DEVICE void run_ffn_window(Context &ctx, uint64_t residual_gm, uint64_t output_gm,
                                         uint64_t gate_weights, uint64_t up_weights, uint64_t down_weights,
                                         const uint32_t *group_ids, float eps, bool load_nl_table = true) {
        normalize_and_pack(ctx, residual_gm, group_ids, eps);

        Pair::initialize(ctx, PairWeights::zeros(gate_weights));
        if (load_nl_table) {
            tiiny::nl::loadTable(ctx);
            sync::wait(signals::kNlTableDone);
        }
        for (unsigned col = 0; col < Shard; col += Stripe) {
            Ffn::projectPair(ctx, gate_weights, up_weights, col);
            if (Schedule::prefetch == Prefetch::BeforePack && col + Stripe == Shard) {
                Ffn::prepareDown(ctx, down_weights);
            }
            tiiny::tile::pack256C_fast<Rows, Stripe>(ctx, Layout::Gate, Layout::Packed);
            if (Schedule::prefetch == Prefetch::BeforeGather && col + Stripe == Shard) {
                Ffn::prepareDown(ctx, down_weights);
            }
            Gather::gather(ctx, col);
        }

        for (unsigned col = 0; col < Hidden; col += DownStripe) {
            if (col == 0) {
                if constexpr (!Ffn::Early) {
                    Ffn::prepareDown(ctx, down_weights);
                }
                Down::template compute<Ffn::Early>(ctx, DownWeights::at(ctx, down_weights, 0), Sm::down / 16);
            } else {
                Down::template compute<true>(ctx, DownWeights::at(ctx, down_weights, col), Sm::down / 16);
            }
            if (col + DownStripe < Hidden) {
                Down::template prime<true>(ctx, DownWeights::at(ctx, down_weights, col + DownStripe));
            }
            Down::drain(ctx, Sm::down / 16);
            const uint64_t local      = Reduction::exchange_and_add(ctx, output_gm);
            const uint64_t row_offset = (ctx.coreId * (Rows / 2) + ctx.tileId) * FULL_ROW_BYTES + col * sizeof(uint16_t);
            cmd::LoadCmd<ResStripe>::issue(ctx, residual_gm + row_offset, Reduction::Peer / 16,
                                           signals::kReduceLoadDone);
            sync::wait(signals::kReduceLoadDone);
            for (unsigned j = 0; j < Groups / 2; ++j) {
                const unsigned g        = group_ids[ctx.coreId * (Groups / 2) + j];
                const uint64_t gate_row = GATE_ADDR / 16 + g * (Hidden / 8) + col / 8;
                const uint64_t off      = j * 16 * DOWN_UNITS;
                const bool do_sync      = ((j & 3) == 3 || j + 1 == Groups / 2);
                const uint64_t d0       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 0)) : 0ULL;
                const uint64_t d1       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 1)) : 0ULL;
                const uint64_t d2       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 2)) : 0ULL;
                const uint64_t d3       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 3)) : 0ULL;
                tiiny::tile::gated_add_4rows<0, DOWN_UNITS>(local + off + 0 * 4 * DOWN_UNITS,
                                                            Reduction::Peer / 16 + off + 0 * 4 * DOWN_UNITS, gate_row,
                                                            d0);
                tiiny::tile::gated_add_4rows<1, DOWN_UNITS>(local + off + 1 * 4 * DOWN_UNITS,
                                                            Reduction::Peer / 16 + off + 1 * 4 * DOWN_UNITS, gate_row,
                                                            d1);
                tiiny::tile::gated_add_4rows<2, DOWN_UNITS>(local + off + 2 * 4 * DOWN_UNITS,
                                                            Reduction::Peer / 16 + off + 2 * 4 * DOWN_UNITS, gate_row,
                                                            d2);
                tiiny::tile::gated_add_4rows<3, DOWN_UNITS>(local + off + 3 * 4 * DOWN_UNITS,
                                                            Reduction::Peer / 16 + off + 3 * 4 * DOWN_UNITS, gate_row,
                                                            d3);
                if (do_sync) {
                    sync::waitAll<signals::kVectorReduceBase, 4>();
                }
            }
            cmd::StoreCmd<ResStripe>::issue(ctx, local, output_gm + row_offset, signals::kStoreDone);
            sync::wait(signals::kStoreDone);
            feature::sync(ctx);
        }
    }

    static TK_DEVICE void run(Context &ctx, float eps) {
        if (ctx.hartId % 4 || !tiiny::feature::packSupported(ctx)) {
            return;
        }
        using Ports                 = typename Schedule::PortSlots;
        const uint64_t residual_gm  = ctx.variableMemSpaces[Ports::Hidden];
        const uint64_t rows_gm      = ctx.variableMemSpaces[Ports::Rows];
        const uint64_t shift_gm     = ctx.variableMemSpaces[Ports::Shift];
        const uint64_t scale_gm     = ctx.variableMemSpaces[Ports::Scale];
        const uint64_t gate_gm      = ctx.variableMemSpaces[Ports::Gate];
        const uint64_t norm_w_gm    = ctx.variableMemSpaces[Ports::NormWeight];
        const uint64_t gate_weights = ctx.variableMemSpaces[Ports::GateWeight];
        const uint64_t up_weights   = ctx.variableMemSpaces[Ports::UpWeight];
        const uint64_t down_weights = ctx.variableMemSpaces[Ports::DownWeight];
        const uint64_t output_gm    = ctx.variableMemSpaces[Ports::Output];

        uint32_t group_ids[Groups];
        load_metadata(ctx, rows_gm, shift_gm, scale_gm, gate_gm, norm_w_gm, group_ids);
        run_ffn_window(ctx, residual_gm, output_gm, gate_weights, up_weights, down_weights, group_ids, eps, true);
    }
};
} // namespace tiiny::ffn
