#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/te/projection.h>
#include <tiiny/xh2/tile/activation.h>
#include <tiiny/xh2/tile/linear.h>
#include <tiiny/xh2/tile/norm.h>
#include <tiiny/xh2/tile/pack.h>

#include "modulated.h"

namespace tiiny::ffn {
namespace detail {
TK_DEVICE inline void sync_all_cores(Context &ctx) {
    barrier::rvWaitForAllCmd(ctx);
    barrier::alignCmdInAllDevices(ctx, 1, 2);
}
} // namespace detail

// Full 1024-row PostAttention subgraph with an in-kernel active-window loop:
//   residual = hidden + to_out(attended[BHSD -> BSC]) * attention_gate[rows]
//   output   = residual + FFN(RMSNorm2(residual) * scale[rows] + shift[rows]) * gate[rows]
// Loads layer-static modulation tables, norm2 weight and NL LUT once per layer.
template<class Schedule>
struct PostAttention {
    using ModFfn = ModulatedFusedSwiGLU<Schedule>;
    using Cmd    = cmd::VectorCmd;

    static constexpr unsigned Rows       = ModFfn::Rows;
    static constexpr unsigned Hidden     = ModFfn::Hidden;
    static constexpr unsigned Capacity   = Schedule::Capacity;
    static constexpr unsigned MaxWindows = Capacity / Rows;
    static constexpr unsigned Heads      = Schedule::Heads;
    static constexpr unsigned HeadDim    = Schedule::HeadDim;
    static constexpr unsigned AttnDim    = Heads * HeadDim;

    static constexpr bool PaddedToOut     = (Hidden % 512 == 256);
    static constexpr unsigned ToOutShard  = PaddedToOut ? (Hidden + 256) / 2 : Hidden / 2;
    static constexpr unsigned Core1Blocks = PaddedToOut ? (ToOutShard / 256 - 1) : (ToOutShard / 256);

    static_assert(Rows == 1024 && Capacity > 0 && Capacity % Rows == 0);
    static_assert(HeadDim == 128 && Heads > 0 && Heads % 2 == 0 && AttnDim % 1024 == 0);
    static_assert(Hidden % 256 == 0 && ToOutShard % 256 == 0);

    // Persistent top-of-SM arena reserved above ModFfn::ARENA_END across all windows (from Schedule::Sm).
    using Sm                                  = typename Schedule::Sm;
    using PortSlots                           = typename Schedule::PortSlots;
    static constexpr unsigned ATTN_GATE_ADDR  = Sm::AttnGateAddr;
    static constexpr unsigned TOTAL_ARENA_END = Sm::TotalArenaEnd;
    static_assert(ATTN_GATE_ADDR == ModFfn::ARENA_END,
                  "PostAttention ATTN_GATE_ADDR disagrees with ModFfn::ARENA_END");
    static_assert(TOTAL_ARENA_END == ATTN_GATE_ADDR + ModFfn::ModRows * ModFfn::FULL_ROW_BYTES,
                  "PostAttention TOTAL_ARENA_END disagrees with ModFfn layout");
    static_assert(ATTN_GATE_ADDR % 64 == 0 && TOTAL_ARENA_END <= mem::kSmLimitBytes,
                  "PostAttention persistent SM arena exceeds 4 MiB");

    // Phase 1 (to_out GEMM) SM layout, strictly contained within [0 .. ModFfn::ARENA).
    using ToOutShape                           = tiiny::te::GemmShape<{.rows = Rows, .columns = ToOutShard, .depth = AttnDim}>;
    static constexpr unsigned TO_OUT_SCRATCH_0 = Sm::ToOutScratch0;
    static constexpr unsigned TO_OUT_INPUT     = Sm::ToOutInput;
    static constexpr unsigned BLOCK_BYTES      = (Rows / 4) * 256 * sizeof(uint16_t);
    static constexpr unsigned BLOCK_OUT_0      = Sm::BlockOut0;
    static constexpr unsigned BLOCK_HID_0      = Sm::BlockHid0;
    static constexpr unsigned TO_OUT_TEMP      = Sm::ToOutTemp;
    static constexpr unsigned TO_OUT_FIELDS    = Sm::ToOutFields;
    static constexpr unsigned TO_OUT_SLOTS     = Sm::ToOutSlots;
    static constexpr unsigned TO_OUT_SCRATCH_1 = Sm::ToOutScratch1;
    static constexpr unsigned BLOCK_OUT_1      = Sm::BlockOut1;
    static constexpr unsigned BLOCK_HID_1      = Sm::BlockHid1;
    static_assert(TO_OUT_TEMP == BLOCK_HID_0 + BLOCK_BYTES);
    static_assert(TO_OUT_FIELDS == TO_OUT_TEMP + ToOutShape::TempBytes);
    static_assert(TO_OUT_SLOTS == TO_OUT_INPUT + ToOutShape::InputBytes);
    static_assert(TO_OUT_SCRATCH_1 == TO_OUT_SLOTS + ToOutShape::RingBytes);
    static_assert(BLOCK_OUT_1 == TO_OUT_SLOTS + ToOutShape::RingBytes);
    static_assert(BLOCK_HID_1 == BLOCK_OUT_1 + BLOCK_BYTES);

    static_assert(TO_OUT_FIELDS + ToOutShape::FieldBytes <= TO_OUT_INPUT,
                  "PostAttention to_out fields overlap packed input");
    static_assert(TO_OUT_SCRATCH_1 + TO_OUT_INPUT <= ModFfn::ARENA,
                  "PostAttention to_out ping-pong scratch overlaps persistent SM arena");
    static_assert(BLOCK_HID_1 + BLOCK_BYTES <= ModFfn::ARENA,
                  "PostAttention to_out ping-pong output overlaps persistent SM arena");
    static_assert(ToOutShape::Steps == 7 && ToOutShape::Blocks >= 2,
                  "Overlapped to_out schedule expects 7 steps and >=2 blocks");

    using ToOutPlan = tiiny::te::GemmPlan<
        ToOutShape,
        {.input = TO_OUT_INPUT, .temp = TO_OUT_TEMP, .slots = TO_OUT_SLOTS, .metadata = TO_OUT_FIELDS}>;

    struct ToOutContext {
        uint64_t hidden_gm;
        uint64_t output_gm;
        const uint32_t *group_ids;
    };

    using AttendedLoad = cmd::LocalDma<
        {.rows = 256, .row_bytes = 128, .pitch_bytes = 256},
        {.rows = 256, .row_bytes = 128, .pitch_bytes = (AttnDim / 256) * 128}>;
    using BlockDma = cmd::LocalDma<{.rows = Rows / 4, .row_bytes = 512, .pitch_bytes = 4 * ModFfn::FULL_ROW_BYTES}>;

    static constexpr unsigned BLOCK_UNITS = 256 / 8;

    static TK_DEVICE void transfer_to_out(Context &ctx, unsigned block, uint64_t out_addr) {
        if (block >= 2) {
            // Wait for the prior ping-pong SM->GM store before transfer overwrites out_addr.
            sync::wait(signals::kPipelineStoreBase + (block & 1));
            barrier::alignCmdInThisCore(ctx);
        }
        tiiny::tile::transfer_block_256<Rows, ToOutPlan::Temp>(ctx, out_addr);
    }

    struct ToOutOutput {
        static TK_DEVICE void finish_block(Context &ctx, unsigned block, unsigned core_blocks,
                                           const ToOutContext &ep) {
            const unsigned cur      = block & 1;
            const uint64_t out_addr = cur ? BLOCK_OUT_1 : BLOCK_OUT_0;
            const uint64_t hid_addr = cur ? BLOCK_HID_1 : BLOCK_HID_0;
            const uint64_t nxt_hid  = cur ? BLOCK_HID_0 : BLOCK_HID_1;

            sync::wait(signals::kReduceLoadDone);
            if (block + 1 < core_blocks) {
                const unsigned next_col      = ctx.coreId * ToOutShard + (block + 1) * 256;
                const uint64_t next_byte_off = ctx.tileId * ModFfn::FULL_ROW_BYTES + next_col * sizeof(uint16_t);
                cmd::LoadCmd<BlockDma>::issue(ctx, ep.hidden_gm + next_byte_off, nxt_hid / 16,
                                              signals::kReduceLoadDone);
            }

            const unsigned col      = ctx.coreId * ToOutShard + block * 256;
            const uint64_t byte_off = ctx.tileId * ModFfn::FULL_ROW_BYTES + col * sizeof(uint16_t);
            for (unsigned j = 0; j < ModFfn::Groups; ++j) {
                const unsigned g        = ep.group_ids[j];
                const uint64_t gate_row = ATTN_GATE_ADDR / 16 + g * (Hidden / 8) + col / 8;
                const uint64_t off      = j * 16 * BLOCK_UNITS;
                const bool do_sync      = ((j & 3) == 3 || j + 1 == ModFfn::Groups);
                const uint64_t d0       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 0)) : 0ULL;
                const uint64_t d1       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 1)) : 0ULL;
                const uint64_t d2       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 2)) : 0ULL;
                const uint64_t d3       = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 3)) : 0ULL;
                tiiny::tile::gated_add_4rows<0, BLOCK_UNITS>(out_addr / 16 + off + 0 * 4 * BLOCK_UNITS,
                                                             hid_addr / 16 + off + 0 * 4 * BLOCK_UNITS, gate_row, d0);
                tiiny::tile::gated_add_4rows<1, BLOCK_UNITS>(out_addr / 16 + off + 1 * 4 * BLOCK_UNITS,
                                                             hid_addr / 16 + off + 1 * 4 * BLOCK_UNITS, gate_row, d1);
                tiiny::tile::gated_add_4rows<2, BLOCK_UNITS>(out_addr / 16 + off + 2 * 4 * BLOCK_UNITS,
                                                             hid_addr / 16 + off + 2 * 4 * BLOCK_UNITS, gate_row, d2);
                tiiny::tile::gated_add_4rows<3, BLOCK_UNITS>(out_addr / 16 + off + 3 * 4 * BLOCK_UNITS,
                                                             hid_addr / 16 + off + 3 * 4 * BLOCK_UNITS, gate_row, d3);
                if (do_sync) {
                    sync::waitAll<signals::kVectorReduceBase, 4>();
                }
            }
            cmd::StoreCmd<BlockDma>::issue(ctx, out_addr / 16, ep.output_gm + byte_off,
                                           signals::kPipelineStoreBase + cur);
        }

        static TK_DEVICE void move(Context &ctx, unsigned block, uint64_t ctx_addr) {
            const unsigned core_blocks = ctx.coreId == 0 ? (ToOutShard / 256) : Core1Blocks;
            if (block >= core_blocks) {
                return;
            }
            const auto &ep          = *reinterpret_cast<const ToOutContext *>(ctx_addr);
            const uint64_t out_addr = (block & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0;
            transfer_to_out(ctx, block, out_addr);
            finish_block(ctx, block, core_blocks, ep);
        }
    };

    using ToOut        = tiiny::te::StreamGemm<ToOutPlan, ToOutOutput>;
    using ToOutWeights = tiiny::te::PackedWeights<ToOut>;

    template<unsigned Step>
    static TK_DEVICE_INLINE void issue_to_out_step(Context &ctx,
                                                   uint64_t mantissa,
                                                   unsigned block) {
        tiiny::tile::issue_gemm_step<ToOut, Step>(ctx, mantissa, block);
    }

    static TK_DEVICE void project_overlapped_to_out(Context &ctx, typename ToOut::Weights weights,
                                                    const ToOutContext &ep) {
        const unsigned core_blocks = ctx.coreId == 0 ? (ToOutShard / 256) : Core1Blocks;
        sync::wait(signals::kParamLoadDone);
        for (unsigned block = 0; block < ToOutShape::Blocks; ++block) {
            barrier::alignCmdInThisCore(ctx);
            ToOut::template Batch<1>::fetch(ctx, weights.mantissa, block);
            ToOut::template Batch<0>::stage(ctx, block);
            if (block) {
                sync::wait(signals::kTensorDone);
                if (block - 1 < core_blocks) {
                    transfer_to_out(ctx, block - 1, ((block - 1) & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0);
                }
            }
            constexpr tiiny::te::ProjectionConfig PROJECTION{
                .rows         = ToOutShape::Rows,
                .groups       = ToOutShape::Groups,
                .input        = ToOutPlan::Input,
                .temp         = ToOutPlan::Temp,
                .single_macro = ToOut::SingleMacro,
            };
            tiiny::te::issueProjection<PROJECTION, 0>(block);

            issue_to_out_step<1>(ctx, weights.mantissa, block);
            if (block && block - 1 < core_blocks) {
                ToOutOutput::finish_block(ctx, block - 1, core_blocks, ep);
            }
            issue_to_out_step<2>(ctx, weights.mantissa, block);
            issue_to_out_step<3>(ctx, weights.mantissa, block);
            issue_to_out_step<4>(ctx, weights.mantissa, block);
            issue_to_out_step<5>(ctx, weights.mantissa, block);
            issue_to_out_step<6>(ctx, weights.mantissa, block);
        }
        sync::wait(signals::kTensorDone);
        const unsigned last = ToOutShape::Blocks - 1;
        if (last < core_blocks) {
            transfer_to_out(ctx, last, (last & 1) ? BLOCK_OUT_1 : BLOCK_OUT_0);
            ToOutOutput::finish_block(ctx, last, core_blocks, ep);
        }
        if (core_blocks >= 2) {
            sync::waitAll<signals::kPipelineStoreBase, 2>();
        } else if (core_blocks == 1) {
            sync::wait(signals::kPipelineStoreBase);
        }
    }

    // Gather one 256-row BHSD slice into a 4-tile 256C FP16 staging buffer.
    // Tile 0..3 owns (h % 2, col_half) of each 256-channel head pair.
    static TK_DEVICE void load_attended_chunk(Context &ctx, uint64_t attended_gm, unsigned row_origin,
                                              unsigned row, unsigned scratch_addr) {
        constexpr unsigned HeadPairs = AttnDim / 256;
        for (unsigned g = 0; g < HeadPairs; g += 7) {
            const unsigned count = (g + 7 <= HeadPairs) ? 7 : (HeadPairs - g);
            for (unsigned k = 0; k < count; ++k) {
                const unsigned h = 2 * (g + k) + (ctx.tileId >> 1);
                const uint64_t gm =
                    attended_gm + (uint64_t(h) * Capacity + row_origin + row) * 256ULL + (ctx.tileId & 1) * 128ULL;
                cmd::LoadCmd<AttendedLoad>::issue(ctx, gm, (scratch_addr + (g + k) * 128) / 16,
                                                  signals::kPipelineLoadBase + k);
            }
            for (unsigned k = 0; k < count; ++k) {
                sync::wait(signals::kPipelineLoadBase + k);
            }
        }
    }

    static TK_DEVICE void run(Context &ctx, float eps) {
        if (ctx.hartId % 4 || !tiiny::feature::packSupported(ctx)) {
            return;
        }
        const uint64_t hidden_gm      = ctx.variableMemSpaces[PortSlots::Hidden];
        const uint64_t attended_gm    = ctx.variableMemSpaces[PortSlots::Attended];
        const uint64_t rows_gm        = ctx.variableMemSpaces[PortSlots::Rows];
        const uint64_t attn_gate_gm   = ctx.variableMemSpaces[PortSlots::AttnGate];
        const uint64_t shift_gm       = ctx.variableMemSpaces[PortSlots::Shift];
        const uint64_t scale_gm       = ctx.variableMemSpaces[PortSlots::Scale];
        const uint64_t gate_gm        = ctx.variableMemSpaces[PortSlots::Gate];
        const uint64_t active_gm      = ctx.variableMemSpaces[PortSlots::Active];
        const uint64_t to_out_weights = ctx.variableMemSpaces[PortSlots::ToOut];
        const uint64_t norm_w_gm      = ctx.variableMemSpaces[PortSlots::NormWeight];
        const uint64_t gate_weights   = ctx.variableMemSpaces[PortSlots::GateWeight];
        const uint64_t up_weights     = ctx.variableMemSpaces[PortSlots::UpWeight];
        const uint64_t down_weights   = ctx.variableMemSpaces[PortSlots::DownWeight];
        const uint64_t output_gm      = ctx.variableMemSpaces[PortSlots::Output];

        uint32_t active_val = 0;
        using ActiveLoad    = cmd::LinearDma<64>;
        cmd::LoadCmd<ActiveLoad>::issue(ctx, active_gm, ModFfn::ROWS_ADDR / 16, signals::kParamLoadDone);
        sync::wait(signals::kParamLoadDone);
        barrier::rvWaitForSyncCmdDone(ctx);
        tiiny::tile::scalar::read_groups(ModFfn::ROWS_ADDR, &active_val, 1);
        barrier::rvWaitForRvvDone(ctx);

        const int32_t signed_active = static_cast<int32_t>(active_val);
        const unsigned windows      = signed_active > 0 ? ((static_cast<unsigned>(signed_active) - 1) / Rows + 1) : 0;
        const unsigned num_windows  = windows < MaxWindows ? windows : MaxWindows;
        if (num_windows == 0) {
            return;
        }

        ModFfn::issue_static_metadata(ctx, shift_gm, scale_gm, gate_gm, norm_w_gm);
        cmd::LoadCmd<typename ModFfn::GateLoad>::issue(ctx, attn_gate_gm, ATTN_GATE_ADDR / 16,
                                                       signals::kPipelineLoadBase + 4);
        tiiny::nl::loadTable(ctx);
        sync::waitAll<signals::kPipelineLoadBase, 5>();
        sync::wait(signals::kNlTableDone);

        uint32_t group_ids[ModFfn::Groups];
        for (unsigned w = 0; w < num_windows; ++w) {
            const unsigned row_origin = w * Rows;
            const uint64_t hidden_win = hidden_gm + uint64_t(row_origin) * ModFfn::FULL_ROW_BYTES;
            const uint64_t output_win = output_gm + uint64_t(row_origin) * ModFfn::FULL_ROW_BYTES;
            ModFfn::load_window_groups(ctx, rows_gm + uint64_t(w) * 256ULL, group_ids);

            ToOut::initialize(ctx, ToOutWeights::zeros(to_out_weights));
            load_attended_chunk(ctx, attended_gm, row_origin, 0, TO_OUT_SCRATCH_0);
            const uint64_t hid0_gm =
                hidden_win + ctx.tileId * ModFfn::FULL_ROW_BYTES + (ctx.coreId * ToOutShard) * sizeof(uint16_t);
            const auto to_out_w = ToOutWeights::at(ctx, to_out_weights);
            for (unsigned b = 0; b < 4; ++b) {
                const unsigned cur_scratch = (b & 1) ? TO_OUT_SCRATCH_1 : TO_OUT_SCRATCH_0;
                const unsigned nxt_scratch = (b & 1) ? TO_OUT_SCRATCH_0 : TO_OUT_SCRATCH_1;
                const unsigned dst_pack    = TO_OUT_INPUT + b * 256 * AttnDim / 4;
                if (ctx.compatVersion >= 2) {
                    tiiny::tile::pack256C_vp4_issue<256, AttnDim>(cur_scratch, dst_pack);
                    if (b + 1 < 4) {
                        load_attended_chunk(ctx, attended_gm, row_origin, (b + 1) * 256, nxt_scratch);
                    } else {
                        ToOut::template prime<true>(ctx, to_out_w);
                        cmd::LoadCmd<BlockDma>::issue(ctx, hid0_gm, BLOCK_HID_0 / 16, signals::kReduceLoadDone);
                    }
                    tiiny::tile::pack256C_vp4_wait();
                } else {
                    feature::pack256C<256, AttnDim>(ctx, cur_scratch, dst_pack);
                    feature::sync(ctx);
                    if (b + 1 < 4) {
                        load_attended_chunk(ctx, attended_gm, row_origin, (b + 1) * 256, nxt_scratch);
                    } else {
                        ToOut::template prime<true>(ctx, to_out_w);
                        cmd::LoadCmd<BlockDma>::issue(ctx, hid0_gm, BLOCK_HID_0 / 16, signals::kReduceLoadDone);
                    }
                }
            }
            barrier::alignCmdInThisCore(ctx);
            ToOutContext ep{hidden_win, output_win, group_ids};
            project_overlapped_to_out(ctx, to_out_w, ep);
            detail::sync_all_cores(ctx);

            ModFfn::run_ffn_window(ctx, output_win, output_win, gate_weights, up_weights, down_weights, group_ids, eps,
                                   /*load_nl_table=*/false);
            if (w + 1 < num_windows) {
                detail::sync_all_cores(ctx);
            }
        }
    }
};
} // namespace tiiny::ffn
