#pragma once
// Shared helpers for dual-core head-sharded fused W4 whole attention:
// - W4 K-sliced O-projection (reuses w4_project.h staging/WB/async-scatter)
// - 4-VP batched QK(V)-Norm + RoPE (reuses w4_qkv_rope.h)
// - D=256 FP16 sliding/causal GQA FlashAttention (reuses gqa_sliding primitives)
// - D=128 FP16/G32E8 causal GQA FlashAttention (reuses tiled/tensor.h W64C K=2 & C64C K=4/16 encodings)
#include <cstdint>
#include "rms_norm.h"
#include "w4_project.h"
#include "w4_qkv_rope.h"
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

namespace tiiny::attn::fused_w4 {
using sync::wait;
using Copy    = cmd::SmDmaCmd;
namespace mg  = tiiny::moe::generic;
namespace llm = tiiny::llm;
namespace qw4 = tiiny::qkv::w4;

template<typename Config>
struct AttnGeom {
    static constexpr unsigned ROWS               = Config::Rows;
    static constexpr unsigned Q_TILE             = Config::QTile;
    static constexpr unsigned REAL_Q_ROWS        = Config::RealQRows;
    static constexpr unsigned Q_ROWS             = Config::QRows;
    static constexpr unsigned PER_TILE           = Q_ROWS / 4;
    static constexpr unsigned CTX_LEN            = Config::ContextLength;
    static constexpr unsigned WIN_LEN            = Config::SlidingWindow;
    static constexpr unsigned MASK_LEN           = Config::AlignedMaskLen;
    static constexpr unsigned HIDDEN             = Config::HiddenSize;
    static constexpr unsigned HEADS_Q            = Config::NumHeads;
    static constexpr unsigned HEADS_KV           = Config::NumKvHeads;
    static constexpr unsigned GROUP_SIZE         = Config::GroupSize;
    static constexpr unsigned CORE_HQ            = HEADS_Q / 2;
    static constexpr unsigned CORE_HKV           = HEADS_KV / 2;
    static constexpr unsigned D                  = Config::HeadDim;
    static constexpr unsigned K_GROUPS           = HIDDEN / 64;
    static constexpr unsigned O_K_GM             = (HEADS_Q * D) / 64;
    static constexpr unsigned O_K_LOCAL          = (CORE_HQ * D) / 64;
    static constexpr unsigned O_N_BLOCKS         = HIDDEN / 256;
    static constexpr unsigned O_B128_TOT         = HIDDEN / 128;
    static constexpr unsigned Q_BLOCKS           = (CORE_HQ * D) / 256;
    static constexpr unsigned KV_BLOCKS          = (CORE_HKV * D) / 256;
    static constexpr unsigned Q_B128_TOT         = (HEADS_Q * D) / 128;
    static constexpr unsigned KV_B128_TOT        = (HEADS_KV * D) / 128;
    static constexpr unsigned Q_ROW_W            = (CORE_HQ * D) / 32;
    static constexpr unsigned KV_ROW_W           = (CORE_HKV * D) / 32;
    static constexpr unsigned H_ROW_W            = HIDDEN / 32;
    static constexpr unsigned H_ROW_B            = H_ROW_W * 16;
    static constexpr unsigned IN_W               = HIDDEN / 64;
    static constexpr unsigned O_IN_W             = (CORE_HQ * D) / 64;
    static constexpr unsigned D_TILE_E           = D / 4;
    static constexpr unsigned D_TILE_B           = D_TILE_E * 2;  // 64 for D=128, 128 for D=256
    static constexpr unsigned D_TILE_W           = D_TILE_B / 16; // 4 for D=128, 8 for D=256
    static constexpr unsigned D_G32_W            = D_TILE_E / 16; // 2 for D=128, 4 for D=256
    static constexpr unsigned D_STRIDE_B         = D * 2;
    static constexpr unsigned SM_WORD            = 16;
    static constexpr unsigned GM_LINE            = 64;
    static constexpr unsigned WEIGHT_BITS        = mg::WeightBitsOf<Config>::value;
    static constexpr unsigned GROUP_GM_BYTES     = 256u * WEIGHT_BITS;
    static constexpr unsigned GROUP_GM_LINES     = 4u * WEIGHT_BITS;
    static constexpr unsigned ROUTER_WEIGHT_BITS = Config::RouterWeightBits;
    static constexpr unsigned ROUTER_GM_BYTES    = 256u * ROUTER_WEIGHT_BITS;
    static constexpr unsigned ROUTER_GM_LINES    = 4u * ROUTER_WEIGHT_BITS;
    static constexpr unsigned K_TILE             = 256;
    static constexpr unsigned SEG_BLOCKS         = Config::SegBlocks;
    static constexpr unsigned SEG_LANE_W         = SEG_BLOCKS * 512;
    static constexpr unsigned BANK_HEIGHT        = 192;

    static constexpr unsigned FIELDS_WORDS = 72 * 1024 / SM_WORD;
    static constexpr unsigned SLOT_WORDS   = FIELDS_WORDS + 4 * (1152 / SM_WORD);

    static_assert(D == 128 || D == 256);
    static_assert(O_K_LOCAL == 32 && O_K_GM == 64);
    static_assert(Q_ROWS % 4 == 0);
};

// Bridge adapter so w4_project.h / w4_qkv_rope.h helpers work cleanly on FusedW4Attn Config.
template<typename Config, unsigned Width>
struct QkvAdapter {
    using A                                      = AttnGeom<Config>;
    static constexpr unsigned Rows               = A::ROWS;
    static constexpr unsigned TileRows           = A::ROWS;
    static constexpr unsigned ContextLength      = A::CTX_LEN;
    static constexpr unsigned HiddenSize         = A::HIDDEN;
    static constexpr unsigned IntermediateSize   = Width;
    static constexpr unsigned PaddedIntermediate = Width;
    static constexpr unsigned NumHeads           = A::HEADS_Q;
    static constexpr unsigned NumKvHeads         = A::HEADS_KV;
    static constexpr unsigned HeadDim            = A::D;
    static constexpr unsigned NumExperts         = 1;
    static constexpr unsigned Capacity           = A::ROWS;
    static constexpr unsigned NormBatchHeads     = Config::NormBatchHeads;
    static constexpr unsigned ScaleBufBytes      = Config::ScaleBufBytes;
    static constexpr unsigned ParamsBufBytes     = Config::ParamsBufBytes;
    static constexpr unsigned ScaleTailBytes     = Config::ScaleTailBytes;
    static constexpr unsigned ParamsTailBytes    = Config::ParamsTailBytes;
    static constexpr unsigned WeightBits         = A::WEIGHT_BITS;
    static constexpr bool DoublePartial          = Config::DoublePartial;
    using Sm                                     = typename Config::Sm;
};

// Signal IDs strictly disjoint from mg::Signals (55..66, 163..189, 210..211, 227..238) and
// signals::kVectorReduceBase (110..113), kNlTableDone (210), kTensorDone (7).
namespace done {
constexpr unsigned WEIGHT    = 68; // 24: 68..91 (supports chunks<=3 broadcast or chunks<=6 local)
constexpr unsigned KEYS      = 96;
constexpr unsigned VALUES    = 97;
constexpr unsigned KEY_LANES = 98;
constexpr unsigned VAL_LANES = 99;
constexpr unsigned QUERY     = 100;
constexpr unsigned MASK      = 101;
constexpr unsigned RESULT    = 102;
constexpr unsigned TRANSPOSE = 112; // 4: 112..115 (only used during attn phase)
constexpr unsigned EXCHANGE  = 120; // 4: 120..123
constexpr unsigned BIAS      = 128; // 4: 128..131
constexpr unsigned ROW0      = 156; // 4: 156..159
constexpr unsigned KV_IO     = 160; // 2: 160..161
constexpr unsigned REDUCE_L  = signals::kReduceLoadDone;
constexpr unsigned REDUCE_S  = signals::kStoreDone;
} // namespace done

TK_DEVICE_INLINE void fence4(Context &ctx) {
    sync::command_barrier_4t(ctx);
}

// Pack 128C FP16 [Rows, Width] -> 256C -> G32E8 in Sm::input (uses dst_tmp of size >= Rows * (Width/2) bytes).
template<typename Config, unsigned Width>
TK_DEVICE inline void pack_128c_to_g32e8(Context &ctx, uint64_t src_byte, uint64_t tmp_byte, uint64_t dst_byte) {
    using A                   = AttnGeom<Config>;
    using VP                  = cmd::VectorCmd;
    constexpr unsigned N_BLK  = Width / 256;
    constexpr unsigned IN_W   = Width / 32;
    constexpr unsigned OUT_W  = Width / 64;
    constexpr unsigned T_BITS = cmd::channel_bits_for_width(A::ROWS * N_BLK);
    constexpr unsigned R_BITS = cmd::channel_bits_for_width(A::ROWS);
    const uint64_t src_w      = src_byte / 16;
    const uint64_t tmp_w      = tmp_byte / 16;
    const uint64_t dst_w      = dst_byte / 16;
    const unsigned tile       = ctx.tileId;

    const uint64_t s_lay = cmd::VectorLayout<1, 1, 4, 8, 0, cmd::Consecutive::Channels, T_BITS>::with_width(A::ROWS * N_BLK);
    mg::sm_copy(ctx, tile / 2, mg::Signals::PACK_PAIR_BASE + (tile % 2), src_w, tmp_w + (tile % 2) * 4, s_lay, s_lay);
    mg::sm_copy(ctx, tile / 2 + 2, mg::Signals::PACK_PAIR_BASE + (tile % 2), src_w + 4, tmp_w + (tile % 2) * 4, s_lay,
                s_lay);
    wait(mg::Signals::PACK_PAIR_BASE);
    wait(mg::Signals::PACK_PAIR_BASE + 1);
    fence4(ctx);

    if constexpr (A::ROWS >= 4 && A::ROWS % 4 == 0) {
        constexpr unsigned N    = A::ROWS / 4;
        constexpr unsigned BITS = cmd::channel_bits_for_width(N);
        const uint64_t out_l =
            cmd::VectorLayout<1, 1, OUT_W, OUT_W, 0, cmd::Consecutive::Channels, BITS>::with_width(N);
        const uint64_t in_l =
            cmd::VectorLayout<1, 1, IN_W, IN_W, 0, cmd::Consecutive::Channels, BITS>::with_width(N);
        auto pack_u = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const uint64_t s = tmp_w + size_t(U * N) * IN_W;
            const uint64_t d = dst_w + size_t(U * N) * OUT_W;
            vector::issueSplit<U>(
                VP::Pack, VP::Packed | VP::addresses(s, d) | VP::Sync | (signals::kVectorReduceBase + U), out_l, in_l,
                VP::buffers(s, d));
        };
        pack_u(std::integral_constant<unsigned, 0>{});
        pack_u(std::integral_constant<unsigned, 1>{});
        pack_u(std::integral_constant<unsigned, 2>{});
        pack_u(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();
    } else {
        const uint64_t out_l =
            cmd::VectorLayout<1, 1, OUT_W, OUT_W, 0, cmd::Consecutive::Channels, R_BITS>::with_width(A::ROWS);
        const uint64_t in_l =
            cmd::VectorLayout<1, 1, IN_W, IN_W, 0, cmd::Consecutive::Channels, R_BITS>::with_width(A::ROWS);
        vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(tmp_w, dst_w) | VP::Sync | mg::Signals::PACK_DONE,
                              out_l, in_l, VP::buffers(tmp_w, dst_w));
        wait(mg::Signals::PACK_DONE);
    }
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

// Fetch one 16-K-group slice of O-proj (K_gm = 64 K-groups) into `slot`.
template<typename Config>
TK_DEVICE_INLINE void fetch_o_slice(Context &ctx, uint64_t gm_base, unsigned b256, unsigned k0, unsigned slot) {
    if (ctx.tileId != 0) {
        return;
    }
    using A    = AttnGeom<Config>;
    using Load = cmd::GmDmaCmd;

    constexpr unsigned K_STEP         = 16;
    constexpr unsigned GM_SLICE       = K_STEP * A::GROUP_GM_BYTES;
    constexpr unsigned SM_SLICE       = K_STEP * 2048u;
    constexpr unsigned PLANE_PITCH    = A::O_K_GM * A::GROUP_GM_BYTES;
    constexpr unsigned TILE_PITCH     = 2 * PLANE_PITCH;
    constexpr unsigned WORD_COUNT_LOC = SM_SLICE / A::SM_WORD;
    constexpr unsigned WORD_COUNT_OTH = 3 * WORD_COUNT_LOC;
    constexpr uint64_t DST_LOCAL      = cmd::VectorLayout<2, 1, WORD_COUNT_LOC, 0, A::FIELDS_WORDS / 2>::bits;
    constexpr uint64_t DST_OTHER      = cmd::VectorLayout<2, 1, WORD_COUNT_OTH, 0, A::FIELDS_WORDS / 2>::bits;

    using LocalSrc = cmd::GmRows<{
        .rows              = 1,
        .row_bytes         = GM_SLICE,
        .pitch_bytes       = 0,
        .planes            = 2,
        .plane_pitch_bytes = PLANE_PITCH,
    }>;
    using OtherSrc = cmd::GmRows<{
        .rows              = 3,
        .row_bytes         = GM_SLICE,
        .pitch_bytes       = TILE_PITCH,
        .planes            = 2,
        .plane_pitch_bytes = PLANE_PITCH,
    }>;

    const uint64_t base_line = cmd::GmLine::from_bytes(cmd::Bytes{gm_base}).value;
    const uint64_t step_line =
        base_line + uint64_t(b256 * 8) * (A::O_K_GM * A::GROUP_GM_LINES) + uint64_t(k0) * A::GROUP_GM_LINES;
    const uint64_t dst_word = uint64_t(slot) * A::SLOT_WORDS;

    {
        uint64_t route = Load::template packedWeight<A::WEIGHT_BITS>();
        uint64_t buf   = 0;
        uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / A::GM_LINE, true) |
                         (mg::Signals::MANTISSA_BASE + 2 * slot);
        uint64_t gm    = OtherSrc::Gm;
        uint64_t chip  = OtherSrc::Extent;
        Load::chipMask(1ULL << ctx.chipId, route);
        Load::sourceChip(ctx.chipId, chip);
        Load::targets(cmd::physical_mask(cmd::TileMask{0b1110U}, 0, 0).value << ctx.corePhyId, route);
        Load::gmLine(step_line + 2 * A::O_K_GM * A::GROUP_GM_LINES, gm);
        Load::loadDestination(dst_word, ctrl);
        Load::buffer(dst_word, buf);
        Load::issue(chip, buf, DST_OTHER, gm, route, ctrl);
    }
    {
        uint64_t route = Load::template packedWeight<A::WEIGHT_BITS>();
        uint64_t buf   = 0;
        uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / A::GM_LINE, false) |
                         (mg::Signals::MANTISSA_BASE + 2 * slot + 1);
        uint64_t gm    = LocalSrc::Gm;
        uint64_t chip  = LocalSrc::Extent;
        Load::chipMask(1ULL << ctx.chipId, route);
        Load::sourceChip(ctx.chipId, chip);
        Load::targets(cmd::physical_mask(cmd::TileMask{0b0001U}, 0, 0).value << ctx.corePhyId, route);
        Load::gmLine(step_line, gm);
        Load::loadDestination(dst_word, ctrl);
        Load::buffer(dst_word, buf);
        Load::issue(chip, buf, DST_LOCAL, gm, route, ctrl);
    }
}

template<typename Config>
TK_DEVICE inline void load_o_step_scales(Context &ctx, uint64_t o_base, unsigned k0, unsigned scale_buf) {
    using A                = AttnGeom<Config>;
    using Sm               = typename Config::Sm;
    const unsigned exp_dst = (scale_buf == 0 ? Sm::scale0 : Sm::scale1) / A::SM_WORD;
    const unsigned sig_dst = (scale_buf == 0 ? Sm::params0 : Sm::params1) / A::SM_WORD;
    const unsigned esig    = scale_buf == 0 ? mg::Signals::LOAD_EXP : mg::Signals::LOAD_EXP1;
    const unsigned ssig    = scale_buf == 0 ? mg::Signals::LOAD_SIG : mg::Signals::LOAD_SIG1;
    using ExpDma           = cmd::LocalDma<{.rows = A::O_B128_TOT, .row_bytes = 16 * 32, .pitch_bytes = A::O_K_GM * 32}>;
    using SigDma           = cmd::LocalDma<{.rows = A::O_B128_TOT, .row_bytes = 16 * 64, .pitch_bytes = A::O_K_GM * 64}>;
    const uint64_t off     = uint64_t(ctx.tileId * A::O_B128_TOT * A::O_K_GM + k0);
    cmd::LoadCmd<ExpDma>::issue(ctx, o_base + Config::OExpOffset + off * 32, exp_dst, esig);
    cmd::LoadCmd<SigDma>::issue(ctx, o_base + Config::OSigOffset + off * 64, sig_dst, ssig);
}

// 2-step (16 + 16 K-groups) K-sliced W4 O-projection with double-buffered async scatter!
template<typename Config>
TK_DEVICE inline unsigned project_o_core(Context &ctx, uint64_t o_base, uint64_t in_word, uint64_t out_word,
                                         unsigned slot_cursor, bool scales_primed = false) {
    using A  = AttnGeom<Config>;
    using QA = QkvAdapter<Config, A::HIDDEN>;
    using Sm = typename Config::Sm;
    using TE = cmd::TensorCmd;
    using cmd::TensorInput;
    using cmd::TensorOperand;
    using cmd::TensorOutput;
    using cmd::TensorShape;
    using cmd::TensorStrides;
    constexpr unsigned STEPS       = 2;
    constexpr unsigned BITS        = cmd::channel_bits_for_width(A::ROWS);
    constexpr uint64_t PART0_WORD  = Sm::partial / A::SM_WORD;
    constexpr uint64_t PART_STRIDE = A::ROWS * 16;
    constexpr uint64_t IN_STRIDE   = TensorStrides<0, A::O_IN_W>::bits;
    const unsigned k_base          = ctx.coreId * 32;

    // Ping-pong scale0 (step 0) and scale1 (step 1) — loaded once before the block loop!
    if (!scales_primed) {
        load_o_step_scales<Config>(ctx, o_base, k_base, 0);
        load_o_step_scales<Config>(ctx, o_base, k_base + 16, 1);
    }
    fence4(ctx);
    fetch_o_slice<Config>(ctx, o_base, 0, k_base, slot_cursor % 3);
    mg::wait_scales(0);
    mg::stage_fields_step<QA, 16, 16>(ctx, 0, 0, slot_cursor % 3, 0);

    bool pending_scatter = false;
    unsigned pending_sig = mg::Signals::SCATTER_BASE;

    for (unsigned block = 0; block < A::O_N_BLOCKS; ++block) {
        const uint64_t part_word = PART0_WORD + (block & 1U) * PART_STRIDE;
        const TensorOperand PART{part_word, TensorStrides<16, 16>::bits};
        const unsigned cur_sig = (block & 1U) ? mg::Signals::SCATTER_BASE1 : mg::Signals::SCATTER_BASE;

        for (unsigned s = 0; s < STEPS; ++s) {
            const unsigned iter      = block * STEPS + s;
            const unsigned cur_idx   = slot_cursor + iter;
            const unsigned cur_slot  = cur_idx % 3;
            const unsigned next_slot = (cur_idx + 1) % 3;
            const unsigned bank      = cur_idx & 1U;
            const unsigned k_off     = s * 16;

            if (s + 1 < STEPS) {
                if (iter >= 2 && (iter % 2) == 0) {
                    fence4(ctx);
                }
                fetch_o_slice<Config>(ctx, o_base, block, k_base + 16, next_slot);
                mg::stage_wb_step<QA, 16>(ctx, bank, cur_slot);
                if (block == 0) {
                    mg::wait_scales(1);
                }
                mg::stage_fields_step<QA, 16, 16>(ctx, block, 0, next_slot, 1);
            } else if (block + 1 < A::O_N_BLOCKS) {
                if (iter >= 2 && (iter % 2) == 0) {
                    fence4(ctx);
                }
                fetch_o_slice<Config>(ctx, o_base, block + 1, k_base, next_slot);
                mg::stage_wb_step<QA, 16>(ctx, bank, cur_slot);
                mg::stage_fields_step<QA, 16, 16>(ctx, block + 1, 0, next_slot, 0);
            } else {
                mg::stage_wb_step<QA, 16>(ctx, bank, cur_slot);
            }

            if (s > 0) {
                wait(signals::kTensorDone);
            }

            const bool first     = (s == 0);
            const bool last      = (s == 1);
            const uint64_t shape = TensorShape<16, 1, 1, BITS>::with_width(A::ROWS);
            if (last) {
                const auto op_last = TE::encode<16, TensorInput::C64C, TensorOutput::C16x16, true>(
                    shape, {in_word + k_off, IN_STRIDE}, PART, PART, true, bank);
                TE::issue<true>(op_last.control, op_last.feature, op_last.layout, op_last.shape, op_last.residual,
                                op_last.buffers);
                wait(signals::kTensorDone);
                if (pending_scatter) {
                    if (pending_sig == mg::Signals::SCATTER_BASE) {
                        sync::waitAll<mg::Signals::SCATTER_BASE, 4>();
                    } else {
                        sync::waitAll<mg::Signals::SCATTER_BASE1, 4>();
                    }
                }
                fence4(ctx);
                mg::scatter_block_128c_issue<QA, A::H_ROW_W>(ctx, A::ROWS, block, part_word, out_word, cur_sig);
                pending_scatter = true;
                pending_sig     = cur_sig;
            } else {
                const auto op = TE::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
                    shape, {in_word + k_off, IN_STRIDE}, PART, first ? TensorOperand{} : PART, false, bank);
                TE::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
            }
        }
    }
    if (pending_scatter) {
        if (pending_sig == mg::Signals::SCATTER_BASE) {
            sync::waitAll<mg::Signals::SCATTER_BASE, 4>();
        } else {
            sync::waitAll<mg::Signals::SCATTER_BASE1, 4>();
        }
        fence4(ctx);
    }
    return (slot_cursor + A::O_N_BLOCKS * STEPS) % 3;
}

template<typename Config>
TK_DEVICE inline void add_128c_inplace(Context &ctx, unsigned dst_word, unsigned src_word) {
    using A  = AttnGeom<Config>;
    using VP = cmd::VectorCmd;
    (void)ctx;
    if constexpr (A::ROWS >= 4) {
        constexpr unsigned MAX_ROWS_PER_CMD = 4096 / A::H_ROW_W;
        static_assert(MAX_ROWS_PER_CMD >= 1);
        for (unsigned r0 = 0; r0 < A::ROWS; r0 += 4 * MAX_ROWS_PER_CMD) {
            const unsigned chunk_rows = (A::ROWS - r0 < 4 * MAX_ROWS_PER_CMD) ? (A::ROWS - r0) : (4 * MAX_ROWS_PER_CMD);
            auto add_slice            = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
                const unsigned b = chunk_rows * U / 4;
                const unsigned n = chunk_rows * (U + 1) / 4 - b;
                if (n == 0) {
                    return;
                }
                const unsigned off  = (r0 + b) * A::H_ROW_W;
                const uint64_t span = cmd::linearLayout(n * A::H_ROW_W);
                VP::binary<U>(VP::Add, dst_word + off, src_word + off, dst_word + off, span, span, VP::FP16, 0);
                VP::saturate<U>(dst_word + off, span, signals::kVectorReduceBase + U, true);
            };
            add_slice(std::integral_constant<unsigned, 0>{});
            add_slice(std::integral_constant<unsigned, 1>{});
            add_slice(std::integral_constant<unsigned, 2>{});
            add_slice(std::integral_constant<unsigned, 3>{});
            for (unsigned u = 0; u < 4; ++u) {
                const unsigned b = chunk_rows * u / 4;
                const unsigned n = chunk_rows * (u + 1) / 4 - b;
                if (n > 0) {
                    wait(signals::kVectorReduceBase + u);
                }
            }
        }
    } else {
        constexpr uint64_t SPAN = cmd::linearLayout(A::ROWS * A::H_ROW_W);
        VP::binary<0>(VP::Add, dst_word, src_word, dst_word, SPAN, SPAN, VP::FP16, 0);
        VP::saturate<0>(dst_word, SPAN, signals::kVectorReduceBase, true);
        wait(signals::kVectorReduceBase);
    }
}

// Clear HMFP8 WB bias banks 0 and 1 (reused by both D=128 and D=256 dual-bank attention paths).
template<typename Config>
TK_DEVICE_INLINE void clear_attn_bias(Context &ctx) {
    using namespace cmd;
    constexpr unsigned ZERO_W = Config::Sm::attn_zero / 16;
    constexpr unsigned WORDS  = 8; // 128 B = 64 FP16 zeros
    VectorCmd::clear_bytes<0>(ZERO_W, linearLayout(WORDS), done::RESULT);
    sync::wait(done::RESULT);
    constexpr auto bias = WbWord{WbLayout::BIAS.value};
#pragma unroll
    for (unsigned bank = 0; bank < 2; ++bank) {
#pragma unroll
        for (unsigned lane = 0; lane < 4; ++lane) {
            const auto ctrl = WeightBufferCmd::control(SmWord{ZERO_W}, bias, done::BIAS + lane);
            dma::loadWeight<0>(ctx, WeightBufferCmd::target(bank, lane), ctrl, linearLayout(WORDS),
                               WeightBufferCmd::buffer(ZERO_W));
        }
        sync::waitAll<done::BIAS, 4>();
    }
}

template<unsigned Mask>
TK_DEVICE_INLINE void load_wb_bank(Context &ctx, unsigned lane, unsigned src, unsigned row, unsigned count,
                                   unsigned half_words, unsigned signal, unsigned bank = 0) {
    using namespace cmd;
    const bool outside = Mask && !(Mask & (1u << ctx.tileId));
    const auto ctrl    = WeightBufferCmd::control(SmWord{src}, WbWord{384 * row}, signal, WeightFormat::HMFP8, outside);
    dma::loadWeight<Mask>(ctx, WeightBufferCmd::target(bank, lane), ctrl, linearLayout(count * half_words),
                          WeightBufferCmd::buffer(src));
}

TK_DEVICE_INLINE void broadcast_kv_wb(Context &ctx, unsigned half, unsigned src, unsigned row, unsigned count,
                                      unsigned half_words, unsigned signal, unsigned bank = 0) {
    const unsigned lane = (ctx.tileId % 2) * 2 + half;
    if (ctx.tileId < 2) {
        load_wb_bank<0b0101>(ctx, lane, src, row, count, half_words, signal, bank);
    } else {
        load_wb_bank<0b1010>(ctx, lane, src, row, count, half_words, signal, bank);
    }
}

template<typename Config>
constexpr unsigned qt_pack_word(unsigned qt) {
    using A = AttnGeom<Config>;
    if constexpr (A::ROWS == A::Q_TILE) {
        return Config::Sm::attn_q_pack / 16;
    } else {
        // Split across slot0 [0..64 KB) and slot1 [0..64 KB) to preserve each slot's [72..76.6 KB) WB record.
        static_assert(A::ROWS / A::Q_TILE <= 8 && 4 * A::Q_ROWS * 64 <= A::FIELDS_WORDS * A::SM_WORD);
        const unsigned base = (qt < 4 ? Config::Sm::slot0 : Config::Sm::slot1) / 16;
        return base + (qt & 3U) * (A::Q_ROWS * 4);
    }
}

template<typename Config>
constexpr unsigned qt_out_word(unsigned qt) {
    using A = AttnGeom<Config>;
    return A::ROWS == A::Q_TILE ? (Config::Sm::attn_out_tile / 16)
                                : (Config::Sm::raw / 16 + qt * (A::Q_ROWS * 8));
}

template<typename Config>
constexpr unsigned qt_fmax_word(unsigned qt) {
    using A = AttnGeom<Config>;
    if constexpr (A::ROWS == A::Q_TILE) {
        return Config::Sm::attn_fmax / 16;
    } else {
        static_assert((A::ROWS / A::Q_TILE) * A::PER_TILE * 128 <= A::FIELDS_WORDS * A::SM_WORD);
        return Config::Sm::slot2 / 16 + qt * (A::PER_TILE * 8);
    }
}

template<typename Config>
constexpr unsigned qt_fsum_word(unsigned qt) {
    using A = AttnGeom<Config>;
    if constexpr (A::ROWS == A::Q_TILE) {
        return Config::Sm::attn_fsum / 16;
    } else {
        static_assert((A::ROWS / A::Q_TILE) * A::PER_TILE * 128 <= A::FIELDS_WORDS * A::SM_WORD);
        return Config::Sm::slot2 / 16 + qt * (A::PER_TILE * 8) + A::PER_TILE * 4;
    }
}

TK_DEVICE_INLINE void wait_kv_broadcast(unsigned tile) {
    for (unsigned owner = 0; owner < 4; ++owner) {
        if (owner == tile || owner / 2 == tile % 2) {
            for (unsigned i = 0; i < 4; ++i) {
                sync::wait(done::WEIGHT + owner * 4 + i);
            }
        }
    }
}

TK_DEVICE_INLINE void wait_kv_broadcast_chunks(unsigned tile, unsigned chunks) {
    for (unsigned owner = 0; owner < 4; ++owner) {
        if (owner == tile || owner / 2 == tile % 2) {
            for (unsigned i = 0; i < chunks * 2; ++i) {
                sync::wait(done::WEIGHT + owner * chunks * 2 + i);
            }
        }
    }
}

template<unsigned Rows>
TK_DEVICE_INLINE void dup_scalars(Context &ctx, unsigned base) {
    device::barrier::rvWaitForAllCmd(ctx);
    for (unsigned i = 0; i < Rows; ++i) {
        auto *line      = reinterpret_cast<uint16_t *>(uint64_t(base) * 16 + i * 64);
        const auto row  = __riscv_vle16_v_u16m1(line, 32);
        const auto bits = tiiny::vec::lane_bits(__riscv_vreinterpret_v_u16m1_f16m1(row), 0);
        __riscv_vse16_v_u16m1(line, __riscv_vmv_v_x_u16m1(bits, 32), 32);
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

TK_DEVICE_INLINE void fill_mask_fp16(size_t sm_addr, unsigned start, unsigned end, uint16_t bits = 0xfbffU) {
    auto *ptr = reinterpret_cast<uint16_t *>(sm_addr);
    for (unsigned c = start; c < end; c += 32) {
        const unsigned n = (end - c < 32) ? (end - c) : 32;
        uint32_t v       = bits;
        asm volatile("" : "+r"(v));
        __riscv_vse16_v_u16m1(ptr + c, __riscv_vmv_v_x_u16m1(static_cast<uint16_t>(v), n), n);
    }
}

} // namespace tiiny::attn::fused_w4
