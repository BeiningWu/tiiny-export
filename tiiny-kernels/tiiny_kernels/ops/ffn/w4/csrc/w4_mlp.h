#pragma once
// Parameterized dual-core W4 dense SwiGLU/GeGLU MLP engine (reuses W4 primitives from moe/generic).
#include "rms_norm.h"
#include "w4_project.h"

namespace tiiny::ffn::w4 {
using sync::wait;
namespace mg = tiiny::moe::generic;

// Note: uses tile-local signal ranges consistent with mg::Signals.
// Down stripe scale DMA uses a 2D LocalDma reading only this stripe's K-groups across all H/128 b128 blocks.
template<typename Config>
struct MlpGeom {
    static constexpr unsigned ROWS           = Config::Rows;
    static constexpr unsigned HIDDEN         = Config::HiddenSize;
    static constexpr unsigned INTER          = Config::IntermediateSize;
    static constexpr unsigned GATE_PAD       = Config::GatePaddedWidth;
    static constexpr unsigned STRIPE_B       = Config::StripeBlocks;
    static constexpr unsigned STRIPE_CH      = STRIPE_B * 256;
    static constexpr unsigned CORE0_B        = Config::Core0Blocks;
    static constexpr unsigned CORE1_B        = Config::Core1Blocks;
    static constexpr unsigned TAIL_CH        = Config::TailChannels;
    static constexpr unsigned TILES          = 4;
    static constexpr unsigned SM_WORD        = 16;
    static constexpr unsigned GM_LINE        = 64;
    static constexpr unsigned WEIGHT_BITS    = mg::WeightBitsOf<Config>::value;
    static constexpr unsigned GROUP_GM_BYTES = 256u * WEIGHT_BITS;
    static constexpr unsigned GROUP_GM_LINES = 4u * WEIGHT_BITS;

    static constexpr unsigned GATE_K_GROUPS = HIDDEN / 64;
    static constexpr unsigned DOWN_K_GROUPS = INTER / 64;
    static constexpr unsigned DOWN_N_BLOCKS = HIDDEN / 256;
    static constexpr unsigned GATE_B128_TOT = GATE_PAD / 128;
    static constexpr unsigned DOWN_B128_TOT = HIDDEN / 128;
    static constexpr unsigned STRIPE_K_G    = STRIPE_B * 4;

    static constexpr unsigned INPUT_WORDS      = HIDDEN / 64;
    static constexpr unsigned INPUT_BYTES      = INPUT_WORDS * SM_WORD;
    static constexpr unsigned OUTPUT_WORDS     = HIDDEN / 32;
    static constexpr unsigned OUTPUT_BYTES     = OUTPUT_WORDS * SM_WORD;
    static constexpr unsigned HIDDEN_ROW_WORDS = STRIPE_CH / 32;
    static constexpr unsigned HIDDEN_ROW_BYTES = HIDDEN_ROW_WORDS * SM_WORD;
    static constexpr unsigned PRODUCT_WORDS    = STRIPE_CH / 64;
    static constexpr unsigned PRODUCT_BYTES    = PRODUCT_WORDS * SM_WORD;

    static constexpr unsigned FIELDS_WORDS  = 72 * 1024 / SM_WORD;
    static constexpr unsigned RECORD_BYTES  = 1152;
    static constexpr unsigned RECORD_WORDS  = RECORD_BYTES / SM_WORD;
    static constexpr unsigned SLOT_WORDS    = FIELDS_WORDS + 4 * RECORD_WORDS;
    static constexpr unsigned EXP_OFF_WORDS = 256 / SM_WORD;
    static constexpr unsigned SIG_OFF_WORDS = (256 + 10 * 32) / SM_WORD;

    static_assert(HIDDEN > 1024 && HIDDEN % 256 == 0);
    static_assert(STRIPE_B >= 1 && STRIPE_B <= 4);
    static_assert(TAIL_CH == 0 || TAIL_CH == 64);
    static_assert(STRIPE_K_G <= 16);
};

// Bridge config adapter so mg::{fetch_w4_step, stage_fields_step, stage_wb_step, project_w4}
// work cleanly on MlpConfig with StripeBlocks intermediate geometry.
template<typename Config, unsigned StripeBlocks>
struct StripeAdapter {
    using G                                      = MlpGeom<Config>;
    static constexpr unsigned HiddenSize         = G::HIDDEN;
    static constexpr unsigned IntermediateSize   = StripeBlocks * 256;
    static constexpr unsigned PaddedIntermediate = StripeBlocks * 256;
    static constexpr unsigned NumExperts         = 1;
    static constexpr unsigned Rows               = G::ROWS;
    static constexpr unsigned Capacity           = G::ROWS;
    static constexpr unsigned ScaleBufBytes      = Config::ScaleBufBytes;
    static constexpr unsigned ParamsBufBytes     = Config::ParamsBufBytes;
    static constexpr unsigned ScaleTailBytes     = Config::ScaleTailBytes;
    static constexpr unsigned ParamsTailBytes    = Config::ParamsTailBytes;
    static constexpr unsigned WeightBits         = G::WEIGHT_BITS;
    static constexpr bool DoublePartial          = true;
    using Sm                                     = typename Config::Sm;
};

template<typename Config, unsigned StripeBlocks, unsigned HalfRows>
struct HalfStripeAdapter : StripeAdapter<Config, StripeBlocks> {
    static constexpr unsigned Rows     = HalfRows;
    static constexpr unsigned Capacity = HalfRows;
};

template<typename Config>
TK_DEVICE inline void zero_mlp_arenas(Context &ctx) {
    using M = MlpGeom<Config>;
    using A = StripeAdapter<Config, M::STRIPE_B>;
    mg::zero_weight_arena<A>(ctx);
}

// Load Gate/Up scales for `blocks` consecutive 256C blocks starting at block `b0`.
template<typename Config, unsigned Blocks>
TK_DEVICE inline void load_gate_stripe_scales(Context &ctx, uint64_t base, unsigned b0, unsigned scale_buf) {
    using M                  = MlpGeom<Config>;
    using Sm                 = typename Config::Sm;
    constexpr unsigned EXP_B = Blocks * 2 * M::GATE_K_GROUPS * 32;
    constexpr unsigned SIG_B = EXP_B * 2;
    const unsigned b128_off  = (ctx.tileId * M::GATE_B128_TOT + b0 * 2) * M::GATE_K_GROUPS;
    const unsigned exp_dst   = (scale_buf == 0 ? Sm::scale0 : Sm::scale1) / M::SM_WORD;
    const unsigned sig_dst   = (scale_buf == 0 ? Sm::params0 : Sm::params1) / M::SM_WORD;
    const unsigned esig      = scale_buf == 0 ? mg::Signals::LOAD_EXP : mg::Signals::LOAD_EXP1;
    const unsigned ssig      = scale_buf == 0 ? mg::Signals::LOAD_SIG : mg::Signals::LOAD_SIG1;
    cmd::LoadCmd<cmd::LinearDma<EXP_B>>::issue(ctx, base + Config::GateExpOffset + uint64_t(b128_off) * 32, exp_dst,
                                               esig);
    cmd::LoadCmd<cmd::LinearDma<SIG_B>>::issue(ctx, base + Config::GateSigOffset + uint64_t(b128_off) * 64, sig_dst,
                                               ssig);
}

// Load Down scales for `k_groups` consecutive K-groups starting at `k0` across all H/128 b128 blocks.
// When DOWN_K_GROUPS is odd (e.g. Gemma4 I=2112 -> 33), pitch_bytes is not 64B-aligned for LocalDma,
// so load the full per-tile scale table linearly and index with g0=k0 inside stage_fields_step.
template<typename Config, unsigned KGroups>
TK_DEVICE inline void load_down_stripe_scales(Context &ctx, uint64_t base, unsigned k0, unsigned scale_buf) {
    using M  = MlpGeom<Config>;
    using Sm = typename Config::Sm;
    static_assert(KGroups > 0 && KGroups <= 16);
    const unsigned exp_dst = (scale_buf == 0 ? Sm::scale0 : Sm::scale1) / M::SM_WORD;
    const unsigned sig_dst = (scale_buf == 0 ? Sm::params0 : Sm::params1) / M::SM_WORD;
    const unsigned esig    = scale_buf == 0 ? mg::Signals::LOAD_EXP : mg::Signals::LOAD_EXP1;
    const unsigned ssig    = scale_buf == 0 ? mg::Signals::LOAD_SIG : mg::Signals::LOAD_SIG1;
    if constexpr (M::DOWN_K_GROUPS % 2 == 0) {
        using ExpDma       = cmd::LocalDma<{
            .rows        = M::DOWN_B128_TOT,
            .row_bytes   = KGroups * 32,
            .pitch_bytes = M::DOWN_K_GROUPS * 32,
        }>;
        using SigDma       = cmd::LocalDma<{
            .rows        = M::DOWN_B128_TOT,
            .row_bytes   = KGroups * 64,
            .pitch_bytes = M::DOWN_K_GROUPS * 64,
        }>;
        const uint64_t off = uint64_t(ctx.tileId * M::DOWN_B128_TOT * M::DOWN_K_GROUPS + k0);
        cmd::LoadCmd<ExpDma>::issue(ctx, base + Config::DownExpOffset + off * 32, exp_dst, esig);
        cmd::LoadCmd<SigDma>::issue(ctx, base + Config::DownSigOffset + off * 64, sig_dst, ssig);
    } else {
        // Odd DOWN_K_GROUPS table is preloaded once into Sm::down_exp_full/down_sig_full.
        (void)ctx;
        (void)base;
        (void)k0;
        (void)exp_dst;
        (void)sig_dst;
        (void)esig;
        (void)ssig;
    }
}

template<typename Config>
TK_DEVICE inline void load_down_full_scales_once(Context &ctx, uint64_t base) {
    if constexpr (MlpGeom<Config>::DOWN_K_GROUPS % 2 != 0) {
        using M                     = MlpGeom<Config>;
        using Sm                    = typename Config::Sm;
        constexpr unsigned FULL_EXP = M::DOWN_B128_TOT * M::DOWN_K_GROUPS * 32;
        constexpr unsigned FULL_SIG = FULL_EXP * 2;
        const uint64_t off          = uint64_t(ctx.tileId * M::DOWN_B128_TOT * M::DOWN_K_GROUPS);
        cmd::LoadCmd<cmd::LinearDma<FULL_EXP>>::issue(ctx, base + Config::DownExpOffset + off * 32,
                                                      Sm::down_exp_full / M::SM_WORD, mg::Signals::LOAD_EXP);
        cmd::LoadCmd<cmd::LinearDma<FULL_SIG>>::issue(ctx, base + Config::DownSigOffset + off * 64,
                                                      Sm::down_sig_full / M::SM_WORD, mg::Signals::LOAD_SIG);
        mg::wait_scales(0);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    } else {
        (void)ctx;
        (void)base;
    }
}

// Fetch Down mantissas for a sub-range [k0, k0 + KStep) from the full (KGroups_gm) layout into `slot`.
template<typename Config, unsigned KStep>
TK_DEVICE_INLINE void fetch_down_slice(Context &ctx, uint64_t gm_base, unsigned b256, unsigned k0, unsigned slot) {
    if (ctx.tileId != 0) {
        return;
    }
    using M    = MlpGeom<Config>;
    using Load = cmd::GmDmaCmd;
    static_assert(KStep > 0 && KStep <= 16);

    constexpr unsigned GM_SLICE       = KStep * M::GROUP_GM_BYTES;
    constexpr unsigned SM_SLICE       = KStep * 2048u;
    constexpr unsigned PLANE_PITCH    = M::DOWN_K_GROUPS * M::GROUP_GM_BYTES;
    constexpr unsigned TILE_PITCH     = 2 * PLANE_PITCH;
    constexpr unsigned WORD_COUNT_LOC = SM_SLICE / M::SM_WORD;
    constexpr unsigned WORD_COUNT_OTH = 3 * WORD_COUNT_LOC;
    constexpr uint64_t DST_LOCAL      = cmd::VectorLayout<2, 1, WORD_COUNT_LOC, 0, M::FIELDS_WORDS / 2>::bits;
    constexpr uint64_t DST_OTHER      = cmd::VectorLayout<2, 1, WORD_COUNT_OTH, 0, M::FIELDS_WORDS / 2>::bits;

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
        base_line + uint64_t(b256 * 8) * (M::DOWN_K_GROUPS * M::GROUP_GM_LINES) + uint64_t(k0) * M::GROUP_GM_LINES;
    const uint64_t dst_word = uint64_t(slot) * M::SLOT_WORDS;

    {
        uint64_t route = Load::template packedWeight<M::WEIGHT_BITS>();
        uint64_t buf   = 0;
        uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / M::GM_LINE, true) |
                         (mg::Signals::MANTISSA_BASE + 2 * slot);
        uint64_t gm    = OtherSrc::Gm;
        uint64_t chip  = OtherSrc::Extent;
        Load::chipMask(1ULL << ctx.chipId, route);
        Load::sourceChip(ctx.chipId, chip);
        Load::targets(cmd::physical_mask(cmd::TileMask{0b1110U}, 0, 0).value << ctx.corePhyId, route);
        Load::gmLine(step_line + 2 * M::DOWN_K_GROUPS * M::GROUP_GM_LINES, gm);
        Load::loadDestination(dst_word, ctrl);
        Load::buffer(dst_word, buf);
        Load::issue(chip, buf, DST_OTHER, gm, route, ctrl);
    }
    {
        uint64_t route = Load::template packedWeight<M::WEIGHT_BITS>();
        uint64_t buf   = 0;
        uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / M::GM_LINE, false) |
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

// Repack odd-KGroups Down scale slices (e.g. Gemma4 DOWN_K_GROUPS=33) from (Sm::scale0, Sm::params0)
// into (Sm::scale1, Sm::params1) at 64B-aligned row pitch so SM2SM Copy::C16x16 never truncates
// odd b128 rows down from 32B to 64B alignment. Optionally zero-pads trailing groups up to OutKGroups.
template<typename Config, unsigned KStep, unsigned OutKGroups = ((KStep + 1) / 2) * 2>
TK_DEVICE inline void repack_odd_down_scales(Context &ctx, unsigned k0) {
    using M  = MlpGeom<Config>;
    using Sm = typename Config::Sm;
    static_assert(KStep >= 1 && KStep <= 16);
    static_assert(OutKGroups >= KStep && OutKGroups % 2 == 0 && OutKGroups <= 16);

    const auto zero_f = vec::splat(0.0f);
    for (unsigned b128 = 0; b128 < M::DOWN_B128_TOT; ++b128) {
        const unsigned src_group = b128 * M::DOWN_K_GROUPS + k0;
        const size_t exp_src     = Sm::down_exp_full + size_t(src_group) * 32;
        const size_t exp_dst     = Sm::scale1 + size_t(b128) * (OutKGroups * 32);
        if ((src_group & 1U) == 0) {
            for (unsigned c = 0; c < KStep / 2; ++c) {
                vec::write(exp_dst + c * 64, vec::read(exp_src + c * 64));
            }
            if constexpr (KStep % 2 == 1) {
                const auto v0  = __riscv_vreinterpret_v_f16m1_u16m1(vec::read(exp_src + (KStep / 2) * 64));
                const auto z16 = __riscv_vreinterpret_v_f16m1_u16m1(zero_f);
                const auto out = __riscv_vslideup_vx_u16m1(v0, z16, 16, 32);
                vec::write(exp_dst + (KStep / 2) * 64, __riscv_vreinterpret_v_u16m1_f16m1(out));
            }
        } else {
            const size_t base = exp_src - 32;
            for (unsigned c = 0; c < KStep / 2; ++c) {
                const auto v0  = __riscv_vreinterpret_v_f16m1_u16m1(vec::read(base + c * 64));
                const auto v1  = __riscv_vreinterpret_v_f16m1_u16m1(vec::read(base + (c + 1) * 64));
                const auto lo  = __riscv_vslidedown_vx_u16m1(v0, 16, 32);
                const auto out = __riscv_vslideup_vx_u16m1(lo, v1, 16, 32);
                vec::write(exp_dst + c * 64, __riscv_vreinterpret_v_u16m1_f16m1(out));
            }
            if constexpr (KStep % 2 == 1) {
                const auto v0 = __riscv_vreinterpret_v_f16m1_u16m1(vec::read(base + (KStep / 2) * 64));
                const auto lo = __riscv_vslidedown_vx_u16m1(v0, 16, 32);
                vec::write(exp_dst + (KStep / 2) * 64, __riscv_vreinterpret_v_u16m1_f16m1(lo));
            }
        }
        for (unsigned c = (KStep + 1) / 2; c < OutKGroups / 2; ++c) {
            vec::write(exp_dst + c * 64, zero_f);
        }
        const size_t sig_src = Sm::down_sig_full + size_t(src_group) * 64;
        const size_t sig_dst = Sm::params1 + size_t(b128) * (OutKGroups * 64);
        for (unsigned c = 0; c < KStep; ++c) {
            vec::write(sig_dst + c * 64, vec::read(sig_src + c * 64));
        }
        for (unsigned c = KStep; c < OutKGroups; ++c) {
            vec::write(sig_dst + c * 64, zero_f);
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

// Single-step Down stripe projection (KStep <= 16) writing 128C FP16 output (or accumulating into output_sm_word).
template<typename Config, unsigned KStep, unsigned InRowWords = KStep>
TK_DEVICE inline unsigned project_down_slice(Context &ctx, uint64_t down_base, unsigned k0, uint64_t input_sm_word,
                                             uint64_t output_sm_word, unsigned slot_cursor, unsigned scale_buf,
                                             bool accumulate = false, bool down_primed = false,
                                             uint64_t next_gate_gm = 0, unsigned next_gate_scale = 0,
                                             bool has_next_gate = false) {
    using M  = MlpGeom<Config>;
    using A  = StripeAdapter<Config, M::STRIPE_B>;
    using Sm = typename Config::Sm;
    using TE = cmd::TensorCmd;
    using cmd::TensorInput;
    using cmd::TensorOperand;
    using cmd::TensorOutput;
    using cmd::TensorShape;
    using cmd::TensorStrides;

    constexpr unsigned BITS      = cmd::channel_bits_for_width(M::ROWS);
    constexpr uint64_t IN_STRIDE = TensorStrides<0, InRowWords>::bits;
    constexpr uint64_t OUT_STR   = TensorStrides<0, M::OUTPUT_WORDS>::bits;

    // Pad any KStep < 10 to TE_K=12 when the packed input already has 12 K-groups (groups KStep..11 zero),
    // keeping XH2 TE in 2-macro mode (macroNumPerCoutGroup == 2 requires TE_K >= 10).
    constexpr unsigned TE_K    = (KStep < 10 && InRowWords >= 12) ? 12 : KStep;
    constexpr unsigned FIELD_K = (M::DOWN_K_GROUPS % 2 == 0) ? KStep : TE_K;
    constexpr unsigned F_KG    = (M::DOWN_K_GROUPS % 2 == 0) ? KStep : (((TE_K + 1) / 2) * 2);
    const unsigned use_buf     = (M::DOWN_K_GROUPS % 2 == 0) ? scale_buf : 1U;
    static_assert(TE_K >= 10 && TE_K <= 16, "2-macro TE requires TE_K in [10, 16]");

    if (!down_primed) {
        device::barrier::alignCmdInThisCore(ctx);
        fetch_down_slice<Config, KStep>(ctx, down_base, 0, k0, slot_cursor % 3);
    }
    if constexpr (M::DOWN_K_GROUPS % 2 == 0) {
        mg::wait_scales(scale_buf);
    } else {
        device::barrier::rvWaitForSyncCmdDone(ctx);
        repack_odd_down_scales<Config, KStep, F_KG>(ctx, k0);
    }
    mg::stage_fields_step<A, F_KG, FIELD_K>(ctx, 0, 0, slot_cursor % 3, use_buf);

    for (unsigned block = 0; block < M::DOWN_N_BLOCKS; ++block) {
        const unsigned cur_idx   = slot_cursor + block;
        const unsigned cur_slot  = cur_idx % 3;
        const unsigned next_slot = (cur_idx + 1) % 3;
        const unsigned bank      = cur_idx & 1U;
        if (block + 1 < M::DOWN_N_BLOCKS) {
            if constexpr (KStep < 10) {
                device::barrier::alignCmdInThisCore(ctx);
            } else if (block >= 2 && (block % 2) == 0) {
                device::barrier::alignCmdInThisCore(ctx);
            }
            fetch_down_slice<Config, KStep>(ctx, down_base, block + 1, k0, next_slot);
            mg::stage_wb_step<A, TE_K>(ctx, bank, cur_slot);
            mg::stage_fields_step<A, F_KG, FIELD_K>(ctx, block + 1, 0, next_slot, use_buf);
        } else if (has_next_gate) {
            constexpr unsigned G_STEPS = (M::GATE_K_GROUPS + 15) / 16;
            constexpr unsigned G0_STEP = mg::step_groups<M::GATE_K_GROUPS, 0, G_STEPS>();
            constexpr unsigned G0_OFF  = mg::step_offset<M::GATE_K_GROUPS, 0, G_STEPS>();
            if (block >= 2 && (block % 2) == 0) {
                device::barrier::alignCmdInThisCore(ctx);
            }
            mg::fetch_w4_step<A, M::GATE_K_GROUPS, G0_STEP>(ctx, next_gate_gm, 0, G0_OFF, next_slot);
            mg::stage_wb_step<A, TE_K>(ctx, bank, cur_slot);
            mg::wait_scales(next_gate_scale);
            mg::stage_fields_step<A, M::GATE_K_GROUPS, G0_STEP>(ctx, 0, G0_OFF, next_slot, next_gate_scale);
        } else {
            mg::stage_wb_step<A, TE_K>(ctx, bank, cur_slot);
        }
        if (block > 0) {
            wait(signals::kTensorDone);
        }
        const uint64_t shape = TensorShape<TE_K, 1, 1, BITS>::with_width(M::ROWS);
        const TensorOperand out_op{output_sm_word + block * 8, OUT_STR};
        const auto op = TE::encode<16, TensorInput::C64C, TensorOutput::C32x16, true>(
            shape, {input_sm_word, IN_STRIDE}, out_op, accumulate ? out_op : TensorOperand{}, false, bank);
        TE::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
    }
    wait(signals::kTensorDone);
    device::barrier::alignCmdInThisCore(ctx);
    return (slot_cursor + M::DOWN_N_BLOCKS) % 3;
}

// Processes one full `Blocks`-wide intermediate stripe [b0, b0 + Blocks).
template<typename Config, unsigned Blocks>
TK_DEVICE inline unsigned run_stripe(Context &ctx, uint64_t gate_base, uint64_t up_base, uint64_t down_base,
                                     unsigned b0, unsigned slot_cursor, bool first_stripe, bool gate_primed = false,
                                     unsigned gate_scale = 0, unsigned next_b0 = 0, unsigned next_blocks = 0) {
    using M                  = MlpGeom<Config>;
    using A                  = StripeAdapter<Config, Blocks>;
    using Sm                 = typename Config::Sm;
    constexpr unsigned K_G   = Blocks * 4;
    const uint64_t g_off     = uint64_t(b0 * 8) * M::GATE_K_GROUPS * M::GROUP_GM_BYTES;
    const uint64_t in_word   = Sm::input / M::SM_WORD;
    const uint64_t gate_word = Sm::gate / M::SM_WORD;
    const uint64_t up_word   = Sm::up / M::SM_WORD;
    const unsigned up_s      = 1U - gate_scale;
    const unsigned down_s    = gate_scale;
    const unsigned next_s    = 1U - gate_scale;

    if constexpr (Blocks < 3) {
        // 2-macro TE requires TE_K >= 10: compute Gate/Up into a 3-block (12 K-group) zero-padded buffer,
        // pack 12 K-groups (K_G real + trailing zeros), clear stale WB records, and run Down at TE_K = 12.
        using A3 = StripeAdapter<Config, 3>;
        device::barrier::rvWaitForSyncCmdDone(ctx);
        const auto zero          = vec::splat(0);
        constexpr unsigned ACT_B = M::ROWS * 3 * 256 * 2 / M::TILES;
        for (unsigned off = 0; off < ACT_B; off += 64) {
            vec::write(Sm::gate + off, zero);
            vec::write(Sm::up + off, zero);
        }
        device::barrier::rvWaitForRvvDone(ctx);

        if (!gate_primed) {
            load_gate_stripe_scales<Config, Blocks>(ctx, gate_base, b0, gate_scale);
        }
        load_gate_stripe_scales<Config, Blocks>(ctx, up_base, b0, up_s);
        slot_cursor = mg::project_w4<A3, M::GATE_K_GROUPS, M::GATE_K_GROUPS, Blocks, 24, M::GATE_K_GROUPS>(
            ctx, M::ROWS, gate_base + g_off, in_word, gate_word, slot_cursor, gate_scale, gate_primed, up_base + g_off,
            up_s, true);

        nl::applyInPlace(gate_word, ACT_B / M::GM_LINE, signals::kNlActivateDone);
        slot_cursor = mg::project_w4<A3, M::GATE_K_GROUPS, M::GATE_K_GROUPS, Blocks, 24>(
            ctx, M::ROWS, up_base + g_off, in_word, up_word, slot_cursor, up_s, true);
        wait(signals::kNlActivateDone);

        mg::pack_product<A3>(ctx, M::ROWS);

        device::barrier::rvWaitForAllCmd(ctx);
        mg::zero_weight_arena<A3>(ctx);
        load_down_stripe_scales<Config, K_G>(ctx, down_base, b0 * 4, down_s);
        if constexpr (M::DOWN_K_GROUPS % 2 == 0) {
            if (next_blocks == M::STRIPE_B) {
                load_gate_stripe_scales<Config, M::STRIPE_B>(ctx, gate_base, next_b0, next_s);
            } else if constexpr (M::STRIPE_B >= 3) {
                if (next_blocks == 3) {
                    load_gate_stripe_scales<Config, 3>(ctx, gate_base, next_b0, next_s);
                }
            }
            if constexpr (M::STRIPE_B >= 2) {
                if (next_blocks == 2 && M::STRIPE_B != 2) {
                    load_gate_stripe_scales<Config, 2>(ctx, gate_base, next_b0, next_s);
                }
            }
            if (next_blocks == 1 && M::STRIPE_B != 1) {
                load_gate_stripe_scales<Config, 1>(ctx, gate_base, next_b0, next_s);
            }
        }
        const bool has_next_gate  = (M::DOWN_K_GROUPS % 2 == 0) && (next_blocks > 0);
        const uint64_t next_g_off = uint64_t(next_b0 * 8) * M::GATE_K_GROUPS * M::GROUP_GM_BYTES;
        slot_cursor               = project_down_slice<Config, K_G, 12>(ctx, down_base, b0 * 4, gate_word,
                                                                        Sm::accum / M::SM_WORD, slot_cursor, down_s,
                                                                        !first_stripe, false, gate_base + next_g_off,
                                                                        next_s, has_next_gate);
        return slot_cursor;
    } else {
        // 1. Gate stripe projection (ping-pong scale buffers).
        if (!gate_primed) {
            load_gate_stripe_scales<Config, Blocks>(ctx, gate_base, b0, gate_scale);
        }
        load_gate_stripe_scales<Config, Blocks>(ctx, up_base, b0, up_s);
        slot_cursor = mg::project_w4<A, M::GATE_K_GROUPS, M::GATE_K_GROUPS, Blocks, Blocks * 8, M::GATE_K_GROUPS>(
            ctx, M::ROWS, gate_base + g_off, in_word, gate_word, slot_cursor, gate_scale, gate_primed, up_base + g_off,
            up_s, true);

        // 2. Overlap Gate NL activation + Down stripe scales with Up projection.
        load_down_stripe_scales<Config, K_G>(ctx, down_base, b0 * 4, down_s);
        nl::applyInPlace(gate_word, M::ROWS * (Blocks * 256 * 2 / M::TILES) / M::GM_LINE, signals::kNlActivateDone);

        // 3. Up stripe projection.
        slot_cursor = mg::project_w4<A, M::GATE_K_GROUPS, M::GATE_K_GROUPS, Blocks, Blocks * 8>(
            ctx, M::ROWS, up_base + g_off, in_word, up_word, slot_cursor, up_s, true);
        wait(signals::kNlActivateDone);

        // 4. Overlap Down block-0 mantissa DMA with pack_product (128C -> 256C -> G32E8 into Sm::gate).
        sync::command_barrier_4t(ctx);
        fetch_down_slice<Config, K_G>(ctx, down_base, 0, b0 * 4, slot_cursor % 3);
        mg::pack_product<A>(ctx, M::ROWS);

        // 5. Overlap next stripe's Gate scales into next_s while Down uses down_s.
        if constexpr (M::DOWN_K_GROUPS % 2 == 0) {
            if (next_blocks == M::STRIPE_B) {
                load_gate_stripe_scales<Config, M::STRIPE_B>(ctx, gate_base, next_b0, next_s);
            } else if constexpr (M::STRIPE_B >= 3) {
                if (next_blocks == 3) {
                    load_gate_stripe_scales<Config, 3>(ctx, gate_base, next_b0, next_s);
                }
            }
            if constexpr (M::STRIPE_B >= 2) {
                if (next_blocks == 2 && M::STRIPE_B != 2) {
                    load_gate_stripe_scales<Config, 2>(ctx, gate_base, next_b0, next_s);
                }
            }
            if (next_blocks == 1 && M::STRIPE_B != 1) {
                load_gate_stripe_scales<Config, 1>(ctx, gate_base, next_b0, next_s);
            }
        }

        // 6. Down stripe projection directly into Sm::accum using TE hardware residual accumulation.
        const bool has_next_gate  = (M::DOWN_K_GROUPS % 2 == 0) && (next_blocks > 0);
        const uint64_t next_g_off = uint64_t(next_b0 * 8) * M::GATE_K_GROUPS * M::GROUP_GM_BYTES;
        slot_cursor               = project_down_slice<Config, K_G>(ctx, down_base, b0 * 4, gate_word, Sm::accum / M::SM_WORD,
                                                                    slot_cursor, down_s, !first_stripe, true,
                                                                    gate_base + next_g_off, next_s, has_next_gate);
        return slot_cursor;
    }
}

// Fetch 2 planes (channels 2048..2079 and 2080..2111) of the 64C tail block into tile 0 ONLY.
template<typename Config, unsigned GStep>
TK_DEVICE_INLINE void fetch_tail_mantissa(Context &ctx, uint64_t gm_base, unsigned b0, unsigned g0, unsigned slot) {
    if (ctx.tileId != 0) {
        return;
    }
    using M    = MlpGeom<Config>;
    using Load = cmd::GmDmaCmd;
    static_assert(GStep > 0 && GStep <= 16);

    constexpr unsigned GM_SLICE    = GStep * M::GROUP_GM_BYTES;
    constexpr unsigned SM_SLICE    = GStep * 2048u;
    constexpr unsigned PLANE_PITCH = M::GATE_K_GROUPS * M::GROUP_GM_BYTES;
    constexpr unsigned WORD_COUNT  = SM_SLICE / M::SM_WORD;
    constexpr uint64_t DST_LOCAL   = cmd::VectorLayout<2, 1, WORD_COUNT, 0, M::FIELDS_WORDS / 2>::bits;

    using LocalSrc = cmd::GmRows<{
        .rows              = 1,
        .row_bytes         = GM_SLICE,
        .pitch_bytes       = 0,
        .planes            = 2,
        .plane_pitch_bytes = PLANE_PITCH,
    }>;

    const uint64_t base_line = cmd::GmLine::from_bytes(cmd::Bytes{gm_base}).value;
    const uint64_t step_line =
        base_line + uint64_t(b0 * 8) * (M::GATE_K_GROUPS * M::GROUP_GM_LINES) + uint64_t(g0) * M::GROUP_GM_LINES;
    const uint64_t dst_word = uint64_t(slot) * M::SLOT_WORDS;

    uint64_t route = Load::template packedWeight<M::WEIGHT_BITS>();
    uint64_t buf   = 0;
    uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / M::GM_LINE, false) |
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

template<typename Config, unsigned GStep>
TK_DEVICE_INLINE void stage_zero_wb_step(Context &ctx, unsigned bank, unsigned slot) {
    using G                           = mg::W4Geom<Config>;
    using WB                          = cmd::WeightBufferCmd;
    constexpr unsigned MACRO_WORDS    = G::FIELDS_WORDS / G::MACROS;
    constexpr unsigned FRAGMENT_WORDS = MACRO_WORDS / 3;
    constexpr auto PARAMETERS         = cmd::WbLayout::BIAS;
    constexpr uint64_t BAND_SHAPE     = cmd::linearLayout(FRAGMENT_WORDS);
    const uint64_t base               = uint64_t(slot) * G::SLOT_WORDS;
    const uint64_t records_sm16       = base + G::FIELDS_WORDS;
#pragma unroll
    for (unsigned i = 0; i < G::MACROS; ++i) {
        const uint64_t plane_off = base + i * FRAGMENT_WORDS + (i >= 2 ? 4 * FRAGMENT_WORDS : 0);
        const cmd::SmWord addr0{plane_off};
        dma::loadWeight<0>(ctx, WB::target(bank, i), WB::control(addr0, cmd::WbWord{0}, mg::Signals::WB_BASE + i),
                           BAND_SHAPE, WB::buffer(addr0));
        if constexpr (GStep > 6) {
            const cmd::SmWord addr2{plane_off + 2 * FRAGMENT_WORDS};
            dma::loadWeight<0>(ctx, WB::target(bank, i),
                               WB::control(addr2, cmd::WbWord{2 * FRAGMENT_WORDS}, mg::Signals::WB_BAND2_BASE + i),
                               BAND_SHAPE, WB::buffer(addr2));
        }
    }
#pragma unroll
    for (unsigned i = 0; i < G::MACROS; ++i) {
        const cmd::SmWord addr{records_sm16 + G::RECORD_WORDS * i};
        dma::loadWeight<0>(ctx, WB::target(bank, i),
                           WB::control(addr, PARAMETERS, mg::Signals::WB_BASE + G::MACROS + i),
                           cmd::linearLayout(G::RECORD_WORDS), WB::buffer(addr));
    }
    sync::waitAll<mg::Signals::WB_BASE, 2 * G::MACROS>();
    if constexpr (GStep > 6) {
        sync::waitAll<mg::Signals::WB_BAND2_BASE, G::MACROS>();
    }
}

// Tail 9-K-group stripe (e.g. Gemma4 I=2112: 2 full blocks [B0, B0+2) + 64 tail channels at B0+2).
// Executed on Core 1 only; unused channels 576..767 of the 3-block stripe stay zero.
// Avoids TE KStep=1 completely by running Down with proven KStep=9.
template<typename Config>
TK_DEVICE inline unsigned run_tail_64c(Context &ctx, uint64_t gate_base, uint64_t up_base, uint64_t down_base,
                                       unsigned slot_cursor, bool first_stripe = false) {
    using M = MlpGeom<Config>;
    static_assert(M::TAIL_CH == 64);
    using A1                 = StripeAdapter<Config, 1>;
    using A3                 = StripeAdapter<Config, 3>;
    using Sm                 = typename Config::Sm;
    constexpr unsigned B0    = M::CORE0_B + M::CORE1_B;
    constexpr unsigned BT    = B0 + 2;
    constexpr unsigned K0    = B0 * 4;
    constexpr unsigned STEPS = (M::GATE_K_GROUPS + 15) / 16;
    constexpr unsigned REC   = M::RECORD_WORDS;
    const unsigned tile      = ctx.tileId;
    const uint64_t in_word   = Sm::input / M::SM_WORD;
    const uint64_t g_word    = Sm::gate / M::SM_WORD;
    const uint64_t u_word    = Sm::up / M::SM_WORD;
    const uint64_t g_off     = uint64_t(B0 * 8) * M::GATE_K_GROUPS * M::GROUP_GM_BYTES;
    static_assert(STEPS >= 1 && STEPS <= 4);

    // Tiles 1..3 never fetch mantissas into slot 0 during tail projection: zero slot 0 ONCE.
    // On tile 0, zero only the small record prefixes once.
    auto zero_tail_once = [&]() {
        device::barrier::rvWaitForAllCmd(ctx);
        const auto zero = vec::splat(0);
        if (tile != 0) {
            for (unsigned off = 0; off < M::SLOT_WORDS * M::SM_WORD; off += 64) {
                vec::write(Sm::slot0 + off, zero);
            }
        } else {
            for (unsigned s = 0; s < 3; ++s) {
                const unsigned base = Sm::slot0 + s * M::SLOT_WORDS * M::SM_WORD;
                for (unsigned off = M::FIELDS_WORDS * M::SM_WORD; off < M::SLOT_WORDS * M::SM_WORD; off += 64) {
                    vec::write(base + off, zero);
                }
            }
        }
        device::barrier::rvWaitForRvvDone(ctx);
        sync::command_barrier_4t(ctx);
    };

    {
        device::barrier::rvWaitForSyncCmdDone(ctx);
        const auto zero          = vec::splat(0);
        constexpr unsigned ACT_B = M::ROWS * 3 * 256 * 2 / M::TILES;
        for (unsigned off = 0; off < ACT_B; off += 64) {
            vec::write(Sm::gate + off, zero);
            vec::write(Sm::up + off, zero);
        }
        device::barrier::rvWaitForRvvDone(ctx);
    }

    auto project_tail_proj = [&](uint64_t proj_base, uint64_t out_word) {
        using TE   = cmd::TensorCmd;
        using Copy = cmd::SmDmaCmd;
        using cmd::TensorInput;
        using cmd::TensorOperand;
        using cmd::TensorOutput;
        using cmd::TensorShape;
        using cmd::TensorStrides;
        constexpr unsigned BITS = cmd::channel_bits_for_width(M::ROWS);
        constexpr TensorOperand PART{Sm::partial / M::SM_WORD, TensorStrides<16, 16>::bits};
        constexpr uint64_t IN_STRIDE = TensorStrides<0, M::GATE_K_GROUPS>::bits;
        constexpr unsigned E_B       = M::GATE_K_GROUPS * 32;
        constexpr unsigned S_B       = M::GATE_K_GROUPS * 64;
        const unsigned b128          = BT * 2;
        if (tile < 2) {
            const uint64_t off = uint64_t(tile * M::GATE_B128_TOT + b128) * M::GATE_K_GROUPS;
            cmd::LoadCmd<cmd::LinearDma<E_B>>::issue(ctx, proj_base + Config::GateExpOffset + off * 32,
                                                     Sm::tail_exp / M::SM_WORD, mg::Signals::LOAD_EXP);
            cmd::LoadCmd<cmd::LinearDma<S_B>>::issue(ctx, proj_base + Config::GateSigOffset + off * 64,
                                                     Sm::tail_sig / M::SM_WORD, mg::Signals::LOAD_SIG);
            sync::waitAll<mg::Signals::LOAD_EXP, 2>();
        }
        device::barrier::alignCmdInThisCore(ctx);

        auto stage_tail_fields = [&](unsigned g_off_s, unsigned g_step, unsigned cur_s) {
            if (tile < 2) {
                const uint64_t dst_base = uint64_t(cur_s) * M::SLOT_WORDS + M::FIELDS_WORDS + 2 * REC * tile;
                const uint64_t exp_dst  = dst_base + M::EXP_OFF_WORDS;
                const uint64_t sig_dst  = dst_base + M::SIG_OFF_WORDS;
                const uint64_t e_src    = Sm::tail_exp / M::SM_WORD + g_off_s * 2;
                const uint64_t s_src    = Sm::tail_sig / M::SM_WORD + g_off_s * 4;
                if (g_step == 16) {
                    mg::sm_copy(ctx, 0, mg::Signals::EXP_COPY_BASE + tile, e_src, exp_dst,
                                cmd::VectorLayout<3, 2, 6, REC, 6>::bits, cmd::VectorLayout<1, 3, 12, 24>::bits,
                                Copy::C16x16, REC / 2);
                    mg::sm_copy(ctx, 0, mg::Signals::SIG_COPY_BASE + tile, s_src, sig_dst,
                                cmd::VectorLayout<3, 2, 12, REC, 12>::bits, cmd::VectorLayout<1, 3, 24, 48>::bits, 0,
                                REC);
                } else if (g_step == 12) {
                    mg::sm_copy(ctx, 0, mg::Signals::EXP_COPY_BASE + tile, e_src, exp_dst,
                                cmd::VectorLayout<2, 2, 6, REC, 12>::bits, cmd::VectorLayout<1, 2, 12, 12>::bits,
                                Copy::C16x16);
                    mg::sm_copy(ctx, 0, mg::Signals::SIG_COPY_BASE + tile, s_src, sig_dst,
                                cmd::VectorLayout<2, 2, 12, REC, 24>::bits, cmd::VectorLayout<1, 2, 24, 24>::bits, 0);
                }
            }
            if (tile == 0) {
                sync::waitAll<mg::Signals::EXP_COPY_BASE, 2>();
                sync::waitAll<mg::Signals::SIG_COPY_BASE, 2>();
            }
            device::barrier::alignCmdInThisCore(ctx);
        };

        auto run_step = [&]<unsigned S>(std::integral_constant<unsigned, S>) {
            constexpr unsigned G_STEP = mg::step_groups<M::GATE_K_GROUPS, S, STEPS>();
            constexpr unsigned G_OFF  = mg::step_offset<M::GATE_K_GROUPS, S, STEPS>();
            const unsigned cur_s      = (slot_cursor + S) % 3;
            const unsigned bank       = (slot_cursor + S) & 1U;
            fetch_tail_mantissa<Config, G_STEP>(ctx, proj_base, BT, G_OFF, cur_s);
            stage_tail_fields(G_OFF, G_STEP, cur_s);
            if (tile == 0) {
                mg::stage_wb_step<A1, G_STEP>(ctx, bank, cur_s);
            } else {
                // Tiles 1..3 keep slot 0 permanently zeroed; only tile 0 computes the 64 real tail channels.
                stage_zero_wb_step<A1, G_STEP>(ctx, bank, 0);
            }
            if (S > 0) {
                wait(signals::kTensorDone);
            }
            constexpr bool FIRST = (S == 0);
            constexpr bool LAST  = (S + 1 == STEPS);
            constexpr auto OUT   = LAST ? TensorOutput::C16x16 : TensorOutput::C16x32;
            const uint64_t shape = TensorShape<G_STEP, 1, 1, BITS>::with_width(M::ROWS);
            const auto op        = TE::encode<16, TensorInput::C64C, OUT, true>(
                shape, {in_word + G_OFF, IN_STRIDE}, PART, FIRST ? TensorOperand{} : PART, LAST, bank);
            TE::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
            if constexpr (LAST) {
                wait(signals::kTensorDone);
                mg::scatter_block_128c<A3, 24>(ctx, M::ROWS, 2, out_word);
                device::barrier::rvWaitForAllCmd(ctx);
                sync::command_barrier_4t(ctx);
            }
        };

        run_step(std::integral_constant<unsigned, 0>{});
        if constexpr (STEPS >= 2) {
            run_step(std::integral_constant<unsigned, 1>{});
        }
        if constexpr (STEPS >= 3) {
            run_step(std::integral_constant<unsigned, 2>{});
        }
        if constexpr (STEPS >= 4) {
            run_step(std::integral_constant<unsigned, 3>{});
        }
        slot_cursor = (slot_cursor + STEPS) % 3;
    };

    // 1. Gate: 2 full blocks [B0, B0+2) + 64C tail at block 2 (BT = B0+2), stride 24 words.
    load_gate_stripe_scales<Config, 2>(ctx, gate_base, B0, 0);
    slot_cursor = mg::project_w4<A3, M::GATE_K_GROUPS, M::GATE_K_GROUPS, 2, 24>(
        ctx, M::ROWS, gate_base + g_off, in_word, g_word, slot_cursor, 0, false);
    zero_tail_once();
    project_tail_proj(gate_base, g_word);

    // 2. NL activation on all 3 blocks (channels 576..767 stay 0 after activation if NL(0)==0).
    nl::applyInPlace(g_word, M::ROWS * (3 * 256 * 2 / M::TILES) / M::GM_LINE, signals::kNlActivateDone);
    wait(signals::kNlActivateDone);

    // 3. Up: 2 full blocks [B0, B0+2) + 64C tail at block 2 (BT = B0+2), stride 24 words.
    mg::zero_weight_arena<A3>(ctx);
    load_gate_stripe_scales<Config, 2>(ctx, up_base, B0, 0);
    slot_cursor = mg::project_w4<A3, M::GATE_K_GROUPS, M::GATE_K_GROUPS, 2, 24>(
        ctx, M::ROWS, up_base + g_off, in_word, u_word, slot_cursor, 0, false);
    if (tile != 0) {
        device::barrier::rvWaitForAllCmd(ctx);
        const auto zero = vec::splat(0);
        for (unsigned off = 0; off < M::SLOT_WORDS * M::SM_WORD; off += 64) {
            vec::write(Sm::slot0 + off, zero);
        }
        device::barrier::rvWaitForRvvDone(ctx);
    }
    sync::command_barrier_4t(ctx);
    project_tail_proj(up_base, u_word);

    // 4. Multiply, saturate, 128C -> 256C, pack G32E8 (12 K-groups: 9 real + 3 zero) into Sm::gate.
    mg::pack_product<A3>(ctx, M::ROWS);

    // 5. Reset WB row 1 record prefixes before Down KStep=9 (project_tail_proj wrote GStep=16 rows).
    device::barrier::rvWaitForAllCmd(ctx);
    mg::zero_weight_arena<A3>(ctx);
    load_down_stripe_scales<Config, 9>(ctx, down_base, K0, 0);
    slot_cursor = project_down_slice<Config, 9, 12>(ctx, down_base, K0, g_word, Sm::accum / M::SM_WORD, slot_cursor,
                                                    0, !first_stripe, false);
    sync::command_barrier_4t(ctx);
    return slot_cursor;
}

template<typename Config>
TK_DEVICE inline void run_post_norm(Context &ctx) {
    if constexpr (Config::PostNorm) {
        using M = MlpGeom<Config>;
        tiiny::llm::rms_norm_128c<M::ROWS, M::HIDDEN>(ctx, M::ROWS, Config::Sm::accum, Config::Sm::post_norm_w,
                                                      Config::Sm::norm_scratch, Config::RmsNormEps);
    }
}

template<typename Config>
TK_DEVICE inline void reduce_and_store(Context &ctx) {
    using M              = MlpGeom<Config>;
    using Sm             = typename Config::Sm;
    using Slots          = typename Config::PortSlots;
    const unsigned rv    = ctx.hartId % 4;
    const auto *ports    = ctx.variableMemSpaces;
    const unsigned accum = Sm::accum / M::SM_WORD;
    const unsigned peer  = Sm::peer / M::SM_WORD;

    if constexpr (M::ROWS >= 8 && M::ROWS % 2 == 0 && !Config::PostNorm) {
        // Dual-core split reduction: Core 0 owns rows [0, HALF), Core 1 owns rows [HALF, ROWS).
        constexpr unsigned HALF       = M::ROWS / 2;
        constexpr uint64_t HALF_BYTES = uint64_t(HALF) * M::OUTPUT_BYTES;
        constexpr uint64_t HALF_WORDS = uint64_t(HALF) * M::OUTPUT_WORDS;
        using WsDma                   = cmd::LocalDma<{.rows = HALF, .row_bytes = M::OUTPUT_BYTES, .pitch_bytes = M::OUTPUT_BYTES}>;
        const unsigned core           = ctx.coreId;
        const unsigned send_row       = (core == 0) ? HALF : 0;
        const unsigned keep_row       = (core == 0) ? 0 : HALF;
        const uint64_t send_gm        = ports[Slots::Workspace] + (core == 0 ? 4ULL * HALF_BYTES : 0ULL) +
                                        uint64_t(ctx.tileId) * HALF_BYTES;
        const uint64_t recv_gm        = ports[Slots::Workspace] + (core == 0 ? 0ULL : 4ULL * HALF_BYTES) +
                                        uint64_t(ctx.tileId) * HALF_BYTES;
        if (rv == 0) {
            cmd::StoreCmd<WsDma>::issue(ctx, accum + send_row * M::OUTPUT_WORDS, send_gm, signals::kStoreDone);
            wait(signals::kStoreDone);
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForTilesInAllCores(ctx);
        if (rv == 0) {
            cmd::LoadCmd<WsDma>::issue(ctx, recv_gm, peer, signals::kReduceLoadDone);
            wait(signals::kReduceLoadDone);
            using VP             = cmd::VectorCmd;
            const unsigned my_ac = accum + keep_row * M::OUTPUT_WORDS;
            auto red_slice       = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
                const unsigned b    = HALF * U / 4;
                const unsigned n    = HALF * (U + 1) / 4 - b;
                const unsigned off  = b * M::OUTPUT_WORDS;
                const uint64_t span = cmd::linearLayout(n * M::OUTPUT_WORDS);
                const unsigned sig  = signals::kVectorReduceBase + U;
                VP::binary<U>(VP::Add, my_ac + off, peer + off, my_ac + off, span, span, VP::FP16, 0);
                if constexpr (Config::AddResidual) {
                    VP::saturate<U>(my_ac + off, span, sig, false);
                    VP::binary<U>(VP::Add, my_ac + off, Sm::residual / M::SM_WORD + off, my_ac + off, span, span,
                                  VP::FP16, 0);
                }
                VP::saturate<U>(my_ac + off, span, sig, true);
            };
            red_slice(std::integral_constant<unsigned, 0>{});
            red_slice(std::integral_constant<unsigned, 1>{});
            red_slice(std::integral_constant<unsigned, 2>{});
            red_slice(std::integral_constant<unsigned, 3>{});
            sync::waitAll<signals::kVectorReduceBase, 4>();

            // Store each core's HALF rows in parallel to Outputs[core * HALF : (core + 1) * HALF].
            using HalfAdapter     = HalfStripeAdapter<Config, M::STRIPE_B, HALF>;
            const uint64_t out_gm = ports[Slots::Output] + uint64_t(keep_row) * M::HIDDEN * sizeof(uint16_t);
            mg::transfer_128c<HalfAdapter, true>(ctx, my_ac, out_gm, signals::kStoreDone);
            device::barrier::rvWaitForAllCmd(ctx);
        }
        return;
    }

    if (ctx.coreId == 1 && rv == 0) {
        if constexpr (M::ROWS == 1) {
            cmd::StoreCmd<cmd::LinearDma<M::OUTPUT_BYTES>>::issue(ctx, accum,
                                                                  ports[Slots::Workspace] + ctx.tileId * M::OUTPUT_BYTES,
                                                                  signals::kStoreDone);
            wait(signals::kStoreDone);
        } else {
            using WsDma =
                cmd::LocalDma<{.rows = M::ROWS, .row_bytes = M::OUTPUT_BYTES, .pitch_bytes = M::OUTPUT_BYTES}>;
            const uint64_t ws_gm = ports[Slots::Workspace] + uint64_t(ctx.tileId) * M::ROWS * M::OUTPUT_BYTES;
            cmd::StoreCmd<WsDma>::issue(ctx, accum, ws_gm, signals::kStoreDone);
            wait(signals::kStoreDone);
        }
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
    if (ctx.coreId == 0) {
        if (rv == 0) {
            if constexpr (M::ROWS == 1) {
                cmd::LoadCmd<cmd::LinearDma<M::OUTPUT_BYTES>>::issue(
                    ctx, ports[Slots::Workspace] + ctx.tileId * M::OUTPUT_BYTES, peer, signals::kReduceLoadDone);
                wait(signals::kReduceLoadDone);
            } else {
                using WsDma =
                    cmd::LocalDma<{.rows = M::ROWS, .row_bytes = M::OUTPUT_BYTES, .pitch_bytes = M::OUTPUT_BYTES}>;
                const uint64_t ws_gm = ports[Slots::Workspace] + uint64_t(ctx.tileId) * M::ROWS * M::OUTPUT_BYTES;
                cmd::LoadCmd<WsDma>::issue(ctx, ws_gm, peer, signals::kReduceLoadDone);
                wait(signals::kReduceLoadDone);
            }
            using VP = cmd::VectorCmd;
            if constexpr (M::ROWS >= 4) {
                auto red_slice = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
                    const unsigned b    = M::ROWS * U / 4;
                    const unsigned n    = M::ROWS * (U + 1) / 4 - b;
                    const unsigned off  = b * M::OUTPUT_WORDS;
                    const uint64_t span = cmd::linearLayout(n * M::OUTPUT_WORDS);
                    const unsigned sig  = signals::kVectorReduceBase + U;
                    VP::binary<U>(VP::Add, accum + off, peer + off, accum + off, span, span, VP::FP16, 0);
                    if constexpr (Config::AddResidual) {
                        VP::saturate<U>(accum + off, span, sig, false);
                        VP::binary<U>(VP::Add, accum + off, Sm::residual / M::SM_WORD + off, accum + off, span, span,
                                      VP::FP16, 0);
                    }
                    VP::saturate<U>(accum + off, span, sig, true);
                };
                red_slice(std::integral_constant<unsigned, 0>{});
                red_slice(std::integral_constant<unsigned, 1>{});
                red_slice(std::integral_constant<unsigned, 2>{});
                red_slice(std::integral_constant<unsigned, 3>{});
                sync::waitAll<signals::kVectorReduceBase, 4>();
            } else {
                constexpr uint64_t SPAN = cmd::linearLayout(M::ROWS * M::OUTPUT_WORDS);
                VP::binary<0>(VP::Add, accum, peer, accum, SPAN, SPAN, VP::FP16, 0);
                if constexpr (Config::AddResidual) {
                    VP::saturate<0>(accum, SPAN, signals::kVectorReduceBase, false);
                    VP::binary<0>(VP::Add, accum, Sm::residual / M::SM_WORD, accum, SPAN, SPAN, VP::FP16, 0);
                }
                VP::saturate<0>(accum, SPAN, signals::kVectorReduceBase, true);
                wait(signals::kVectorReduceBase);
            }
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        if constexpr (Config::PostNorm) {
            device::barrierForRVsInThisTile(ctx);
            run_post_norm<Config>(ctx);
        }
        if (rv == 0) {
            mg::transfer_128c<StripeAdapter<Config, M::STRIPE_B>, true>(ctx, accum, ports[Slots::Output],
                                                                        signals::kStoreDone);
            device::barrier::rvWaitForAllCmd(ctx);
        }
    }
}

} // namespace tiiny::ffn::w4
