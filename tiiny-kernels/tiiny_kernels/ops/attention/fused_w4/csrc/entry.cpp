#include <tiiny/kernel.h>
#include "fused_w4_attn_config_gen.h"
#include "fused_w4_attn_d128.h"

namespace tiiny::attn::fused_w4 {
inline namespace TIINY_ENTRY {

using Config = gen::Config;
using A      = AttnGeom<Config>;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;

template<typename Cfg, unsigned Width, unsigned HalfRows>
struct HalfQkvAdapter : QkvAdapter<Cfg, Width> {
    static constexpr unsigned Rows     = HalfRows;
    static constexpr unsigned Capacity = HalfRows;
};

template<typename Cfg>
constexpr bool kSplitReduce = (AttnGeom<Cfg>::ROWS >= 8 && AttnGeom<Cfg>::ROWS % 2 == 0 && !Cfg::PostAttnNorm &&
                               !Cfg::FusePostNormRouter && !Cfg::FuseGemma4Router);

template<typename Cfg>
TK_DEVICE inline void load_post_norm_w(Context &ctx, unsigned sig) {
    if constexpr (Cfg::PostAttnNorm) {
        using A_     = AttnGeom<Cfg>;
        using QA_    = QkvAdapter<Cfg, A_::HIDDEN>;
        using NormW_ = mg::TileShard<QA_, 128, 1>;
        cmd::LoadCmd<typename NormW_::Transfer>::issue(
            ctx, ctx.variableMemSpaces[Cfg::PortSlots::PostAttnNorm] + ctx.tileId * NormW_::FRAGMENT,
            Cfg::Sm::post_norm_w / A_::SM_WORD, sig);
    } else if constexpr (Cfg::FusePostNormRouter) {
        using A_     = AttnGeom<Cfg>;
        using QA_    = QkvAdapter<Cfg, A_::HIDDEN>;
        using NormW_ = mg::TileShard<QA_, 128, 1>;
        cmd::LoadCmd<typename NormW_::Transfer>::issue(
            ctx, ctx.variableMemSpaces[Cfg::PortSlots::PostNorm] + ctx.tileId * NormW_::FRAGMENT,
            Cfg::Sm::post_norm_w / A_::SM_WORD, sig);
    } else {
        (void)ctx;
        (void)sig;
    }
}

template<typename Cfg>
TK_DEVICE inline void run_post_attn_norm(Context &ctx) {
    if constexpr (Cfg::PostAttnNorm) {
        using A_ = AttnGeom<Cfg>;
        llm::rms_norm_128c<A_::ROWS, A_::HIDDEN>(ctx, A_::ROWS, Cfg::Sm::raw, Cfg::Sm::post_norm_w,
                                                 Cfg::Sm::norm_scratch, Cfg::RmsNormEps);
    }
}

template<typename Cfg>
TK_DEVICE inline void run_qwen3_moe_router_epilogue(Context &ctx) {
    if constexpr (Cfg::FusePostNormRouter) {
        using A_   = AttnGeom<Cfg>;
        using QA_  = QkvAdapter<Cfg, A_::HIDDEN>;
        using Sm_  = typename Cfg::Sm;
        using TE   = cmd::TensorCmd;
        using Copy = cmd::SmDmaCmd;
        using VP   = cmd::VectorCmd;
        using cmd::TensorInput;
        using cmd::TensorOperand;
        using cmd::TensorOutput;
        using cmd::TensorShape;
        using cmd::TensorStrides;
        using cmd::VectorLayout;
        constexpr unsigned E = Cfg::NumExperts;
        static_assert(E == 128 && A_::K_GROUPS == 32);

        const unsigned rv = ctx.hartId % 4;
        const auto *ports = ctx.variableMemSpaces;

        // Core 0 currently holds `attended` in Sm::raw (128C). Normalize in-place for MoE input.
        llm::rms_norm_128c<A_::ROWS, A_::HIDDEN>(ctx, A_::ROWS, Sm_::raw, Sm_::post_norm_w, Sm_::norm_scratch,
                                                 Cfg::RmsNormEps);
        if (rv != 0) {
            return;
        }
        const unsigned tile = ctx.tileId;
        mg::transfer_128c<QA_, true>(ctx, Sm_::raw / 16, ports[Cfg::PortSlots::Normalized], done::REDUCE_S);

        // Pack normalized (128C) -> G32E8 in Sm::input (uses Sm::q_buf as scratch).
        // transfer_128c already waited on done::REDUCE_S; no extra rvWaitForAllCmd barrier needed.
        pack_128c_to_g32e8<Cfg, A_::HIDDEN>(ctx, Sm_::raw, Sm_::q_buf, Sm_::input);

        // Clear WB field records (4.6 KB) on slots 0..1 for inactive tiles 2..3 (tiles 0..1 overwrite all active
        // b128=0 records via sm_copy; tails were zeroed in Step 1).
        const auto zero               = vec::splat(0);
        constexpr unsigned REC_B      = 4 * 1152;
        constexpr unsigned STEP_EXP_B = 16 * 32;
        constexpr unsigned STEP_SIG_B = 16 * 64;
        if (tile >= 2) {
#pragma unroll
            for (unsigned s = 0; s < 2; ++s) {
                const size_t slot_b = Sm_::slot0 + size_t(s) * A_::SLOT_WORDS * A_::SM_WORD;
                for (unsigned off = 0; off < REC_B; off += 64) {
                    vec::write(slot_b + A_::FIELDS_WORDS * A_::SM_WORD + off, zero);
                }
            }
        }
#pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            const size_t s_base = (s == 0 ? Sm_::scale0 : Sm_::scale1) + STEP_EXP_B;
            const size_t p_base = (s == 0 ? Sm_::params0 : Sm_::params1) + STEP_SIG_B;
            for (unsigned off = 0; off < Cfg::ScaleTailBytes; off += 64) {
                vec::write(s_base + off, zero);
            }
            for (unsigned off = 0; off < Cfg::ParamsTailBytes; off += 64) {
                vec::write(p_base + off, zero);
            }
        }
        device::barrier::rvWaitForRvvDone(ctx);
        fence4(ctx);

        // Load both 16-K-group steps of router_proj (b128=0 only) via W4 2-plane unpack into slots 0..1 and scales.
        // Tile 0 holds (m[0], m[1]); tiles 1..3 receive broadcast (m[2], m[3]) while tiles 2..3 keep zero WB records.
        const uint64_t r_base       = ports[Cfg::PortSlots::RouterProj];
        const uint64_t base_line    = cmd::GmLine::from_bytes(cmd::Bytes{r_base}).value;
        using Load                  = cmd::GmDmaCmd;
        constexpr unsigned GM_SLICE = 16u * A_::ROUTER_GM_BYTES;
        constexpr unsigned SM_SLICE = 16u * 2048u;
        constexpr unsigned PP       = 32u * A_::ROUTER_GM_BYTES;
        constexpr unsigned W_LOC    = SM_SLICE / A_::SM_WORD;
        constexpr uint64_t DST_L    = VectorLayout<2, 1, W_LOC, 0, A_::FIELDS_WORDS / 2>::bits;
        using LocalSrc              = cmd::GmRows<{
            .rows              = 1,
            .row_bytes         = GM_SLICE,
            .pitch_bytes       = 0,
            .planes            = 2,
            .plane_pitch_bytes = PP,
        }>;
        for (unsigned s = 0; s < 2; ++s) {
            const unsigned g0 = s * 16;
            if (tile == 0) {
                const uint64_t step_line = base_line + uint64_t(g0) * A_::ROUTER_GM_LINES;
                const uint64_t dst_word  = uint64_t(s) * A_::SLOT_WORDS;
                {
                    uint64_t route = Load::template packedWeight<A_::ROUTER_WEIGHT_BITS>();
                    uint64_t buf   = 0;
                    uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / A_::GM_LINE, false) |
                                     (mg::Signals::MANTISSA_BASE + 2 * s);
                    uint64_t gm    = LocalSrc::Gm;
                    uint64_t chip  = LocalSrc::Extent;
                    Load::chipMask(1ULL << ctx.chipId, route);
                    Load::sourceChip(ctx.chipId, chip);
                    Load::targets(cmd::physical_mask(cmd::TileMask{0b1110U}, 0, 0).value << ctx.corePhyId, route);
                    Load::gmLine(step_line + 2 * 32 * A_::ROUTER_GM_LINES, gm);
                    Load::loadDestination(dst_word, ctrl);
                    Load::buffer(dst_word, buf);
                    Load::issue(chip, buf, DST_L, gm, route, ctrl);
                }
                {
                    uint64_t route = Load::template packedWeight<A_::ROUTER_WEIGHT_BITS>();
                    uint64_t buf   = 0;
                    uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / A_::GM_LINE, false) |
                                     (mg::Signals::MANTISSA_BASE + 2 * s + 1);
                    uint64_t gm    = LocalSrc::Gm;
                    uint64_t chip  = LocalSrc::Extent;
                    Load::chipMask(1ULL << ctx.chipId, route);
                    Load::sourceChip(ctx.chipId, chip);
                    Load::targets(cmd::physical_mask(cmd::TileMask{0b0001U}, 0, 0).value << ctx.corePhyId, route);
                    Load::gmLine(step_line, gm);
                    Load::loadDestination(dst_word, ctrl);
                    Load::buffer(dst_word, buf);
                    Load::issue(chip, buf, DST_L, gm, route, ctrl);
                }
            }
            const unsigned exp_dst = (s == 0 ? Sm_::scale0 : Sm_::scale1) / A_::SM_WORD;
            const unsigned sig_dst = (s == 0 ? Sm_::params0 : Sm_::params1) / A_::SM_WORD;
            const unsigned esig    = s == 0 ? mg::Signals::LOAD_EXP : mg::Signals::LOAD_EXP1;
            const unsigned ssig    = s == 0 ? mg::Signals::LOAD_SIG : mg::Signals::LOAD_SIG1;
            const uint64_t off_g   = uint64_t(tile) * 32 + g0;
            cmd::LoadCmd<cmd::LinearDma<STEP_EXP_B>>::issue(ctx, r_base + Cfg::RouterExpOffset + off_g * 32, exp_dst,
                                                            esig);
            cmd::LoadCmd<cmd::LinearDma<STEP_SIG_B>>::issue(ctx, r_base + Cfg::RouterSigOffset + off_g * 64, sig_dst,
                                                            ssig);
        }
        mg::wait_scales(0);
        mg::wait_scales(1);
        fence4(ctx);

        // Stage WB fields for b128=0 ONLY (tiles 2..3 keep zeroed records).
        constexpr unsigned REC = 1152 / A_::SM_WORD;
        for (unsigned s = 0; s < 2; ++s) {
            const uint64_t dst_base = uint64_t(s) * A_::SLOT_WORDS + A_::FIELDS_WORDS + 2 * REC * (tile % 2);
            const uint64_t exp_dst  = dst_base + 256 / A_::SM_WORD;
            const uint64_t sig_dst  = dst_base + (256 + 10 * 32) / A_::SM_WORD;
            const uint64_t s_base   = (s == 0 ? Sm_::scale0 : Sm_::scale1) / A_::SM_WORD;
            const uint64_t p_base   = (s == 0 ? Sm_::params0 : Sm_::params1) / A_::SM_WORD;
            const unsigned exp_sig  = mg::Signals::EXP_COPY_BASE + (tile % 2);
            const unsigned sig_sig  = mg::Signals::SIG_COPY_BASE + (tile % 2);
            mg::sm_copy(ctx, tile / 2, exp_sig, s_base, exp_dst, VectorLayout<3, 2, 6, REC, 6>::bits,
                        VectorLayout<1, 3, 12, 24>::bits, Copy::C16x16, REC / 2);
            if (tile < 2) {
                wait(mg::Signals::EXP_COPY_BASE);
                wait(mg::Signals::EXP_COPY_BASE + 1);
            }
            mg::sm_copy(ctx, tile / 2, sig_sig, p_base, sig_dst, VectorLayout<3, 2, 12, REC, 12>::bits,
                        VectorLayout<1, 3, 24, 48>::bits, 0, REC);
            if (tile < 2) {
                wait(mg::Signals::SIG_COPY_BASE);
                wait(mg::Signals::SIG_COPY_BASE + 1);
            }
            fence4(ctx);
        }

        // 2-step TE W4 GEMM -> Sm::partial (upper 128 channels zero).
        constexpr unsigned BITS      = cmd::channel_bits_for_width(A_::ROWS);
        constexpr uint64_t PART0_W   = Sm_::partial / A_::SM_WORD;
        constexpr uint64_t IN_STRIDE = TensorStrides<0, A_::IN_W>::bits;
        const uint64_t in_w          = Sm_::input / A_::SM_WORD;
        const TensorOperand PART{PART0_W, TensorStrides<16, 16>::bits};
        const uint64_t shape = TensorShape<16, 1, 1, BITS>::with_width(A_::ROWS);

        mg::stage_wb_step<QA_, 16>(ctx, 0, 0);
        const auto op0 = TE::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
            shape, {in_w, IN_STRIDE}, PART, TensorOperand{}, false, 0);
        TE::issue<true>(op0.control, op0.feature, op0.layout, op0.shape, op0.residual, op0.buffers);
        mg::stage_wb_step<QA_, 16>(ctx, 1, 1);
        wait(signals::kTensorDone);
        const auto op1 = TE::encode<16, TensorInput::C64C, TensorOutput::C16x16, true>(
            shape, {in_w + 16, IN_STRIDE}, PART, PART, true, 1);
        TE::issue<true>(op1.control, op1.feature, op1.layout, op1.shape, op1.residual, op1.buffers);
        wait(signals::kTensorDone);
        fence4(ctx);

        // Extract b128=0 logits (i=0, 1) directly into Sm::router_buf (128C: 4 SM words/row/tile).
        constexpr unsigned RB_W = Sm_::router_buf / A_::SM_WORD;
        const uint64_t r_src_l  = VectorLayout<1, 1, 2, 16, 0, cmd::Consecutive::Channels, BITS>::with_width(A_::ROWS);
        const uint64_t r_dst_l  = VectorLayout<1, 1, 2, 4, 0, cmd::Consecutive::Channels, BITS>::with_width(A_::ROWS);
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            mg::sm_copy(ctx, tile / 2 + 2 * (i % 2), mg::Signals::SCATTER_BASE + (tile % 2), PART0_W + 4 * i,
                        RB_W + 2 * (tile % 2), r_dst_l, r_src_l, Copy::C16x16);
        }
        sync::waitAll<mg::Signals::SCATTER_BASE, 2>();
        fence4(ctx);

        // Row-sharded VP softmax over E=128 FP16 (16 SM words/row) inside Sm::raw.
        constexpr unsigned R_LOCAL = (A_::ROWS == 1) ? 1 : (A_::ROWS / 4);
        constexpr unsigned L_BITS  = cmd::channel_bits_for_width(R_LOCAL);
        const uint64_t gather_src =
            VectorLayout<1, 1, 4, 4, 0, cmd::Consecutive::Channels, L_BITS>::with_width(R_LOCAL);
        const uint64_t gather_dst =
            VectorLayout<1, 1, 4, 16, 0, cmd::Consecutive::Channels, L_BITS>::with_width(R_LOCAL);
        const uint64_t raw_w = Sm_::raw / A_::SM_WORD;
        const uint64_t tmp_w = Sm_::q_buf / A_::SM_WORD;
        const unsigned sig_g = done::WEIGHT + tile;
        if constexpr (A_::ROWS == 1) {
            mg::sm_copy(ctx, 0, sig_g, RB_W, raw_w + tile * 4, gather_dst, gather_src, 0);
            if (tile == 0) {
                sync::waitAll<done::WEIGHT, 4>();
            }
        } else {
#pragma unroll
            for (unsigned dt = 0; dt < 4; ++dt) {
                mg::sm_copy(ctx, dt, sig_g, RB_W + uint64_t(dt * R_LOCAL) * 4, raw_w + tile * 4, gather_dst, gather_src,
                            0);
            }
            sync::waitAll<done::WEIGHT, 4>();
        }
        fence4(ctx);

        if (A_::ROWS > 1 || tile == 0) {
            constexpr uint64_t ROW_L    = cmd::linearLayout(16);
            constexpr uint64_t SCALAR_L = cmd::linearLayout(4);
            const unsigned max_w        = tmp_w;
            const unsigned sum_w        = tmp_w + R_LOCAL * 4;
            const unsigned inv_w        = tmp_w + 2 * R_LOCAL * 4;
            if constexpr (R_LOCAL >= 4 && R_LOCAL % 4 == 0) {
                for (unsigned r = 0; r < R_LOCAL; r += 4) {
                    const bool last = (r + 4 >= R_LOCAL);
                    auto red_max    = [&]<unsigned VPU>(std::integral_constant<unsigned, VPU>) {
                        const unsigned rw = raw_w + (r + VPU) * 16;
                        const unsigned mw = max_w + (r + VPU) * 4;
                        const auto ctrl =
                            VP::Input | VP::addresses(rw, mw) | (last ? (VP::Sync | (done::ROW0 + VPU)) : 0);
                        vector::issueSplit<VPU>(VP::whole_row_max(32), ctrl, ROW_L, VP::buffers(rw, mw), 0);
                    };
                    red_max(std::integral_constant<unsigned, 0>{});
                    red_max(std::integral_constant<unsigned, 1>{});
                    red_max(std::integral_constant<unsigned, 2>{});
                    red_max(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<done::ROW0, 4>();
                for (unsigned r = 0; r < R_LOCAL; r += 4) {
                    const bool last = (r + 4 >= R_LOCAL);
                    auto sub_vp     = [&]<unsigned VPU>(std::integral_constant<unsigned, VPU>) {
                        const unsigned rr = r + VPU;
                        VP::binary<VPU>(VP::Sub | VP::BroadcastScalar, raw_w + rr * 16, max_w + rr * 4, raw_w + rr * 16,
                                        ROW_L, ROW_L, VP::FP16, last ? (VP::Sync | (done::ROW0 + VPU)) : 0);
                    };
                    sub_vp(std::integral_constant<unsigned, 0>{});
                    sub_vp(std::integral_constant<unsigned, 1>{});
                    sub_vp(std::integral_constant<unsigned, 2>{});
                    sub_vp(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<done::ROW0, 4>();
                nl::applyInPlace(raw_w, R_LOCAL * 4, done::RESULT);
                wait(done::RESULT);
                for (unsigned r = 0; r < R_LOCAL; r += 4) {
                    const bool last = (r + 4 >= R_LOCAL);
                    auto red_sum    = [&]<unsigned VPU>(std::integral_constant<unsigned, VPU>) {
                        const unsigned rw = raw_w + (r + VPU) * 16;
                        const unsigned sw = sum_w + (r + VPU) * 4;
                        const auto ctrl =
                            VP::FP16 | VP::addresses(rw, sw) | (last ? (VP::Sync | (done::ROW0 + VPU)) : 0);
                        vector::issue<VPU>(VP::whole_row_sum(32), ctrl, SCALAR_L, ROW_L, VP::buffers(rw, sw));
                    };
                    red_sum(std::integral_constant<unsigned, 0>{});
                    red_sum(std::integral_constant<unsigned, 1>{});
                    red_sum(std::integral_constant<unsigned, 2>{});
                    red_sum(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<done::ROW0, 4>();
                constexpr uint64_t RED_L = cmd::linearLayout(R_LOCAL * 4);
                vector::issueSplit<0>(VP::Reciprocal, VP::FP16 | VP::addresses(sum_w, inv_w), RED_L, RED_L,
                                      VP::buffers(sum_w, inv_w));
                VP::saturate<0>(inv_w, RED_L, done::RESULT, true);
                wait(done::RESULT);
                for (unsigned r = 0; r < R_LOCAL; r += 4) {
                    const bool last = (r + 4 >= R_LOCAL);
                    auto mul_vp     = [&]<unsigned VPU>(std::integral_constant<unsigned, VPU>) {
                        const unsigned rr = r + VPU;
                        VP::binary<VPU>(VP::Mul | VP::BroadcastScalar, raw_w + rr * 16, inv_w + rr * 4, raw_w + rr * 16,
                                        ROW_L, ROW_L, VP::FP16, last ? (VP::Sync | (done::ROW0 + VPU)) : 0);
                    };
                    mul_vp(std::integral_constant<unsigned, 0>{});
                    mul_vp(std::integral_constant<unsigned, 1>{});
                    mul_vp(std::integral_constant<unsigned, 2>{});
                    mul_vp(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<done::ROW0, 4>();
            } else {
                for (unsigned r = 0; r < R_LOCAL; ++r) {
                    const unsigned rw = raw_w + r * 16;
                    const unsigned mw = max_w + r * 4;
                    const unsigned sw = sum_w + r * 4;
                    const unsigned iw = inv_w + r * 4;
                    vector::issueSplit<0>(VP::whole_row_max(32),
                                          VP::Input | VP::addresses(rw, mw) | VP::Sync | done::RESULT, ROW_L,
                                          VP::buffers(rw, mw), 0);
                    wait(done::RESULT);
                    VP::binary<0>(VP::Sub | VP::BroadcastScalar, rw, mw, rw, ROW_L, ROW_L, VP::FP16,
                                  VP::Sync | done::RESULT);
                    wait(done::RESULT);
                    nl::applyInPlace(rw, 4, done::RESULT);
                    wait(done::RESULT);
                    vector::issue<0>(VP::whole_row_sum(32), VP::FP16 | VP::addresses(rw, sw) | VP::Sync | done::RESULT,
                                     SCALAR_L, ROW_L, VP::buffers(rw, sw));
                    wait(done::RESULT);
                    vector::issueSplit<0>(VP::Reciprocal, VP::FP16 | VP::addresses(sw, iw), SCALAR_L, SCALAR_L,
                                          VP::buffers(sw, iw));
                    VP::saturate<0>(iw, SCALAR_L, done::RESULT, true);
                    wait(done::RESULT);
                    VP::binary<0>(VP::Mul | VP::BroadcastScalar, rw, iw, rw, ROW_L, ROW_L, VP::FP16,
                                  VP::Sync | done::RESULT);
                    wait(done::RESULT);
                }
            }
        }
        fence4(ctx);

        // Scatter softmax probabilities back to Sm::router_buf (128C) and store to Probs port.
        if constexpr (A_::ROWS == 1) {
            if (tile == 0) {
#pragma unroll
                for (unsigned dt = 0; dt < 4; ++dt) {
                    mg::sm_copy(ctx, dt, done::WEIGHT, raw_w + dt * 4, RB_W, gather_src, gather_dst, 0);
                }
            }
            wait(done::WEIGHT);
        } else {
#pragma unroll
            for (unsigned dt = 0; dt < 4; ++dt) {
                mg::sm_copy(ctx, dt, sig_g, raw_w + dt * 4, RB_W + uint64_t(tile * R_LOCAL) * 4, gather_src, gather_dst,
                            0);
            }
            sync::waitAll<done::WEIGHT, 4>();
        }
        fence4(ctx);

        using StoreProbs = cmd::LocalDma<{.rows = A_::ROWS, .row_bytes = 64, .pitch_bytes = 256},
                                         {.rows = A_::ROWS, .row_bytes = 64, .pitch_bytes = 64}>;
        cmd::StoreCmd<StoreProbs>::issue(ctx, RB_W, ports[Cfg::PortSlots::Probs] + uint64_t(tile) * 64, done::REDUCE_S);
        wait(done::REDUCE_S);
        device::barrier::rvWaitForAllCmd(ctx);
    }
}

template<typename Cfg>
TK_DEVICE inline void load_gemma4_router_weights(Context &ctx, unsigned sig0, unsigned sig1) {
    if constexpr (Cfg::FuseGemma4Router) {
        if (ctx.coreId == 0) {
            using A_          = AttnGeom<Cfg>;
            using QA_         = QkvAdapter<Cfg, A_::HIDDEN>;
            using NormW_      = mg::TileShard<QA_, 128, 1>;
            const auto *ports = ctx.variableMemSpaces;
            cmd::LoadCmd<typename NormW_::Transfer>::issue(
                ctx, ports[Cfg::PortSlots::PreFfn2Norm] + ctx.tileId * NormW_::FRAGMENT,
                Cfg::Sm::pre_ffn2_norm_w / A_::SM_WORD, sig0);
            cmd::LoadCmd<typename NormW_::Transfer>::issue(
                ctx, ports[Cfg::PortSlots::RouterScale] + ctx.tileId * NormW_::FRAGMENT,
                Cfg::Sm::router_scale_w / A_::SM_WORD, sig1);
        }
    } else {
        (void)ctx;
        (void)sig0;
        (void)sig1;
    }
}

template<typename Cfg, unsigned GStep>
TK_DEVICE inline void stage_router_b128_fields(Context &ctx, unsigned slot, unsigned scale_buf) {
    using A_   = AttnGeom<Cfg>;
    using Copy = cmd::SmDmaCmd;
    using cmd::VectorLayout;
    const unsigned tile     = ctx.tileId;
    constexpr unsigned REC  = 1152 / A_::SM_WORD;
    const uint64_t dst_base = uint64_t(slot) * A_::SLOT_WORDS + A_::FIELDS_WORDS + 2 * REC * (tile % 2);
    const uint64_t exp_dst  = dst_base + 256 / A_::SM_WORD;
    const uint64_t sig_dst  = dst_base + (256 + 10 * 32) / A_::SM_WORD;
    const uint64_t s_base   = (scale_buf == 0 ? Cfg::Sm::scale0 : Cfg::Sm::scale1) / A_::SM_WORD;
    const uint64_t p_base   = (scale_buf == 0 ? Cfg::Sm::params0 : Cfg::Sm::params1) / A_::SM_WORD;
    const unsigned exp_sig  = mg::Signals::EXP_COPY_BASE + (tile % 2);
    const unsigned sig_sig  = mg::Signals::SIG_COPY_BASE + (tile % 2);
    if constexpr (GStep == 16) {
        mg::sm_copy(ctx, tile / 2, exp_sig, s_base, exp_dst, VectorLayout<3, 2, 6, REC, 6>::bits,
                    VectorLayout<1, 3, 12, 24>::bits, Copy::C16x16, REC / 2);
        if (tile < 2) {
            wait(mg::Signals::EXP_COPY_BASE);
            wait(mg::Signals::EXP_COPY_BASE + 1);
        }
        mg::sm_copy(ctx, tile / 2, sig_sig, p_base, sig_dst, VectorLayout<3, 2, 12, REC, 12>::bits,
                    VectorLayout<1, 3, 24, 48>::bits, 0, REC);
        if (tile < 2) {
            wait(mg::Signals::SIG_COPY_BASE);
            wait(mg::Signals::SIG_COPY_BASE + 1);
        }
    } else if constexpr (GStep == 12) {
        mg::sm_copy(ctx, tile / 2, exp_sig, s_base, exp_dst, VectorLayout<2, 2, 6, REC, 12>::bits,
                    VectorLayout<1, 2, 12, 12>::bits, Copy::C16x16);
        if (tile < 2) {
            wait(mg::Signals::EXP_COPY_BASE);
            wait(mg::Signals::EXP_COPY_BASE + 1);
        }
        mg::sm_copy(ctx, tile / 2, sig_sig, p_base, sig_dst, VectorLayout<2, 2, 12, REC, 24>::bits,
                    VectorLayout<1, 2, 24, 24>::bits, 0);
        if (tile < 2) {
            wait(mg::Signals::SIG_COPY_BASE);
            wait(mg::Signals::SIG_COPY_BASE + 1);
        }
    }
    fence4(ctx);
}

template<typename Cfg, unsigned GStep>
TK_DEVICE inline void load_router_w4_step(Context &ctx, uint64_t r_base, unsigned g0, unsigned slot,
                                          unsigned scale_buf) {
    using A_   = AttnGeom<Cfg>;
    using Load = cmd::GmDmaCmd;
    using cmd::VectorLayout;
    const unsigned tile         = ctx.tileId;
    constexpr unsigned GM_SLICE = GStep * A_::ROUTER_GM_BYTES;
    constexpr unsigned SM_SLICE = GStep * 2048u;
    constexpr unsigned PP       = A_::K_GROUPS * A_::ROUTER_GM_BYTES;
    constexpr unsigned W_LOC    = SM_SLICE / A_::SM_WORD;
    constexpr uint64_t DST_L    = VectorLayout<2, 1, W_LOC, 0, A_::FIELDS_WORDS / 2>::bits;
    using LocalSrc              = cmd::GmRows<{
        .rows              = 1,
        .row_bytes         = GM_SLICE,
        .pitch_bytes       = 0,
        .planes            = 2,
        .plane_pitch_bytes = PP,
    }>;
    if (tile == 0) {
        const uint64_t base_line = cmd::GmLine::from_bytes(cmd::Bytes{r_base}).value;
        const uint64_t step_line = base_line + uint64_t(g0) * A_::ROUTER_GM_LINES;
        const uint64_t dst_word  = uint64_t(slot) * A_::SLOT_WORDS;
        {
            uint64_t route = Load::template packedWeight<A_::ROUTER_WEIGHT_BITS>();
            uint64_t buf   = 0;
            uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / A_::GM_LINE, false) |
                             (mg::Signals::MANTISSA_BASE + 2 * slot);
            uint64_t gm    = LocalSrc::Gm;
            uint64_t chip  = LocalSrc::Extent;
            Load::chipMask(1ULL << ctx.chipId, route);
            Load::sourceChip(ctx.chipId, chip);
            Load::targets(cmd::physical_mask(cmd::TileMask{0b1110U}, 0, 0).value << ctx.corePhyId, route);
            Load::gmLine(step_line + 2 * A_::K_GROUPS * A_::ROUTER_GM_LINES, gm);
            Load::loadDestination(dst_word, ctrl);
            Load::buffer(dst_word, buf);
            Load::issue(chip, buf, DST_L, gm, route, ctrl);
        }
        {
            uint64_t route = Load::template packedWeight<A_::ROUTER_WEIGHT_BITS>();
            uint64_t buf   = 0;
            uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / A_::GM_LINE, false) |
                             (mg::Signals::MANTISSA_BASE + 2 * slot + 1);
            uint64_t gm    = LocalSrc::Gm;
            uint64_t chip  = LocalSrc::Extent;
            Load::chipMask(1ULL << ctx.chipId, route);
            Load::sourceChip(ctx.chipId, chip);
            Load::targets(cmd::physical_mask(cmd::TileMask{0b0001U}, 0, 0).value << ctx.corePhyId, route);
            Load::gmLine(step_line, gm);
            Load::loadDestination(dst_word, ctrl);
            Load::buffer(dst_word, buf);
            Load::issue(chip, buf, DST_L, gm, route, ctrl);
        }
    }
    const unsigned exp_dst = (scale_buf == 0 ? Cfg::Sm::scale0 : Cfg::Sm::scale1) / A_::SM_WORD;
    const unsigned sig_dst = (scale_buf == 0 ? Cfg::Sm::params0 : Cfg::Sm::params1) / A_::SM_WORD;
    const unsigned esig    = scale_buf == 0 ? mg::Signals::LOAD_EXP : mg::Signals::LOAD_EXP1;
    const unsigned ssig    = scale_buf == 0 ? mg::Signals::LOAD_SIG : mg::Signals::LOAD_SIG1;
    const uint64_t off_g   = uint64_t(tile) * A_::K_GROUPS + g0;
    cmd::LoadCmd<cmd::LinearDma<GStep * 32>>::issue(ctx, r_base + Cfg::RouterExpOffset + off_g * 32, exp_dst, esig);
    cmd::LoadCmd<cmd::LinearDma<GStep * 64>>::issue(ctx, r_base + Cfg::RouterSigOffset + off_g * 64, sig_dst, ssig);
}

template<typename Cfg>
TK_DEVICE inline void run_gemma4_router_epilogue(Context &ctx) {
    if constexpr (Cfg::FuseGemma4Router) {
        using A_   = AttnGeom<Cfg>;
        using QA_  = QkvAdapter<Cfg, A_::HIDDEN>;
        using Sm_  = typename Cfg::Sm;
        using TE   = cmd::TensorCmd;
        using Copy = cmd::SmDmaCmd;
        using VP   = cmd::VectorCmd;
        using cmd::TensorInput;
        using cmd::TensorOperand;
        using cmd::TensorOutput;
        using cmd::TensorShape;
        using cmd::TensorStrides;
        using cmd::VectorLayout;
        static_assert(A_::ROWS == 1 && Cfg::NumExperts == 128 && A_::K_GROUPS == 44);

        const unsigned rv    = ctx.hartId % 4;
        const unsigned tile  = ctx.tileId;
        const auto *ports    = ctx.variableMemSpaces;
        constexpr auto RAW_W = Sm_::raw / A_::SM_WORD;
        constexpr auto SAV_W = Sm_::attended_save / A_::SM_WORD;
        constexpr auto H_L   = cmd::linearLayout(A_::H_ROW_W);

        // Save attended (128C) so we can compute both pre_ffn2_norm and router input.
        if (rv == 0) {
            mg::sm_copy(ctx, tile, done::RESULT, RAW_W, SAV_W, H_L, H_L, 0);
            wait(done::RESULT);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // 1. moe_hidden = rms_norm(attended, pre_ffn2_norm_w) -> store Slots::MoeHidden.
        llm::rms_norm_128c<1, A_::HIDDEN>(ctx, 1, Sm_::raw, Sm_::pre_ffn2_norm_w, Sm_::norm_scratch, Cfg::RmsNormEps);
        if (rv == 0) {
            mg::transfer_128c<QA_, true>(ctx, RAW_W, ports[Cfg::PortSlots::MoeHidden], done::REDUCE_S);
            mg::sm_copy(ctx, tile, done::RESULT, SAV_W, RAW_W, H_L, H_L, 0);
            wait(done::RESULT);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // 2. router_in = rms_norm(attended, router_scale_w) * hidden_size**-0.5 -> pack G32E8.
        llm::rms_norm_128c<1, A_::HIDDEN>(ctx, 1, Sm_::raw, Sm_::router_scale_w, Sm_::norm_scratch, Cfg::RmsNormEps);
        if (rv != 0) {
            return;
        }
        const uint16_t inv_bits = llm::f32_to_fp16_u16(Cfg::RouterRootInv);
        VP::scaleScalar<0>(RAW_W, RAW_W, inv_bits, H_L, 0);
        VP::saturate<0>(RAW_W, H_L, done::RESULT, true);
        wait(done::RESULT);
        device::barrier::rvWaitForSyncCmdDone(ctx);
        pack_128c_to_g32e8<Cfg, A_::HIDDEN>(ctx, Sm_::raw, Sm_::q_buf, Sm_::input);

        // Zero WB records on slots 0..2 for inactive tiles 2..3 and tail bytes on scale0/1/params0/1 with VP.
        constexpr unsigned REC_W = (4 * 1152) / A_::SM_WORD;
        if (tile >= 2) {
#pragma unroll
            for (unsigned s = 0; s < 3; ++s) {
                const unsigned slot_w = (Sm_::slot0 / A_::SM_WORD) + s * A_::SLOT_WORDS + A_::FIELDS_WORDS;
                VP::clear_bytes<0>(slot_w, cmd::linearLayout(REC_W), done::RESULT);
                wait(done::RESULT);
            }
        }
        if constexpr (Cfg::ScaleTailBytes > 0) {
            constexpr unsigned ST_W = Cfg::ScaleTailBytes / A_::SM_WORD;
            VP::clear_bytes<0>((Sm_::scale0 + 16 * 32) / A_::SM_WORD, cmd::linearLayout(ST_W), done::RESULT);
            wait(done::RESULT);
            VP::clear_bytes<0>((Sm_::scale1 + 16 * 32) / A_::SM_WORD, cmd::linearLayout(ST_W), done::RESULT);
            wait(done::RESULT);
        }
        if constexpr (Cfg::ParamsTailBytes > 0) {
            constexpr unsigned PT_W = Cfg::ParamsTailBytes / A_::SM_WORD;
            VP::clear_bytes<0>((Sm_::params0 + 16 * 64) / A_::SM_WORD, cmd::linearLayout(PT_W), done::RESULT);
            wait(done::RESULT);
            VP::clear_bytes<0>((Sm_::params1 + 16 * 64) / A_::SM_WORD, cmd::linearLayout(PT_W), done::RESULT);
            wait(done::RESULT);
        }
        fence4(ctx);

        // 3. 3-step W4 router GEMM (44 K-groups = 16 + 16 + 12) -> Sm::partial.
        const uint64_t r_base        = ports[Cfg::PortSlots::RouterProj];
        constexpr unsigned BITS      = cmd::channel_bits_for_width(1);
        constexpr uint64_t PART0_W   = Sm_::partial / A_::SM_WORD;
        constexpr uint64_t IN_STRIDE = TensorStrides<0, A_::IN_W>::bits;
        const uint64_t in_w          = Sm_::input / A_::SM_WORD;
        const TensorOperand PART{PART0_W, TensorStrides<16, 16>::bits};

        load_router_w4_step<Cfg, 16>(ctx, r_base, 0, 0, 0);
        load_router_w4_step<Cfg, 16>(ctx, r_base, 16, 1, 1);
        mg::wait_scales(0);
        stage_router_b128_fields<Cfg, 16>(ctx, 0, 0);
        mg::stage_wb_step<QA_, 16>(ctx, 0, 0);
        const auto op0 = TE::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
            TensorShape<16, 1, 1, BITS>::with_width(1), {in_w, IN_STRIDE}, PART, TensorOperand{}, false, 0);
        TE::issue<true>(op0.control, op0.feature, op0.layout, op0.shape, op0.residual, op0.buffers);

        mg::wait_scales(1);
        stage_router_b128_fields<Cfg, 16>(ctx, 1, 1);
        load_router_w4_step<Cfg, 12>(ctx, r_base, 32, 2, 0);
        mg::stage_wb_step<QA_, 16>(ctx, 1, 1);
        wait(signals::kTensorDone);
        const auto op1 = TE::encode<16, TensorInput::C64C, TensorOutput::C16x32, true>(
            TensorShape<16, 1, 1, BITS>::with_width(1), {in_w + 16, IN_STRIDE}, PART, PART, true, 1);
        TE::issue<true>(op1.control, op1.feature, op1.layout, op1.shape, op1.residual, op1.buffers);

        mg::wait_scales(0);
        stage_router_b128_fields<Cfg, 12>(ctx, 2, 0);
        mg::stage_wb_step<QA_, 12>(ctx, 0, 2);
        wait(signals::kTensorDone);
        const auto op2 = TE::encode<12, TensorInput::C64C, TensorOutput::C16x16, true>(
            TensorShape<12, 1, 1, BITS>::with_width(1), {in_w + 32, IN_STRIDE}, PART, PART, true, 0);
        TE::issue<true>(op2.control, op2.feature, op2.layout, op2.shape, op2.residual, op2.buffers);
        wait(signals::kTensorDone);
        fence4(ctx);

        // 4. Extract b128=0 logits into Sm::router_buf, run Softmax(128) on tile 0, store Probs.
        constexpr unsigned RB_W = Sm_::router_buf / A_::SM_WORD;
        const uint64_t r_src_l  = VectorLayout<1, 1, 2, 16, 0, cmd::Consecutive::Channels, BITS>::with_width(1);
        const uint64_t r_dst_l  = VectorLayout<1, 1, 2, 4, 0, cmd::Consecutive::Channels, BITS>::with_width(1);
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            mg::sm_copy(ctx, tile / 2 + 2 * (i % 2), mg::Signals::SCATTER_BASE + (tile % 2), PART0_W + 4 * i,
                        RB_W + 2 * (tile % 2), r_dst_l, r_src_l, Copy::C16x16);
        }
        sync::waitAll<mg::Signals::SCATTER_BASE, 2>();
        fence4(ctx);

        constexpr unsigned G_BITS = cmd::channel_bits_for_width(1);
        constexpr uint64_t G_SRC  = VectorLayout<1, 1, 4, 4, 0, cmd::Consecutive::Channels, G_BITS>::with_width(1);
        constexpr uint64_t G_DST  = VectorLayout<1, 1, 4, 16, 0, cmd::Consecutive::Channels, G_BITS>::with_width(1);
        const uint64_t tmp_w      = Sm_::q_buf / A_::SM_WORD;
        mg::sm_copy(ctx, 0, done::WEIGHT + tile, RB_W, RAW_W + tile * 4, G_DST, G_SRC, 0);
        if (tile == 0) {
            sync::waitAll<done::WEIGHT, 4>();
        }
        fence4(ctx);
        if (tile == 0) {
            constexpr uint64_t ROW_L    = cmd::linearLayout(16);
            constexpr uint64_t SCALAR_L = cmd::linearLayout(4);
            const unsigned mw           = tmp_w;
            const unsigned sw           = tmp_w + 4;
            const unsigned iw           = tmp_w + 8;
            vector::issueSplit<0>(VP::whole_row_max(32), VP::Input | VP::addresses(RAW_W, mw) | VP::Sync | done::RESULT,
                                  ROW_L, VP::buffers(RAW_W, mw), 0);
            wait(done::RESULT);
            VP::binary<0>(VP::Sub | VP::BroadcastScalar, RAW_W, mw, RAW_W, ROW_L, ROW_L, VP::FP16,
                          VP::Sync | done::RESULT);
            wait(done::RESULT);
            nl::applyInPlace(RAW_W, 4, done::RESULT);
            wait(done::RESULT);
            vector::issue<0>(VP::whole_row_sum(32), VP::FP16 | VP::addresses(RAW_W, sw) | VP::Sync | done::RESULT,
                             SCALAR_L, ROW_L, VP::buffers(RAW_W, sw));
            wait(done::RESULT);
            vector::issueSplit<0>(VP::Reciprocal, VP::FP16 | VP::addresses(sw, iw), SCALAR_L, SCALAR_L,
                                  VP::buffers(sw, iw));
            VP::saturate<0>(iw, SCALAR_L, done::RESULT, true);
            wait(done::RESULT);
            VP::binary<0>(VP::Mul | VP::BroadcastScalar, RAW_W, iw, RAW_W, ROW_L, ROW_L, VP::FP16,
                          VP::Sync | done::RESULT);
            wait(done::RESULT);
        }
        fence4(ctx);
        if (tile == 0) {
#pragma unroll
            for (unsigned dt = 0; dt < 4; ++dt) {
                mg::sm_copy(ctx, dt, done::WEIGHT, RAW_W + dt * 4, RB_W, G_SRC, G_DST, 0);
            }
        }
        wait(done::WEIGHT);
        fence4(ctx);
        using StoreProbs = cmd::LocalDma<{.rows = 1, .row_bytes = 64, .pitch_bytes = 256},
                                         {.rows = 1, .row_bytes = 64, .pitch_bytes = 64}>;
        cmd::StoreCmd<StoreProbs>::issue(ctx, RB_W, ports[Cfg::PortSlots::Probs] + uint64_t(tile) * 64, done::REDUCE_S);
        wait(done::REDUCE_S);
        device::barrier::rvWaitForAllCmd(ctx);
    }
}

template<typename Cfg>
TK_DEVICE inline void save_residual_128c(Context &ctx) {
    if constexpr (Cfg::AddResidual && AttnGeom<Cfg>::ROWS > 1) {
        using A_  = AttnGeom<Cfg>;
        using Sm_ = typename Cfg::Sm;
        if constexpr (kSplitReduce<Cfg>) {
            constexpr unsigned HALF   = A_::ROWS / 2;
            constexpr unsigned N_BLK  = A_::HIDDEN / 256;
            constexpr unsigned T_BITS = cmd::channel_bits_for_width(HALF * N_BLK);
            const unsigned tile       = ctx.tileId;
            const uint64_t s_lay =
                cmd::VectorLayout<1, 1, 4, 8, 0, cmd::Consecutive::Channels, T_BITS>::with_width(HALF * N_BLK);
            const uint64_t src_w = Sm_::raw / A_::SM_WORD + uint64_t(ctx.coreId * HALF) * A_::H_ROW_W;
            const uint64_t dst_w = Sm_::residual / A_::SM_WORD;
            const unsigned sig   = done::EXCHANGE + (tile / 2);
            const unsigned slot  = (tile / 2) * 4;
            fence4(ctx);
            mg::sm_copy(ctx, (tile & 1U) * 2, sig, src_w, dst_w + slot, s_lay, s_lay);
            mg::sm_copy(ctx, (tile & 1U) * 2 + 1, sig, src_w + 4, dst_w + slot, s_lay, s_lay);
            wait(done::EXCHANGE);
            wait(done::EXCHANGE + 1);
            fence4(ctx);
        } else if (ctx.coreId == 0) {
            constexpr unsigned N_BLK  = A_::HIDDEN / 256;
            constexpr unsigned T_BITS = cmd::channel_bits_for_width(A_::ROWS * N_BLK);
            const unsigned tile       = ctx.tileId;
            const uint64_t s_lay =
                cmd::VectorLayout<1, 1, 4, 8, 0, cmd::Consecutive::Channels, T_BITS>::with_width(A_::ROWS * N_BLK);
            const uint64_t src_w = Sm_::raw / A_::SM_WORD;
            const uint64_t dst_w = Sm_::residual / A_::SM_WORD;
            const unsigned sig   = done::EXCHANGE + (tile / 2);
            const unsigned slot  = (tile / 2) * 4;
            fence4(ctx);
            mg::sm_copy(ctx, (tile & 1U) * 2, sig, src_w, dst_w + slot, s_lay, s_lay);
            mg::sm_copy(ctx, (tile & 1U) * 2 + 1, sig, src_w + 4, dst_w + slot, s_lay, s_lay);
            wait(done::EXCHANGE);
            wait(done::EXCHANGE + 1);
            fence4(ctx);
        }
    }
}

template<typename Cfg>
TK_DEVICE inline void add_residual_128c(Context &ctx, unsigned accum, unsigned peer) {
    if constexpr (Cfg::AddResidual) {
        using A_  = AttnGeom<Cfg>;
        using Sm_ = typename Cfg::Sm;
        if constexpr (A_::ROWS > 1) {
            (void)peer;
            add_128c_inplace<Cfg>(ctx, accum, Sm_::residual / A_::SM_WORD);
        } else {
            using QH_ = QkvAdapter<Cfg, A_::HIDDEN>;
            mg::transfer_128c<QH_, false>(ctx, peer, ctx.variableMemSpaces[Cfg::PortSlots::Hidden], done::REDUCE_L);
            add_128c_inplace<Cfg>(ctx, accum, peer);
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
}

template<typename Cfg>
TK_DEVICE inline void run_split_reduce(Context &ctx) {
    using A_                = AttnGeom<Cfg>;
    using Sm_               = typename Cfg::Sm;
    constexpr unsigned HALF = A_::ROWS / 2;
    const unsigned rv       = ctx.hartId % 4;
    const auto *ports       = ctx.variableMemSpaces;
    const unsigned keep_row = ctx.coreId * HALF;
    const unsigned send_row = (1U - ctx.coreId) * HALF;
    using HalfDma           = cmd::LocalDma<{.rows = HALF, .row_bytes = A_::H_ROW_B, .pitch_bytes = A_::H_ROW_B}>;
    if (rv == 0) {
        const unsigned send_ac = Sm_::raw / A_::SM_WORD + send_row * A_::H_ROW_W;
        const uint64_t s_gm    = ports[Cfg::PortSlots::Workspace] + uint64_t(ctx.coreId * 4 + ctx.tileId) * HALF * A_::H_ROW_B;
        cmd::StoreCmd<HalfDma>::issue(ctx, send_ac, s_gm, done::REDUCE_S);
        wait(done::REDUCE_S);
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
    if (rv == 0) {
        const unsigned my_ac = Sm_::raw / A_::SM_WORD + keep_row * A_::H_ROW_W;
        const unsigned peer  = Sm_::q_buf / A_::SM_WORD;
        const uint64_t l_gm =
            ports[Cfg::PortSlots::Workspace] + uint64_t((1U - ctx.coreId) * 4 + ctx.tileId) * HALF * A_::H_ROW_B;
        cmd::LoadCmd<HalfDma>::issue(ctx, l_gm, peer, done::REDUCE_L);
        wait(done::REDUCE_L);

        using VP       = cmd::VectorCmd;
        auto red_slice = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const unsigned b    = HALF * U / 4;
            const unsigned n    = HALF * (U + 1) / 4 - b;
            const unsigned off  = b * A_::H_ROW_W;
            const uint64_t span = cmd::linearLayout(n * A_::H_ROW_W);
            const unsigned sig  = signals::kVectorReduceBase + U;
            VP::binary<U>(VP::Add, my_ac + off, peer + off, my_ac + off, span, span, VP::FP16, 0);
            if constexpr (Cfg::AddResidual) {
                VP::saturate<U>(my_ac + off, span, sig, false);
                VP::binary<U>(VP::Add, my_ac + off, Sm_::residual / A_::SM_WORD + off, my_ac + off, span, span,
                              VP::FP16, 0);
            }
            VP::saturate<U>(my_ac + off, span, sig, true);
        };
        red_slice(std::integral_constant<unsigned, 0>{});
        red_slice(std::integral_constant<unsigned, 1>{});
        red_slice(std::integral_constant<unsigned, 2>{});
        red_slice(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();

        using HalfOut         = HalfQkvAdapter<Cfg, A_::HIDDEN, HALF>;
        const uint64_t out_gm = ports[Cfg::PortSlots::Output] + uint64_t(keep_row) * A_::HIDDEN * sizeof(uint16_t);
        mg::transfer_128c<HalfOut, true>(ctx, my_ac, out_gm, done::REDUCE_S);
        device::barrier::rvWaitForAllCmd(ctx);
    }
}

template<typename Cfg>
TK_DEVICE inline void run_attn_dispatch(Context &ctx, uint64_t k_cache, uint64_t v_cache, unsigned valid, unsigned current) {
    using A_ = AttnGeom<Cfg>;
    if constexpr (A_::D == 256) {
        run_attn_d256_fp16<Cfg>(ctx, k_cache, v_cache, ctx.variableMemSpaces[Cfg::PortSlots::Mask], valid, current);
    } else {
        run_attn_d128<Cfg>(ctx, k_cache, v_cache, valid, current);
    }
}

} // namespace TIINY_ENTRY
} // namespace tiiny::attn::fused_w4

TK_KERNEL() {
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2) {
        if (ctx.hartId % 4 == 0) {
            ctx.unsupported("Fused W4 attention requires two XH2 ECO2 cores");
        }
        return;
    }
    using namespace tiiny;
    using namespace tiiny::attn::fused_w4;
    using QA          = QkvAdapter<Config, A::CORE_HQ * A::D>;
    using KA          = QkvAdapter<Config, A::CORE_HKV * A::D>;
    using QH          = QkvAdapter<Config, A::HIDDEN>;
    const unsigned rv = ctx.hartId % 4;
    const auto *ports = ctx.variableMemSpaces;

    static_assert((A::D == 128 && A::WIN_LEN == 0) || (A::D == 256 && A::WIN_LEN > 0 && !Config::CacheHmfp));
    const unsigned valid   = readScalarInGm(ctx, device::GM_MEMSPACE_START + Slots::Valid, 4, 0, false);
    const unsigned current = readScalarInGm(ctx, device::GM_MEMSPACE_START + Slots::Current, 4, 0, false);
    if (!current || current > A::ROWS || valid >= A::CTX_LEN || current > A::CTX_LEN - valid) {
        if (rv == 0) {
            ctx.unsupported("Fused W4 attention length exceeds bucket or KV cache capacity");
        }
        return;
    }

    // 1. Load persistent weights + hidden + cos/sin + zero W4 arena once.
    if (rv == 0) {
        using InputNormLoad = mg::TileShard<QH, 256, 1>;
        using HeadNormLoad  = cmd::LocalDma<{.rows = A::D / 128, .row_bytes = 64, .pitch_bytes = 256}>;
        using RopeSlice     = cmd::LocalDma64<A::ROWS *(A::D / 128), 256, 64>;
        using InputLoad     = mg::TileShard<QH, 256>;
        nl::loadTable(ctx);
        cmd::LoadCmd<typename InputNormLoad::Transfer>::issue(
            ctx, ports[Slots::InputNorm] + ctx.tileId * InputNormLoad::FRAGMENT, Sm::input_norm_w / A::SM_WORD,
            done::WEIGHT + 0);
        cmd::LoadCmd<HeadNormLoad>::issue(ctx, ports[Slots::QNorm] + ctx.tileId * 64, Sm::q_norm_w / A::SM_WORD,
                                          done::WEIGHT + 1);
        cmd::LoadCmd<HeadNormLoad>::issue(ctx, ports[Slots::KNorm] + ctx.tileId * 64, Sm::k_norm_w / A::SM_WORD,
                                          done::WEIGHT + 2);
        load_post_norm_w<Config>(ctx, done::WEIGHT + 3);
        const uint64_t h_src = ports[Slots::Hidden] + ctx.tileId * InputLoad::FRAGMENT;
        cmd::LoadCmd<typename InputLoad::Transfer>::issue(ctx, h_src, Sm::raw / A::SM_WORD, done::WEIGHT + 4);
        const uint64_t cs_off = uint64_t(valid) * A::D_STRIDE_B + ctx.tileId * 64;
        const unsigned lines  = current * (A::D / 128);
        if (current < A::ROWS) {
            // The static epilogue also rotates padding rows. Never fetch those past the RoPE table.
            const unsigned used = lines * 4;
            const auto padding  = cmd::linearLayout((A::ROWS - current) * A::D_TILE_W);
            cmd::VectorCmd::clear_bytes<0>(Sm::cos_buf / A::SM_WORD + used, padding, done::WEIGHT + 5);
            cmd::VectorCmd::clear_bytes<1>(Sm::sin_buf / A::SM_WORD + used, padding, done::WEIGHT + 6);
            wait(done::WEIGHT + 5);
            wait(done::WEIGHT + 6);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        const auto rope = RopeSlice::with_rows(lines);
        dma::loadLocal(ctx, ports[Slots::CosTable] + cs_off, Sm::cos_buf / A::SM_WORD, rope.sm, rope.gm,
                       done::WEIGHT + 5, RopeSlice::Extent);
        dma::loadLocal(ctx, ports[Slots::SinTable] + cs_off, Sm::sin_buf / A::SM_WORD, rope.sm, rope.gm,
                       done::WEIGHT + 6, RopeSlice::Extent);
        load_gemma4_router_weights<Config>(ctx, done::WEIGHT + 7, done::WEIGHT + 8);
        // Overlap RVV arena zeroing (17 us) with Step-1 GM loads above.
        mg::zero_weight_arena<QA>(ctx);
        wait(done::WEIGHT + 4);
        save_residual_128c<Config>(ctx);
        sync::waitAll<done::WEIGHT, 3>();
        if constexpr (Config::PostAttnNorm || Config::FusePostNormRouter) {
            wait(done::WEIGHT + 3);
        }
        wait(done::WEIGHT + 5);
        wait(done::WEIGHT + 6);
        if constexpr (Config::FuseGemma4Router) {
            if (ctx.coreId == 0) {
                wait(done::WEIGHT + 7);
                wait(done::WEIGHT + 8);
            }
        }
        wait(signals::kNlTableDone);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    device::barrierForRVsInThisTile(ctx);

    // 2. Input RMSNorm (in-place on Sm::raw).
    llm::rms_norm_128c<A::ROWS, A::HIDDEN>(ctx, A::ROWS, Sm::raw, Sm::input_norm_w, Sm::norm_scratch,
                                           Config::RmsNormEps);

    unsigned slot_cursor = 0;
    if (rv == 0) {
        // Pack normalized hidden (256C) -> G32E8 once (reused for Q, K, V).
        using VP = cmd::VectorCmd;
        if constexpr (A::ROWS >= 4 && A::ROWS % 4 == 0) {
            constexpr unsigned N    = A::ROWS / 4;
            constexpr unsigned BITS = cmd::channel_bits_for_width(N);
            const uint64_t out_l =
                cmd::VectorLayout<1, 1, A::IN_W, A::IN_W, 0, cmd::Consecutive::Channels, BITS>::with_width(N);
            const uint64_t in_l =
                cmd::VectorLayout<1, 1, A::H_ROW_W, A::H_ROW_W, 0, cmd::Consecutive::Channels, BITS>::with_width(N);
            auto pack_u = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
                const uint64_t s = Sm::raw / A::SM_WORD + size_t(U * N) * A::H_ROW_W;
                const uint64_t d = Sm::input / A::SM_WORD + size_t(U * N) * A::IN_W;
                vector::issueSplit<U>(
                    VP::Pack, VP::Packed | VP::addresses(s, d) | VP::Sync | (signals::kVectorReduceBase + U), out_l,
                    in_l, VP::buffers(s, d));
            };
            pack_u(std::integral_constant<unsigned, 0>{});
            pack_u(std::integral_constant<unsigned, 1>{});
            pack_u(std::integral_constant<unsigned, 2>{});
            pack_u(std::integral_constant<unsigned, 3>{});
            sync::waitAll<signals::kVectorReduceBase, 4>();
        } else {
            constexpr unsigned BITS = cmd::channel_bits_for_width(A::ROWS);
            const uint64_t out_l =
                cmd::VectorLayout<1, 1, A::IN_W, A::IN_W, 0, cmd::Consecutive::Channels, BITS>::with_width(A::ROWS);
            const uint64_t in_l =
                cmd::VectorLayout<1, 1, A::H_ROW_W, A::H_ROW_W, 0, cmd::Consecutive::Channels, BITS>::with_width(
                    A::ROWS);
            vector::issueSplit<0>(VP::Pack,
                                  VP::Packed | VP::addresses(Sm::raw / A::SM_WORD, Sm::input / A::SM_WORD) | VP::Sync |
                                      mg::Signals::PACK_DONE,
                                  out_l, in_l, VP::buffers(Sm::raw / A::SM_WORD, Sm::input / A::SM_WORD));
            wait(mg::Signals::PACK_DONE);
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);

        // 3. W4 Q projection -> Sm::q_buf. Overlap K scale load.
        const unsigned q_b0    = ctx.coreId * A::Q_BLOCKS;
        const uint64_t q_g_off = uint64_t(q_b0 * 8) * A::K_GROUPS * A::GROUP_GM_BYTES;
        const unsigned kv_b0   = ctx.coreId * A::KV_BLOCKS;
        qw4::load_proj_scales<QA, A::Q_BLOCKS, Config::QExpOffset, Config::QSigOffset, A::Q_B128_TOT>(
            ctx, ports[Slots::QProj], q_b0, 0);
        qw4::load_proj_scales<QA, A::KV_BLOCKS, Config::KExpOffset, Config::KSigOffset, A::KV_B128_TOT>(
            ctx, ports[Slots::KProj], kv_b0, 1);
        slot_cursor = mg::project_w4<QA, A::K_GROUPS, A::K_GROUPS, A::Q_BLOCKS, A::Q_ROW_W>(
            ctx, A::ROWS, ports[Slots::QProj] + q_g_off, Sm::input / A::SM_WORD, Sm::q_buf / A::SM_WORD, slot_cursor, 0,
            false);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    if constexpr (!(A::ROWS == 256 && A::D == 128)) {
        device::barrierForRVsInThisTile(ctx);
    }

    // 4. VP4 Q-Norm + RoPE + QScale in-place on Sm::q_buf.
    qw4::epilogue_heads<QA, A::CORE_HQ, true, true, true>(ctx, Sm::q_buf, Sm::q_norm_w, Sm::rope_tmp, Sm::cos_buf,
                                                          Sm::sin_buf, Sm::norm_scratch, Config::RmsNormEps,
                                                          Config::QScale);

    if (rv == 0) {
        // 5. W4 K projection -> Sm::k_buf. Overlap V scale load.
        const unsigned kv_b0    = ctx.coreId * A::KV_BLOCKS;
        const uint64_t kv_g_off = uint64_t(kv_b0 * 8) * A::K_GROUPS * A::GROUP_GM_BYTES;
        qw4::load_proj_scales<KA, A::KV_BLOCKS, Config::KExpOffset, Config::KSigOffset, A::KV_B128_TOT>(
            ctx, ports[Slots::VProj], kv_b0, 0);
        slot_cursor = mg::project_w4<KA, A::K_GROUPS, A::K_GROUPS, A::KV_BLOCKS, A::KV_ROW_W>(
            ctx, A::ROWS, ports[Slots::KProj] + kv_g_off, Sm::input / A::SM_WORD, Sm::k_buf / A::SM_WORD, slot_cursor,
            1, false);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    if constexpr (!(A::ROWS == 256 && A::D == 128)) {
        device::barrierForRVsInThisTile(ctx);
    }

    // 6. VP4 K-Norm + RoPE in-place on Sm::k_buf.
    qw4::epilogue_heads<KA, A::CORE_HKV, true, false, true>(ctx, Sm::k_buf, Sm::k_norm_w, Sm::rope_tmp, Sm::cos_buf,
                                                            Sm::sin_buf, Sm::norm_scratch, Config::RmsNormEps, 1.0f);

    if (rv == 0) {
        // 7. W4 V projection -> Sm::v_buf.
        const unsigned kv_b0    = ctx.coreId * A::KV_BLOCKS;
        const uint64_t kv_g_off = uint64_t(kv_b0 * 8) * A::K_GROUPS * A::GROUP_GM_BYTES;
        slot_cursor             = mg::project_w4<KA, A::K_GROUPS, A::K_GROUPS, A::KV_BLOCKS, A::KV_ROW_W>(
            ctx, A::ROWS, ports[Slots::VProj] + kv_g_off, Sm::input / A::SM_WORD, Sm::v_buf / A::SM_WORD, slot_cursor,
            0, false);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    if constexpr (!(A::ROWS == 256 && A::D == 128)) {
        device::barrierForRVsInThisTile(ctx);
    }

    // 8. Optional unscaled V-Norm (Gemma4) in-place on Sm::v_buf.
    if constexpr (Config::VNorm) {
        qw4::epilogue_heads<KA, A::CORE_HKV, false, false, false>(ctx, Sm::v_buf, Sm::k_norm_w, Sm::rope_tmp,
                                                                  Sm::cos_buf, Sm::sin_buf, Sm::norm_scratch,
                                                                  Config::RmsNormEps, 1.0f);
    }

    // 9. KV Cache append + GQA FlashAttention (reads Q from Sm::q_buf, writes context back to Sm::q_buf).
    if (rv == 0) {
        append_kv_dispatch<Config>(ctx, ports[Slots::KCache], ports[Slots::VCache], valid, current);
    }
    device::barrierForRVsInThisTile(ctx);
    run_attn_dispatch<Config>(ctx, ports[Slots::KCache], ports[Slots::VCache], valid, current);
    if (rv == 0) {
        // 10. Overlap O-proj scale loads with pack_128c_to_g32e8, then run K-sliced W4 O-proj -> Sm::raw.
        const unsigned k_base = ctx.coreId * 32;
        load_o_step_scales<Config>(ctx, ports[Slots::OProj], k_base, 0);
        load_o_step_scales<Config>(ctx, ports[Slots::OProj], k_base + 16, 1);
        pack_128c_to_g32e8<Config, A::CORE_HQ * A::D>(ctx, Sm::q_buf, Sm::raw, Sm::input);
        slot_cursor = project_o_core<Config>(ctx, ports[Slots::OProj], Sm::input / A::SM_WORD, Sm::raw / A::SM_WORD,
                                             slot_cursor, true);
        (void)slot_cursor;
    }

    // 11. Single cross-core reduction via Workspace (reuses Sm::q_buf as peer buffer — completely dead!).
    if constexpr (kSplitReduce<Config>) {
        run_split_reduce<Config>(ctx);
        return;
    }

    if (rv == 0 && ctx.coreId == 1) {
        const unsigned accum = Sm::raw / A::SM_WORD;
        if constexpr (A::ROWS == 1) {
            cmd::StoreCmd<cmd::LinearDma<A::H_ROW_B>>::issue(
                ctx, accum, ports[Slots::Workspace] + ctx.tileId * A::H_ROW_B, done::REDUCE_S);
            wait(done::REDUCE_S);
        } else {
            using WsDma          = cmd::LocalDma<{.rows = A::ROWS, .row_bytes = A::H_ROW_B, .pitch_bytes = A::H_ROW_B}>;
            const uint64_t ws_gm = ports[Slots::Workspace] + uint64_t(ctx.tileId) * A::ROWS * A::H_ROW_B;
            cmd::StoreCmd<WsDma>::issue(ctx, accum, ws_gm, done::REDUCE_S);
            wait(done::REDUCE_S);
        }
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);

    if (ctx.coreId == 0) {
        const unsigned accum = Sm::raw / A::SM_WORD;
        const unsigned peer  = Sm::q_buf / A::SM_WORD;
        if (rv == 0) {
            if constexpr (A::ROWS == 1) {
                cmd::LoadCmd<cmd::LinearDma<A::H_ROW_B>>::issue(
                    ctx, ports[Slots::Workspace] + ctx.tileId * A::H_ROW_B, peer, done::REDUCE_L);
                wait(done::REDUCE_L);
            } else {
                using WsDma          = cmd::LocalDma<{.rows = A::ROWS, .row_bytes = A::H_ROW_B, .pitch_bytes = A::H_ROW_B}>;
                const uint64_t ws_gm = ports[Slots::Workspace] + uint64_t(ctx.tileId) * A::ROWS * A::H_ROW_B;
                cmd::LoadCmd<WsDma>::issue(ctx, ws_gm, peer, done::REDUCE_L);
                wait(done::REDUCE_L);
            }
            add_128c_inplace<Config>(ctx, accum, peer);
            device::barrier::rvWaitForSyncCmdDone(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        // Optional Gemma4 post_attention_layernorm before residual add.
        run_post_attn_norm<Config>(ctx);

        if (rv == 0) {
            add_residual_128c<Config>(ctx, accum, peer);
            mg::transfer_128c<QH, true>(ctx, accum, ports[Slots::Output], done::REDUCE_S);
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForRVsInThisTile(ctx);

        run_qwen3_moe_router_epilogue<Config>(ctx);
        run_gemma4_router_epilogue<Config>(ctx);
    }
}
