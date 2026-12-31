#pragma once
// Dual-core head-sharded fused W4 QKV + input RMSNorm + QKNorm (+ optional VNorm) + RoPE.
// Zero cross-core sync; zero scalar loads/stores on Tile SM.
#include "rms_norm.h"
#include "w4_project.h"
#include <tiiny/xh2/mem/transpose_issue.h>

namespace tiiny::qkv::w4 {
using sync::wait;
namespace mg  = tiiny::moe::generic;
namespace llm = tiiny::llm;

template<typename Config>
struct QkvGeom {
    static constexpr unsigned ROWS           = Config::Rows;
    static constexpr unsigned TILE_ROWS      = Config::TileRows;
    static constexpr unsigned CTX_LEN        = Config::ContextLength;
    static constexpr unsigned HIDDEN         = Config::HiddenSize;
    static constexpr unsigned HEADS_Q        = Config::NumHeads;
    static constexpr unsigned HEADS_KV       = Config::NumKvHeads;
    static constexpr unsigned CORE_HQ        = HEADS_Q / 2;
    static constexpr unsigned CORE_HKV       = HEADS_KV / 2;
    static constexpr unsigned D              = Config::HeadDim;
    static constexpr unsigned TILES          = 4;
    static constexpr unsigned SM_WORD        = 16;
    static constexpr unsigned WEIGHT_BITS    = mg::WeightBitsOf<Config>::value;
    static constexpr unsigned GROUP_GM_BYTES = 256u * WEIGHT_BITS;
    static constexpr unsigned K_GROUPS       = HIDDEN / 64;
    static constexpr unsigned Q_BLOCKS       = (CORE_HQ * D) / 256;
    static constexpr unsigned KV_BLOCKS      = (CORE_HKV * D) / 256;
    static constexpr unsigned Q_B128_TOT     = (HEADS_Q * D) / 128;
    static constexpr unsigned KV_B128_TOT    = (HEADS_KV * D) / 128;
    static constexpr unsigned Q_ROW_W        = (CORE_HQ * D) / 32;
    static constexpr unsigned KV_ROW_W       = (CORE_HKV * D) / 32;
    static constexpr unsigned H_ROW_W        = HIDDEN / 32;
    static constexpr unsigned H_ROW_B        = H_ROW_W * SM_WORD;
    static constexpr unsigned IN_W           = HIDDEN / 64;
    static constexpr unsigned D_TILE_E       = D / TILES;
    static constexpr unsigned D_TILE_B       = D_TILE_E * 2;
    static constexpr unsigned D_VECS         = D_TILE_E / 32; // 1 for D=128, 2 for D=256
    static constexpr unsigned D_STRIDE_B     = D * 2;

    static_assert(D == 128 || D == 256);
    static_assert(Q_BLOCKS >= 1 && KV_BLOCKS >= 1);
    static_assert(ROWS % TILE_ROWS == 0);
};

template<typename Config, unsigned Width>
struct ProjAdapter {
    using Q                                      = QkvGeom<Config>;
    static constexpr unsigned HiddenSize         = Q::HIDDEN;
    static constexpr unsigned IntermediateSize   = Width;
    static constexpr unsigned PaddedIntermediate = Width;
    static constexpr unsigned NumExperts         = 1;
    static constexpr unsigned Rows               = Q::TILE_ROWS;
    static constexpr unsigned Capacity           = Q::TILE_ROWS;
    static constexpr unsigned ScaleBufBytes      = Config::ScaleBufBytes;
    static constexpr unsigned ParamsBufBytes     = Config::ParamsBufBytes;
    static constexpr unsigned ScaleTailBytes     = Config::ScaleTailBytes;
    static constexpr unsigned ParamsTailBytes    = Config::ParamsTailBytes;
    static constexpr unsigned WeightBits         = Q::WEIGHT_BITS;
    using Sm                                     = typename Config::Sm;
};

template<typename Config, unsigned Blocks, unsigned ExpOffset, unsigned SigOffset, unsigned B128Tot>
TK_DEVICE inline void load_proj_scales(Context &ctx, uint64_t base, unsigned b0, unsigned scale_buf) {
    using Q                  = QkvGeom<Config>;
    using Sm                 = typename Config::Sm;
    constexpr unsigned EXP_B = Blocks * 2 * Q::K_GROUPS * 32;
    constexpr unsigned SIG_B = EXP_B * 2;
    const unsigned b128_off  = (ctx.tileId * B128Tot + b0 * 2) * Q::K_GROUPS;
    const unsigned exp_dst   = (scale_buf == 0 ? Sm::scale0 : Sm::scale1) / Q::SM_WORD;
    const unsigned sig_dst   = (scale_buf == 0 ? Sm::params0 : Sm::params1) / Q::SM_WORD;
    const unsigned esig      = scale_buf == 0 ? mg::Signals::LOAD_EXP : mg::Signals::LOAD_EXP1;
    const unsigned ssig      = scale_buf == 0 ? mg::Signals::LOAD_SIG : mg::Signals::LOAD_SIG1;
    cmd::LoadCmd<cmd::LinearDma<EXP_B>>::issue(ctx, base + ExpOffset + uint64_t(b128_off) * 32, exp_dst, esig);
    cmd::LoadCmd<cmd::LinearDma<SIG_B>>::issue(ctx, base + SigOffset + uint64_t(b128_off) * 64, sig_dst, ssig);
}

template<unsigned Unit, unsigned TileRows, unsigned RowW, unsigned DUnits, bool UseWeight>
TK_DEVICE_INLINE void vp_norm_heads(size_t sm_heads, size_t sm_weight, unsigned h0, const uint16_t *inv_bits,
                                    unsigned count) {
    using Cmd                 = cmd::VectorCmd;
    constexpr uint64_t HEAD_L = cmd::linearLayout(DUnits);
    constexpr unsigned DONE   = signals::kVectorReduceBase + Unit;
    const unsigned base_w     = sm_heads / 16;
    const unsigned w_w        = sm_weight / 16;
    for (unsigned k = 0; k < count; ++k) {
        const unsigned idx  = Unit + 4 * k;
        const unsigned hh   = h0 + (idx / TileRows);
        const unsigned rr   = idx % TileRows;
        const unsigned addr = base_w + rr * RowW + hh * DUnits;
        const bool is_last  = (k + 1 == count);
        Cmd::scaleScalar<Unit>(addr, addr, inv_bits[k], HEAD_L, 0);
        if constexpr (UseWeight) {
            Cmd::saturate<Unit>(addr, HEAD_L, DONE, false);
            Cmd::binary<Unit>(Cmd::Mul, addr, w_w, addr, HEAD_L, HEAD_L, Cmd::FP16, 0);
        }
        Cmd::saturate<Unit>(addr, HEAD_L, DONE, is_last);
    }
}

template<unsigned Unit, unsigned TileRows, unsigned RowW, unsigned D, bool ApplyScale>
TK_DEVICE_INLINE void vp_rope_heads(size_t sm_heads, size_t sm_rope_tmp, size_t sm_cos, size_t sm_sin,
                                    size_t sm_scratch, unsigned h0, unsigned total_rows, bool second,
                                    uint16_t scale_bits) {
    using Cmd                  = cmd::VectorCmd;
    constexpr uint64_t L4      = cmd::linearLayout(4);
    constexpr uint64_t L8      = cmd::linearLayout(8);
    constexpr unsigned DONE    = signals::kVectorReduceBase + Unit;
    const unsigned base_w      = sm_heads / 16;
    const unsigned tmp_base_w  = sm_rope_tmp / 16;
    const unsigned cos_base_w  = sm_cos / 16;
    const unsigned sin_base_w  = sm_sin / 16;
    const unsigned scratch_u_w = sm_scratch / 16 + Unit * 12;
    const unsigned t0          = scratch_u_w;
    const unsigned t1          = scratch_u_w + 4;
    const unsigned t2          = scratch_u_w + 8;
    unsigned count             = 0;
    for (unsigned idx = Unit; idx < total_rows; idx += 4) {
        ++count;
    }
    if (count == 0) {
        return;
    }
    unsigned k = 0;
    for (unsigned idx = Unit; idx < total_rows; idx += 4, ++k) {
        const unsigned b     = idx / TileRows;
        const unsigned rr    = idx % TileRows;
        const unsigned h_off = (h0 + b) * (D == 128 ? 4 : 8);
        const unsigned addr  = base_w + rr * RowW + h_off;
        const bool is_last   = (k + 1 == count);
        if constexpr (D == 128) {
            const unsigned p_w = tmp_base_w + idx * 4;
            const unsigned c_w = cos_base_w + rr * 4;
            const unsigned s_w = sin_base_w + rr * 4;
            Cmd::binary<Unit>(Cmd::Mul, addr, c_w, t1, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(Cmd::Mul, p_w, s_w, t2, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(second ? Cmd::Add : Cmd::Sub, t1, t2, addr, L4, L4, Cmd::FP16, 0);
            if constexpr (ApplyScale) {
                Cmd::saturate<Unit>(addr, L4, DONE, false);
                Cmd::scaleScalar<Unit>(addr, addr, scale_bits, L4, 0);
            }
            Cmd::saturate<Unit>(addr, L4, DONE, is_last);
        } else {
            const unsigned c0 = cos_base_w + rr * 8;
            const unsigned c1 = c0 + 4;
            const unsigned s0 = sin_base_w + rr * 8;
            const unsigned s1 = s0 + 4;
            Cmd::binary<Unit>(Cmd::Mul, addr, c0, t1, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(Cmd::Mul, addr + 4, s0, t2, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(Cmd::Sub, t1, t2, t0, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(Cmd::Mul, addr + 4, c1, t1, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(Cmd::Mul, addr, s1, t2, L4, L4, Cmd::FP16, 0);
            Cmd::binary<Unit>(Cmd::Add, t1, t2, addr + 4, L4, L4, Cmd::FP16, 0);
            Cmd::shiftScalar<Unit>(t0, addr, 0x0000U, L4, 0);
            if constexpr (ApplyScale) {
                Cmd::saturate<Unit>(addr, L8, DONE, false);
                Cmd::scaleScalar<Unit>(addr, addr, scale_bits, L8, 0);
            }
            Cmd::saturate<Unit>(addr, L8, DONE, is_last);
        }
    }
}

template<unsigned Unit, unsigned TileRows, unsigned RowW, unsigned DUnits, bool UseWeight>
TK_DEVICE_INLINE void vp_norm_heads_batched(size_t sm_heads, size_t sm_weight, size_t sm_scratch, unsigned h0,
                                            unsigned h_cnt) {
    using Cmd                  = cmd::VectorCmd;
    constexpr unsigned SLICE_R = TileRows / 4;
    constexpr uint64_t HEAD4   = cmd::VectorLayout<1, SLICE_R, 4, RowW>::bits;
    constexpr uint64_t CONTIG  = cmd::VectorLayout<1, SLICE_R, 4, 4>::bits;
    constexpr uint64_t W4_2D   = cmd::VectorLayout<1, SLICE_R, 4, 0>::bits;
    constexpr unsigned DONE    = signals::kVectorReduceBase + Unit;
    const unsigned base_w      = sm_heads / 16;
    const unsigned w_w         = sm_weight / 16;
    const unsigned inv_base_w  = sm_scratch / 16;
    for (unsigned b = 0; b < h_cnt; ++b) {
        const unsigned addr  = base_w + (Unit * SLICE_R) * RowW + (h0 + b) * DUnits;
        const unsigned inv_w = inv_base_w + (b * TileRows + Unit * SLICE_R) * 4;
        const bool is_last   = (b + 1 == h_cnt);
        Cmd::binary_strided<Unit>(Cmd::Mul, addr, inv_w, addr, HEAD4, HEAD4, CONTIG, Cmd::FP16, 0);
        if constexpr (UseWeight) {
            Cmd::saturate<Unit>(addr, HEAD4, DONE, false);
            Cmd::binary_strided<Unit>(Cmd::Mul, addr, w_w, addr, HEAD4, HEAD4, W4_2D, Cmd::FP16, 0);
        }
        Cmd::saturate<Unit>(addr, HEAD4, DONE, DUnits == 4 && is_last);
        if constexpr (DUnits == 8) {
            Cmd::binary_strided<Unit>(Cmd::Mul, addr + 4, inv_w, addr + 4, HEAD4, HEAD4, CONTIG, Cmd::FP16, 0);
            if constexpr (UseWeight) {
                Cmd::saturate<Unit>(addr + 4, HEAD4, DONE, false);
                Cmd::binary_strided<Unit>(Cmd::Mul, addr + 4, w_w + 4, addr + 4, HEAD4, HEAD4, W4_2D, Cmd::FP16, 0);
            }
            Cmd::saturate<Unit>(addr + 4, HEAD4, DONE, is_last);
        }
    }
}

template<unsigned Unit, unsigned TileRows, unsigned RowW, unsigned D, bool ApplyScale>
TK_DEVICE_INLINE void vp_rope_heads_batched(size_t sm_heads, size_t sm_rope_tmp, size_t sm_cos, size_t sm_sin,
                                            size_t sm_scratch, unsigned h0, unsigned h_cnt, bool second,
                                            uint16_t scale_bits) {
    using Cmd                  = cmd::VectorCmd;
    constexpr unsigned SLICE_R = TileRows / 4;
    constexpr unsigned TSTRIDE = SLICE_R * 4;
    constexpr uint64_t HEAD_2D = cmd::VectorLayout<1, SLICE_R, 4, RowW>::bits;
    constexpr uint64_t CONTIG  = cmd::VectorLayout<1, SLICE_R, 4, 4>::bits;
    constexpr uint64_t CS_HALF = cmd::VectorLayout<1, SLICE_R, 4, 8>::bits;
    constexpr uint64_t FULL_2D = cmd::VectorLayout<1, SLICE_R, 8, RowW>::bits;
    constexpr unsigned DONE    = signals::kVectorReduceBase + Unit;
    const unsigned base_w      = sm_heads / 16;
    const unsigned tmp_base_w  = sm_rope_tmp / 16;
    const unsigned cos_base_w  = sm_cos / 16;
    const unsigned sin_base_w  = sm_sin / 16;
    const unsigned t0          = sm_scratch / 16 + Unit * (3 * TSTRIDE);
    const unsigned t1          = t0 + TSTRIDE;
    const unsigned t2          = t1 + TSTRIDE;
    for (unsigned b = 0; b < h_cnt; ++b) {
        const unsigned h_off = (h0 + b) * (D == 128 ? 4 : 8);
        const unsigned addr  = base_w + (Unit * SLICE_R) * RowW + h_off;
        const bool is_last   = (b + 1 == h_cnt);
        if constexpr (D == 128) {
            const unsigned p_w = tmp_base_w + (b * TileRows + Unit * SLICE_R) * 4;
            const unsigned c_w = cos_base_w + (Unit * SLICE_R) * 4;
            const unsigned s_w = sin_base_w + (Unit * SLICE_R) * 4;
            Cmd::binary_strided<Unit>(Cmd::Mul, addr, c_w, t1, CONTIG, HEAD_2D, CONTIG, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(Cmd::Mul, p_w, s_w, t2, CONTIG, CONTIG, CONTIG, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(second ? Cmd::Add : Cmd::Sub, t1, t2, addr, HEAD_2D, CONTIG, CONTIG, Cmd::FP16, 0);
            if constexpr (ApplyScale) {
                Cmd::saturate<Unit>(addr, HEAD_2D, DONE, false);
                Cmd::scaleScalar<Unit>(addr, addr, scale_bits, HEAD_2D, 0);
            }
            Cmd::saturate<Unit>(addr, HEAD_2D, DONE, is_last);
        } else {
            const unsigned c0 = cos_base_w + (Unit * SLICE_R) * 8;
            const unsigned c1 = c0 + 4;
            const unsigned s0 = sin_base_w + (Unit * SLICE_R) * 8;
            const unsigned s1 = s0 + 4;
            Cmd::binary_strided<Unit>(Cmd::Mul, addr, c0, t1, CONTIG, HEAD_2D, CS_HALF, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(Cmd::Mul, addr + 4, s0, t2, CONTIG, HEAD_2D, CS_HALF, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(Cmd::Sub, t1, t2, t0, CONTIG, CONTIG, CONTIG, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(Cmd::Mul, addr + 4, c1, t1, CONTIG, HEAD_2D, CS_HALF, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(Cmd::Mul, addr, s1, t2, CONTIG, HEAD_2D, CS_HALF, Cmd::FP16, 0);
            Cmd::binary_strided<Unit>(Cmd::Add, t1, t2, addr + 4, HEAD_2D, CONTIG, CONTIG, Cmd::FP16, 0);
            vector::issueSplit<Unit>(Cmd::ShiftScalar | (0ULL << 19), Cmd::FP16 | Cmd::addresses(t0, addr), HEAD_2D,
                                     CONTIG, Cmd::buffers(t0, addr));
            if constexpr (ApplyScale) {
                Cmd::saturate<Unit>(addr, FULL_2D, DONE, false);
                Cmd::scaleScalar<Unit>(addr, addr, scale_bits, FULL_2D, 0);
            }
            Cmd::saturate<Unit>(addr, FULL_2D, DONE, is_last);
        }
    }
}

// Batched per-head VP4 dotFP32 RMSNorm + optional half-rotation RoPE + optional q_scale on 128C
// [TILE_ROWS, NumLocalH, D]. Processes up to Config::NormBatchHeads heads per barrier/exchange.
// Collective on all 4 RVs. Zero scalar SM accesses.
template<typename Config, unsigned NumLocalH, bool DoRope, bool ApplyScale, bool UseWeight>
TK_DEVICE inline void epilogue_heads(Context &ctx, size_t sm_heads, size_t sm_weight, size_t sm_rope_tmp,
                                     size_t sm_cos, size_t sm_sin, size_t sm_scratch, float eps, float scale) {
    using Q                       = QkvGeom<Config>;
    using Cmd                     = cmd::VectorCmd;
    constexpr unsigned ROW_B      = NumLocalH * Q::D_TILE_B;
    constexpr unsigned D_UNITS    = Q::D_TILE_B / 16; // 4 for D=128, 8 for D=256
    constexpr unsigned ROW_W      = ROW_B / 16;
    constexpr unsigned BATCH_CAP  = Config::NormBatchHeads;
    constexpr unsigned PART_PER_H = Q::TILE_ROWS * 64;
    constexpr unsigned MAX_PART_B = BATCH_CAP * PART_PER_H;
    constexpr uint64_t HEAD_SHAPE = cmd::VectorLayout<1, 1, D_UNITS>::bits;
    constexpr float INV_D         = 1.0f / static_cast<float>(Q::D);
    constexpr bool USE_VP_QKNORM  = (Q::TILE_ROWS == 256 && Q::D == 128 && BATCH_CAP <= 4);
    constexpr bool USE_BATCHED    = (Q::TILE_ROWS >= 16 && Q::TILE_ROWS % 4 == 0);
    const unsigned rv             = ctx.hartId % 4;
    const unsigned tile           = ctx.tileId;
    const uint16_t scale_bits     = llm::f32_to_fp16_u16(scale);
    static_assert(4 * MAX_PART_B >= 4 * 12 * 16);

    for (unsigned h0 = 0; h0 < NumLocalH; h0 += BATCH_CAP) {
        const unsigned h_cnt      = (NumLocalH - h0 < BATCH_CAP) ? (NumLocalH - h0) : BATCH_CAP;
        const unsigned total_rows = h_cnt * Q::TILE_ROWS;
        const unsigned part_bytes = total_rows * 64;
        const unsigned part_words = part_bytes / 16;

        if constexpr (USE_VP_QKNORM) {
            static_assert(4 * MAX_PART_B >= 2 * BATCH_CAP * 16384 + 16384 + 4 * BATCH_CAP * 512);
            if (rv == 0) {
                using SmCmd                   = cmd::SmDmaCmd;
                using Trans                   = cmd::Fp16Transpose32x32<8>;
                constexpr uint64_t STRIPE_IN  = cmd::TensorLayout<1, 256, 4, ROW_W>::bits;
                constexpr uint64_t STRIPE_OUT = cmd::linearLayout(1024);
                constexpr uint64_t flat2      = cmd::VectorLayout<1, 1, 256>::bits;
                constexpr uint64_t sumIn      = cmd::VectorLayout<1, 32, 4, 4>::bits;
                constexpr uint64_t sumOut     = cmd::VectorLayout<1, 1, 4>::bits;
                constexpr uint64_t inv2       = cmd::VectorLayout<1, 1, 8>::bits;
                constexpr uint64_t mat2       = cmd::VectorLayout<2, 32, 4, 4, 128>::bits;
                constexpr uint64_t vec2       = cmd::VectorLayout<2, 32, 4, 0, 4>::bits;
                constexpr uint64_t STRIPE_2D  = cmd::VectorLayout<1, 64, 4, 4>::bits;
                constexpr uint64_t HEAD_2D    = cmd::VectorLayout<1, 64, 4, ROW_W>::bits;
                constexpr uint64_t W_2D       = cmd::VectorLayout<1, 64, 4, 0>::bits;
                constexpr uint16_t HALF16     = 0x3800u;

                const unsigned head_base = static_cast<unsigned>(sm_heads / 16);
                const unsigned w_w       = static_cast<unsigned>(sm_weight / 16);
                const unsigned stripe_w  = static_cast<unsigned>(sm_scratch / 16);
                const unsigned trans_w   = stripe_w + BATCH_CAP * 1024;
                const unsigned sq_w      = trans_w + BATCH_CAP * 1024;
                const unsigned part_w    = sq_w + 1024;
                const unsigned my_part_w = part_w + tile * (BATCH_CAP * 32);
                const auto self_target   = cmd::physical_mask(cmd::TileMask{0}, tile, ctx.corePhyId);
                const uint64_t self_rt   = SmCmd::route(self_target, 1ULL << ctx.chipId);

                // 1. Copy local head stripes [256, 32] into contiguous stripe_w.
                for (unsigned b = 0; b < h_cnt; ++b) {
                    const uint64_t s = head_base + (h0 + b) * 4;
                    const uint64_t d = stripe_w + b * 1024;
                    dma::issueCopy(self_rt, SmCmd::addresses(s, d) | SmCmd::Local | (signals::kRowTransferBase + b),
                                   STRIPE_OUT, STRIPE_IN, SmCmd::buffers(s, d));
                }
                for (unsigned b = 0; b < h_cnt; ++b) {
                    sync::wait(signals::kRowTransferBase + b);
                }

                // 2. Transpose 32x32 FP16 blocks: stripe_w -> trans_w.
                for (unsigned b = 0; b < h_cnt; ++b) {
                    const uint64_t s = stripe_w + b * 1024;
                    const uint64_t d = trans_w + b * 1024;
                    dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (signals::kRowTransferBase + b),
                                        Trans::trans, Trans::native, 0, 0, 0, Cmd::buffers(s, d));
                }
                for (unsigned b = 0; b < h_cnt; ++b) {
                    sync::wait(signals::kRowTransferBase + b);
                }

                // 3. VP0..VP3 square + sumMean64 -> my_part_w (1/4 of each 32-dim mean).
                for (unsigned b = 0; b < h_cnt; ++b) {
                    const bool last = (b + 1 == h_cnt);
                    auto red_vp     = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                        const uint64_t st   = trans_w + b * 1024 + VP * 256;
                        const uint64_t sq   = sq_w + VP * 256;
                        const uint64_t dst  = my_part_w + b * 32 + VP * 8;
                        const uint64_t done = last ? (Cmd::Sync | (signals::kVectorReduceBase + VP)) : 0ULL;
                        Cmd::square<VP>(st, sq, flat2);
                        Cmd::sumMean64<VP>(sq, dst, sumIn, sumOut);
                        Cmd::sumMean64<VP>(sq + 128, dst + 4, sumIn, sumOut, done);
                    };
                    red_vp(std::integral_constant<unsigned, 0>{});
                    red_vp(std::integral_constant<unsigned, 1>{});
                    red_vp(std::integral_constant<unsigned, 2>{});
                    red_vp(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<signals::kVectorReduceBase, 4>();

                // 4. Tiny <= 2 KB SM2SM partial exchange across the 4 tiles.
                const uint64_t p_lay = cmd::linearLayout(h_cnt * 32);
                for (unsigned t = 0; t < 4; ++t) {
                    if (t != tile) {
                        llm::norm_sm_copy(ctx, t, 192 + tile, my_part_w, my_part_w, p_lay);
                    }
                }
                for (unsigned t = 0; t < 4; ++t) {
                    if (t != tile) {
                        sync::wait(192 + t);
                    }
                }
                sync::command_barrier_4t(ctx);

                // 5. VP0..VP3 sum 4 tile partials + *0.5 + eps + rsqrt + scale transposed head.
                const uint16_t eps_bits = llm::f32_to_fp16_u16(eps < 6.103515625e-5f ? 6.103515625e-5f : eps);
                for (unsigned b = 0; b < h_cnt; ++b) {
                    const bool last = (b + 1 == h_cnt);
                    auto rsqrt_vp   = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                        const uint64_t p0   = part_w + 0 * (BATCH_CAP * 32) + b * 32 + VP * 8;
                        const uint64_t p1   = part_w + 1 * (BATCH_CAP * 32) + b * 32 + VP * 8;
                        const uint64_t p2   = part_w + 2 * (BATCH_CAP * 32) + b * 32 + VP * 8;
                        const uint64_t p3   = part_w + 3 * (BATCH_CAP * 32) + b * 32 + VP * 8;
                        const uint64_t st   = trans_w + b * 1024 + VP * 256;
                        const uint64_t done = last ? (Cmd::Sync | (signals::kVectorReduceBase + VP)) : 0ULL;
                        Cmd::binary<VP>(Cmd::Add, p0, p1, p0, inv2, inv2);
                        Cmd::binary<VP>(Cmd::Add, p2, p3, p2, inv2, inv2);
                        Cmd::binary<VP>(Cmd::Add, p0, p2, p0, inv2, inv2);
                        Cmd::scaleScalar<VP>(p0, p0, HALF16, inv2);
                        Cmd::shiftScalar<VP>(p0, p0, eps_bits, inv2);
                        Cmd::rsqrt<VP>(p0, p0, inv2);
                        Cmd::binary<VP>(Cmd::Mul, st, p0, st, mat2, vec2, Cmd::FP16, done);
                    };
                    rsqrt_vp(std::integral_constant<unsigned, 0>{});
                    rsqrt_vp(std::integral_constant<unsigned, 1>{});
                    rsqrt_vp(std::integral_constant<unsigned, 2>{});
                    rsqrt_vp(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<signals::kVectorReduceBase, 4>();

                // 6. Transpose back: trans_w -> stripe_w.
                for (unsigned b = 0; b < h_cnt; ++b) {
                    const uint64_t s = trans_w + b * 1024;
                    const uint64_t d = stripe_w + b * 1024;
                    dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (signals::kRowTransferBase + b),
                                        Trans::native, Trans::trans, 0, 0, 0, Cmd::buffers(s, d));
                }
                for (unsigned b = 0; b < h_cnt; ++b) {
                    sync::wait(signals::kRowTransferBase + b);
                }

                // 7. Apply norm weight directly from stripe_w -> sm_heads (VP0..VP3).
                for (unsigned b = 0; b < h_cnt; ++b) {
                    const bool last = (b + 1 == h_cnt);
                    auto write_vp   = [&]<unsigned VP>(std::integral_constant<unsigned, VP>) {
                        const unsigned s = stripe_w + b * 1024 + VP * 256;
                        const unsigned d = head_base + (VP * 64) * ROW_W + (h0 + b) * 4;
                        if constexpr (UseWeight) {
                            Cmd::binary_strided<VP>(Cmd::Mul, s, w_w, d, HEAD_2D, STRIPE_2D, W_2D, Cmd::FP16, 0);
                        } else {
                            vector::issueSplit<VP>(Cmd::ShiftScalar | (0ULL << 19), Cmd::FP16 | Cmd::addresses(s, d),
                                                   HEAD_2D, STRIPE_2D, Cmd::buffers(s, d));
                        }
                        Cmd::saturate<VP>(d, HEAD_2D, signals::kVectorReduceBase + VP, last);
                    };
                    write_vp(std::integral_constant<unsigned, 0>{});
                    write_vp(std::integral_constant<unsigned, 1>{});
                    write_vp(std::integral_constant<unsigned, 2>{});
                    write_vp(std::integral_constant<unsigned, 3>{});
                }
                sync::waitAll<signals::kVectorReduceBase, 4>();

                // 8. Half-rotation RoPE (+ optional q_scale) issued by rv == 0 across VP0..VP3.
                if constexpr (DoRope) {
                    const unsigned pt   = tile ^ 2U;
                    const auto target   = 1ULL << (2 * pt + ctx.corePhyId);
                    const unsigned bits = cmd::channel_bits_for_width(Q::TILE_ROWS);
                    const uint64_t s_lay =
                        cmd::VectorLayout<1, 1, 4, ROW_W, 0, cmd::Consecutive::Channels, bits>::with_width(
                            Q::TILE_ROWS);
                    const uint64_t d_lay =
                        cmd::VectorLayout<1, 1, 4, 4, 0, cmd::Consecutive::Channels, bits>::with_width(Q::TILE_ROWS);
                    for (unsigned b = 0; b < h_cnt; ++b) {
                        const uint64_t src_w = (sm_heads + (h0 + b) * Q::D_TILE_B) / 16;
                        const uint64_t dst_w = (sm_rope_tmp + size_t(b) * Q::TILE_ROWS * 64) / 16;
                        dma::issueRowCopy(SmCmd::route(target, 1ULL << ctx.chipId),
                                          SmCmd::addresses(src_w, dst_w) | SmCmd::Remote | (240 + b * 4 + tile), d_lay,
                                          s_lay, SmCmd::row_buffers(src_w, dst_w));
                    }
                    for (unsigned b = 0; b < h_cnt; ++b) {
                        sync::wait(240 + b * 4 + pt);
                    }
                    sync::command_barrier_4t(ctx);
                    const bool second = tile >= 2;
                    vp_rope_heads_batched<0, Q::TILE_ROWS, ROW_W, 128, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    vp_rope_heads_batched<1, Q::TILE_ROWS, ROW_W, 128, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    vp_rope_heads_batched<2, Q::TILE_ROWS, ROW_W, 128, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    vp_rope_heads_batched<3, Q::TILE_ROWS, ROW_W, 128, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    sync::waitAll<signals::kVectorReduceBase, 4>();
                    sync::command_barrier_4t(ctx);
                }
            }
        } else if constexpr (USE_BATCHED) {
            static_assert(4 * MAX_PART_B >= 3 * Q::TILE_ROWS * 64);
            constexpr unsigned SLICE_R = Q::TILE_ROWS / 4;
            const uint64_t my_partial  = (sm_scratch + tile * MAX_PART_B) / 16;
            const uint64_t head_base   = sm_heads / 16;
            const unsigned r_start     = rv * SLICE_R;
            const unsigned r_end       = r_start + SLICE_R;
            const unsigned sig         = signals::kVectorReduceBase + rv;

            // 1. All 4 RVs issue dotFP32<rv> for their disjoint row slice across all heads in batch.
            for (unsigned b = 0; b < h_cnt; ++b) {
                const unsigned hh = h0 + b;
                for (unsigned rr = r_start; rr < r_end; ++rr) {
                    const unsigned i   = b * Q::TILE_ROWS + rr;
                    const uint64_t a   = head_base + size_t(rr) * ROW_W + hh * D_UNITS;
                    const uint64_t dst = my_partial + size_t(i) * 4;
                    const bool do_sync = (rr + 1 == r_end);
                    const uint64_t d   = do_sync ? (Cmd::Sync | sig) : 0ULL;
                    switch (rv) {
                    case 0:
                        Cmd::dotFP32<0>(a, a, dst, HEAD_SHAPE, d);
                        break;
                    case 1:
                        Cmd::dotFP32<1>(a, a, dst, HEAD_SHAPE, d);
                        break;
                    case 2:
                        Cmd::dotFP32<2>(a, a, dst, HEAD_SHAPE, d);
                        break;
                    default:
                        Cmd::dotFP32<3>(a, a, dst, HEAD_SHAPE, d);
                        break;
                    }
                }
                device::barrierForRVsInThisTile(ctx);
                if (rv == 0) {
                    for (unsigned u = 0; u < 4; ++u) {
                        sync::wait(signals::kVectorReduceBase + u);
                    }
                }
                device::barrierForRVsInThisTile(ctx);
            }

            // 2. ONE cross-tile SM2SM exchange for all partials in this head batch.
            if (rv == 0) {
                device::barrier::rvWaitForSyncCmdDone(ctx);
                const uint64_t lay = cmd::linearLayout(part_words);
                for (unsigned t = 0; t < 4; ++t) {
                    if (t != tile) {
                        llm::norm_sm_copy(ctx, t, 192 + tile, my_partial, my_partial, lay);
                    }
                }
                for (unsigned t = 0; t < 4; ++t) {
                    if (t != tile) {
                        sync::wait(192 + t);
                    }
                }
                device::barrier::rvWaitForAllCmd(ctx);
                sync::command_barrier_4t(ctx);
            }
            device::barrierForRVsInThisTile(ctx);

            // 3. Pass A (4 RVs): read 4-tile FP32 partials, compute inv_rms via fsqrt.s, splat to sm_scratch.
            uint16_t inv_bits[BATCH_CAP * SLICE_R];
            unsigned k = 0;
            for (unsigned b = 0; b < h_cnt; ++b) {
                for (unsigned rr = r_start; rr < r_end; ++rr) {
                    const unsigned idx = b * Q::TILE_ROWS + rr;
                    float total        = 0.0f;
#pragma unroll
                    for (unsigned t = 0; t < 4; ++t) {
                        total += llm::read_f32_from_sm(sm_scratch + t * MAX_PART_B + size_t(idx) * 64);
                    }
                    inv_bits[k++] = llm::f32_to_fp16_u16(llm::inv_sqrt_f32(total * INV_D + eps));
                }
            }
            device::barrier::rvWaitForRvvDone(ctx);
            device::barrierForRVsInThisTile(ctx);

            k = 0;
            for (unsigned b = 0; b < h_cnt; ++b) {
                for (unsigned rr = r_start; rr < r_end; ++rr) {
                    const unsigned idx = b * Q::TILE_ROWS + rr;
                    auto *ptr          = reinterpret_cast<uint16_t *>(sm_scratch + size_t(idx) * 64);
                    uint32_t bits      = inv_bits[k++];
                    asm volatile("" : "+r"(bits));
                    __riscv_vse16_v_u16m1(ptr, __riscv_vmv_v_x_u16m1(static_cast<uint16_t>(bits), 32), 32);
                }
            }
            device::barrier::rvWaitForRvvDone(ctx);
            device::barrierForRVsInThisTile(ctx);

            // Pass B (4 RVs, VP0..VP3): ONE 2D batched Mul per head (instead of 64 single-head cmds/head).
            switch (rv) {
            case 0:
                vp_norm_heads_batched<0, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, sm_scratch, h0,
                                                                                  h_cnt);
                break;
            case 1:
                vp_norm_heads_batched<1, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, sm_scratch, h0,
                                                                                  h_cnt);
                break;
            case 2:
                vp_norm_heads_batched<2, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, sm_scratch, h0,
                                                                                  h_cnt);
                break;
            default:
                vp_norm_heads_batched<3, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, sm_scratch, h0,
                                                                                  h_cnt);
                break;
            }
            device::barrierForRVsInThisTile(ctx);
            if (rv == 0) {
                for (unsigned u = 0; u < 4; ++u) {
                    sync::wait(signals::kVectorReduceBase + u);
                }
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
            device::barrierForRVsInThisTile(ctx);

            // 4. Batched 2D half-rotation RoPE (+ optional q_scale) on VP0..VP3.
            if constexpr (DoRope) {
                if constexpr (Q::D == 128) {
                    if (rv == 0) {
                        using Copy          = cmd::SmDmaCmd;
                        const unsigned pt   = tile ^ 2U;
                        const auto target   = 1ULL << (2 * pt + ctx.corePhyId);
                        const unsigned bits = cmd::channel_bits_for_width(Q::TILE_ROWS);
                        const uint64_t s_lay =
                            cmd::VectorLayout<1, 1, 4, ROW_W, 0, cmd::Consecutive::Channels, bits>::with_width(
                                Q::TILE_ROWS);
                        const uint64_t d_lay =
                            cmd::VectorLayout<1, 1, 4, 4, 0, cmd::Consecutive::Channels, bits>::with_width(
                                Q::TILE_ROWS);
                        for (unsigned b = 0; b < h_cnt; ++b) {
                            const uint64_t src_w = (sm_heads + (h0 + b) * Q::D_TILE_B) / 16;
                            const uint64_t dst_w = (sm_rope_tmp + size_t(b) * Q::TILE_ROWS * 64) / 16;
                            dma::issueRowCopy(Copy::route(target, 1ULL << ctx.chipId),
                                              Copy::addresses(src_w, dst_w) | Copy::Remote | (240 + b * 4 + tile),
                                              d_lay, s_lay, Copy::row_buffers(src_w, dst_w));
                        }
                        for (unsigned b = 0; b < h_cnt; ++b) {
                            sync::wait(240 + b * 4 + pt);
                        }
                        device::barrier::rvWaitForAllCmd(ctx);
                        sync::command_barrier_4t(ctx);
                    }
                    device::barrierForRVsInThisTile(ctx);
                }
                const bool second = tile >= 2;
                switch (rv) {
                case 0:
                    vp_rope_heads_batched<0, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    break;
                case 1:
                    vp_rope_heads_batched<1, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    break;
                case 2:
                    vp_rope_heads_batched<2, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    break;
                default:
                    vp_rope_heads_batched<3, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, h_cnt, second, scale_bits);
                    break;
                }
                device::barrierForRVsInThisTile(ctx);
                if (rv == 0) {
                    for (unsigned u = 0; u < 4; ++u) {
                        sync::wait(signals::kVectorReduceBase + u);
                    }
                    device::barrier::rvWaitForSyncCmdDone(ctx);
                }
                device::barrierForRVsInThisTile(ctx);
            }
        } else {
            // 1. VP0..VP3 FP32 partial sum-of-squares across all (h, r) in the batch (RV0 issues 4 at a time).
            if (rv == 0) {
                const uint64_t my_partial = (sm_scratch + tile * MAX_PART_B) / 16;
                const uint64_t head_base  = sm_heads / 16;
                for (unsigned idx = 0; idx < total_rows; idx += 4) {
                    const unsigned n   = (total_rows - idx < 4) ? (total_rows - idx) : 4;
                    const bool do_sync = ((idx & 12) == 12) || (idx + n == total_rows);
                    for (unsigned k = 0; k < n; ++k) {
                        const unsigned i   = idx + k;
                        const unsigned hh  = h0 + (i / Q::TILE_ROWS);
                        const unsigned rr  = i % Q::TILE_ROWS;
                        const uint64_t a   = head_base + size_t(rr) * ROW_W + hh * D_UNITS;
                        const uint64_t dst = my_partial + size_t(i) * 4;
                        const uint64_t d   = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + k)) : 0ULL;
                        switch (k) {
                        case 0:
                            Cmd::dotFP32<0>(a, a, dst, HEAD_SHAPE, d);
                            break;
                        case 1:
                            Cmd::dotFP32<1>(a, a, dst, HEAD_SHAPE, d);
                            break;
                        case 2:
                            Cmd::dotFP32<2>(a, a, dst, HEAD_SHAPE, d);
                            break;
                        default:
                            Cmd::dotFP32<3>(a, a, dst, HEAD_SHAPE, d);
                            break;
                        }
                    }
                    if (do_sync) {
                        for (unsigned k = 0; k < n; ++k) {
                            sync::wait(signals::kVectorReduceBase + k);
                        }
                    }
                }
                device::barrier::rvWaitForSyncCmdDone(ctx);

                // 2. ONE cross-tile SM2SM exchange for all partials in this head batch.
                const uint64_t lay = cmd::linearLayout(part_words);
                for (unsigned t = 0; t < 4; ++t) {
                    if (t != tile) {
                        llm::norm_sm_copy(ctx, t, 192 + tile, my_partial, my_partial, lay);
                    }
                }
                for (unsigned t = 0; t < 4; ++t) {
                    if (t != tile) {
                        sync::wait(192 + t);
                    }
                }
                device::barrier::rvWaitForAllCmd(ctx);
                sync::command_barrier_4t(ctx);
            }
            device::barrierForRVsInThisTile(ctx);

            // 3. Pass A (4 RVs, scalar RVV): compute inv_rms bits on RV stack from the 4 tile partials.
            uint16_t inv_bits[(BATCH_CAP * Q::TILE_ROWS + 3) / 4];
            unsigned count = 0;
            for (unsigned idx = rv; idx < total_rows; idx += 4) {
                float total = 0.0f;
#pragma unroll
                for (unsigned t = 0; t < 4; ++t) {
                    total += llm::read_f32_from_sm(sm_scratch + t * MAX_PART_B + size_t(idx) * 64);
                }
                inv_bits[count++] = llm::f32_to_fp16_u16(llm::inv_sqrt_f32(total * INV_D + eps));
            }
            device::barrier::rvWaitForRvvDone(ctx);
            device::barrierForRVsInThisTile(ctx);

            // Pass B (4 RVs, VP0..VP3): scale and apply norm weight in hardware.
            if (count > 0) {
                switch (rv) {
                case 0:
                    vp_norm_heads<0, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, h0, inv_bits, count);
                    break;
                case 1:
                    vp_norm_heads<1, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, h0, inv_bits, count);
                    break;
                case 2:
                    vp_norm_heads<2, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, h0, inv_bits, count);
                    break;
                default:
                    vp_norm_heads<3, Q::TILE_ROWS, ROW_W, D_UNITS, UseWeight>(sm_heads, sm_weight, h0, inv_bits, count);
                    break;
                }
            }
            device::barrierForRVsInThisTile(ctx);
            if (rv == 0) {
                const unsigned active_vps = total_rows < 4 ? total_rows : 4;
                for (unsigned u = 0; u < active_vps; ++u) {
                    sync::wait(signals::kVectorReduceBase + u);
                }
                device::barrier::rvWaitForSyncCmdDone(ctx);
            }
            device::barrierForRVsInThisTile(ctx);

            // 4. Batched half-rotation RoPE (+ optional q_scale) on VP0..VP3.
            if constexpr (DoRope) {
                if constexpr (Q::D == 128) {
                    // Swap partner halves for all h_cnt heads into sm_rope_tmp using ONE SM2SM batch!
                    if (rv == 0) {
                        using Copy          = cmd::SmDmaCmd;
                        const unsigned pt   = tile ^ 2U;
                        const auto target   = 1ULL << (2 * pt + ctx.corePhyId);
                        const unsigned bits = cmd::channel_bits_for_width(Q::TILE_ROWS);
                        const uint64_t s_lay =
                            cmd::VectorLayout<1, 1, 4, ROW_W, 0, cmd::Consecutive::Channels, bits>::with_width(
                                Q::TILE_ROWS);
                        const uint64_t d_lay =
                            cmd::VectorLayout<1, 1, 4, 4, 0, cmd::Consecutive::Channels, bits>::with_width(
                                Q::TILE_ROWS);
                        for (unsigned b = 0; b < h_cnt; ++b) {
                            const uint64_t src_w = (sm_heads + (h0 + b) * Q::D_TILE_B) / 16;
                            const uint64_t dst_w = (sm_rope_tmp + size_t(b) * Q::TILE_ROWS * 64) / 16;
                            dma::issueRowCopy(Copy::route(target, 1ULL << ctx.chipId),
                                              Copy::addresses(src_w, dst_w) | Copy::Remote | (240 + b * 4 + tile),
                                              d_lay, s_lay, Copy::row_buffers(src_w, dst_w));
                        }
                        for (unsigned b = 0; b < h_cnt; ++b) {
                            sync::wait(240 + b * 4 + pt);
                        }
                        device::barrier::rvWaitForAllCmd(ctx);
                        sync::command_barrier_4t(ctx);
                    }
                    device::barrierForRVsInThisTile(ctx);
                }

                const bool second = tile >= 2;
                switch (rv) {
                case 0:
                    vp_rope_heads<0, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, total_rows, second, scale_bits);
                    break;
                case 1:
                    vp_rope_heads<1, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, total_rows, second, scale_bits);
                    break;
                case 2:
                    vp_rope_heads<2, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, total_rows, second, scale_bits);
                    break;
                default:
                    vp_rope_heads<3, Q::TILE_ROWS, ROW_W, Q::D, ApplyScale>(
                        sm_heads, sm_rope_tmp, sm_cos, sm_sin, sm_scratch, h0, total_rows, second, scale_bits);
                    break;
                }
                device::barrierForRVsInThisTile(ctx);
                if (rv == 0) {
                    const unsigned active_vps = total_rows < 4 ? total_rows : 4;
                    for (unsigned u = 0; u < active_vps; ++u) {
                        sync::wait(signals::kVectorReduceBase + u);
                    }
                    device::barrier::rvWaitForSyncCmdDone(ctx);
                }
                device::barrierForRVsInThisTile(ctx);
            }
        }
        if (h0 + h_cnt < NumLocalH) {
            if (rv == 0) {
                sync::command_barrier_4t(ctx);
            }
            device::barrierForRVsInThisTile(ctx);
        }
    }
    if (rv == 0) {
        sync::command_barrier_4t(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}

// Stores [TILE_ROWS, NumLocalH, D] from 128C SM to global [1, GlobalH, ROWS, D] 128C GM.
template<typename Config, unsigned NumLocalH>
TK_DEVICE inline void store_heads_128c(Context &ctx, uint64_t sm_heads, uint64_t gm_base, unsigned row0) {
    using Q                  = QkvGeom<Config>;
    constexpr unsigned ROW_W = NumLocalH * (Q::D_TILE_B / Q::SM_WORD);
    constexpr unsigned D_CH  = Q::D / 128; // 1 for D=128, 2 for D=256
    using HeadStore          = cmd::LocalDma<
        {.rows = Q::TILE_ROWS * D_CH, .row_bytes = 64, .pitch_bytes = 256},
        {.rows = Q::TILE_ROWS, .row_bytes = Q::D_TILE_B, .pitch_bytes = NumLocalH * Q::D_TILE_B}>;
    const unsigned tile = ctx.tileId;
    for (unsigned h = 0; h < NumLocalH; ++h) {
        const unsigned hg   = ctx.coreId * NumLocalH + h;
        const uint64_t gm   = gm_base + (uint64_t(hg) * Q::ROWS + row0) * Q::D_STRIDE_B + tile * 64;
        const unsigned sm_w = static_cast<unsigned>(sm_heads / Q::SM_WORD) + h * (Q::D_TILE_B / Q::SM_WORD);
        (void)ROW_W;
        cmd::StoreCmd<HeadStore>::issue(ctx, sm_w, gm, signals::kStoreDone);
        wait(signals::kStoreDone);
    }
    device::barrier::rvWaitForAllCmd(ctx);
}

} // namespace tiiny::qkv::w4
