#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/sm_layout.h>
#include <tiiny/xh2/mem/transpose_issue.h>

namespace tiiny::tile {
struct HeadQkNormRopeConfig {
    unsigned head_dim;
    uint16_t q_scale_bits;
    unsigned qk_stripe_addr;
    unsigned qk_trans_addr;
    unsigned qk_sq_addr;
    unsigned qk_inv_addr;
    unsigned rope_tmp_0_addr;
    unsigned rope_tmp_1_addr;
    unsigned cos_addr;
    unsigned sin_addr;
    unsigned keep_addr;
};

template<HeadQkNormRopeConfig Cfg>
struct HeadQkNormRope {
    using Cmd   = cmd::VectorCmd;
    using SmCmd = cmd::SmDmaCmd;

    static constexpr uint64_t HEAD_FULL = cmd::VectorLayout<1, 64, 16, 16>::bits;

    static constexpr unsigned TILE_ROWS      = 256;
    static constexpr unsigned HEAD_BYTES     = TILE_ROWS * Cfg.head_dim * sizeof(uint16_t);
    static constexpr unsigned QK_SQ_BYTES    = 4 * 256 * 16; // 4 VPs x 256 SM16 units
    static constexpr unsigned QK_INV_BYTES   = 4 * 32 * 16;  // 4 chunks x 32 SM16 units
    static constexpr unsigned ROPE_TMP_BYTES = 4 * 64 * 4 * 16;

    static_assert(Cfg.head_dim == 128);
    static_assert((Cfg.qk_stripe_addr | Cfg.qk_trans_addr | Cfg.qk_sq_addr | Cfg.qk_inv_addr | Cfg.rope_tmp_0_addr |
                   Cfg.rope_tmp_1_addr | Cfg.cos_addr | Cfg.sin_addr | Cfg.keep_addr) %
                      64 ==
                  0);
    static_assert(
        mem::isValidLayout({
            {Cfg.qk_stripe_addr, HEAD_BYTES},
            {Cfg.qk_trans_addr, HEAD_BYTES},
            {Cfg.qk_sq_addr, QK_SQ_BYTES},
            {Cfg.qk_inv_addr, QK_INV_BYTES},
            {Cfg.cos_addr, HEAD_BYTES},
            {Cfg.sin_addr, HEAD_BYTES},
            {Cfg.keep_addr, HEAD_BYTES},
        }),
        "HeadQkNormRope part_a SM regions must be 64-byte aligned, disjoint and within 4 MiB");
    static_assert(
        mem::isValidLayout({
            {Cfg.qk_stripe_addr, HEAD_BYTES},
            {Cfg.rope_tmp_0_addr, ROPE_TMP_BYTES},
            {Cfg.rope_tmp_1_addr, ROPE_TMP_BYTES},
            {Cfg.cos_addr, HEAD_BYTES},
            {Cfg.sin_addr, HEAD_BYTES},
            {Cfg.keep_addr, HEAD_BYTES},
        }),
        "HeadQkNormRope part_b SM regions must be 64-byte aligned, disjoint and within 4 MiB");

    template<unsigned VP, bool ScaleQ>
    static TK_DEVICE_INLINE void qk_norm_vp(uint16_t qk_eps_bits) {
        constexpr uint64_t flat2  = cmd::VectorLayout<1, 1, 256>::bits;
        constexpr uint64_t inv2   = cmd::VectorLayout<1, 1, 8>::bits;
        constexpr uint64_t sumIn  = cmd::VectorLayout<1, 32, 4, 4>::bits;
        constexpr uint64_t sumOut = cmd::VectorLayout<1, 1, 4>::bits;
        constexpr uint64_t mat2   = cmd::VectorLayout<2, 32, 4, 4, 128>::bits;
        constexpr uint64_t vec2   = cmd::VectorLayout<2, 32, 4, 0, 4>::bits;
        constexpr uint16_t HALF16 = 0x3800u;

        const uint64_t sq = Cfg.qk_sq_addr / 16 + VP * 256;
        uint64_t inv[4];
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t st_c = Cfg.qk_trans_addr / 16 + c * 1024 + VP * 256;
            inv[c]              = Cfg.qk_inv_addr / 16 + c * 32 + VP * 8;
            Cmd::square<VP>(st_c, sq, flat2);
            Cmd::sumMean64<VP>(sq, inv[c], sumIn, sumOut);
            Cmd::sumMean64<VP>(sq + 128, inv[c] + 4, sumIn, sumOut);
            // sumMean64 divides by 2^6=64; multiplying by 0.5 yields 1/4 of each 32-dim mean.
            Cmd::scaleScalar<VP>(inv[c], inv[c], HALF16, inv2);
        }
        Cmd::binary<VP>(Cmd::Add, inv[0], inv[1], inv[0], inv2, inv2);
        Cmd::binary<VP>(Cmd::Add, inv[2], inv[3], inv[2], inv2, inv2);
        Cmd::binary<VP>(Cmd::Add, inv[0], inv[2], inv[0], inv2, inv2);
        Cmd::shiftScalar<VP>(inv[0], inv[0], qk_eps_bits, inv2);
        Cmd::rsqrt<VP>(inv[0], inv[0], inv2);
        if constexpr (ScaleQ) {
            Cmd::scaleScalar<VP>(inv[0], inv[0], Cfg.q_scale_bits, inv2);
        }
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t st_c = Cfg.qk_trans_addr / 16 + c * 1024 + VP * 256;
            const uint64_t done = (c == 3) ? (Cmd::Sync | (signals::kVectorReduceBase + VP)) : 0ULL;
            Cmd::binary<VP>(Cmd::Mul, st_c, inv[0], st_c, mat2, vec2, Cmd::FP16, done);
        }
    }

    template<unsigned VP, bool ApplyKeep>
    static TK_DEVICE_INLINE void norm_w_rope_vp(uint64_t norm_w,
                                                uint64_t dst_sm16) {
        constexpr uint64_t STRIPE_MAT = cmd::VectorLayout<1, 64, 4, 4>::bits;
        constexpr uint64_t STRIPE_VEC = cmd::VectorLayout<1, 64, 4, 0>::bits;
        constexpr uint64_t CS_CHUNK   = cmd::VectorLayout<1, 64, 4, 16>::bits;
        constexpr uint64_t row_off    = VP * 1024;
        const uint64_t t0             = Cfg.rope_tmp_0_addr / 16 + VP * 256;
        const uint64_t t1             = Cfg.rope_tmp_1_addr / 16 + VP * 256;
        const uint64_t dst_vp         = dst_sm16 + row_off;

#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t s_c = Cfg.qk_stripe_addr / 16 + c * 1024 + VP * 256;
            Cmd::binary<VP>(Cmd::Mul, s_c, norm_w + c * 4, s_c, STRIPE_MAT, STRIPE_VEC);
        }
#pragma unroll
        for (unsigned p = 0; p < 2; ++p) {
            const uint64_t lo     = Cfg.qk_stripe_addr / 16 + p * 1024 + VP * 256;
            const uint64_t hi     = Cfg.qk_stripe_addr / 16 + (p + 2) * 1024 + VP * 256;
            const uint64_t c_lo   = Cfg.cos_addr / 16 + row_off + p * 4;
            const uint64_t c_hi   = Cfg.cos_addr / 16 + row_off + (p + 2) * 4;
            const uint64_t s_lo   = Cfg.sin_addr / 16 + row_off + p * 4;
            const uint64_t s_hi   = Cfg.sin_addr / 16 + row_off + (p + 2) * 4;
            const uint64_t out_lo = dst_vp + p * 4;
            const uint64_t out_hi = dst_vp + (p + 2) * 4;
            const uint64_t done   = (!ApplyKeep && p == 1) ? (Cmd::Sync | (signals::kVectorReduceBase + VP)) : 0ULL;

            Cmd::binary_strided<VP>(Cmd::MaskMul, lo, c_lo, t0, STRIPE_MAT, STRIPE_MAT, CS_CHUNK);
            Cmd::binary_strided<VP>(Cmd::MaskMul, hi, s_lo, t1, STRIPE_MAT, STRIPE_MAT, CS_CHUNK);
            Cmd::binary_strided<VP>(Cmd::MaskSub, t0, t1, out_lo, CS_CHUNK, STRIPE_MAT, STRIPE_MAT);

            Cmd::binary_strided<VP>(Cmd::MaskMul, hi, c_hi, t0, STRIPE_MAT, STRIPE_MAT, CS_CHUNK);
            Cmd::binary_strided<VP>(Cmd::MaskMul, lo, s_hi, t1, STRIPE_MAT, STRIPE_MAT, CS_CHUNK);
            Cmd::binary_strided<VP>(Cmd::MaskAdd, t0, t1, out_hi, CS_CHUNK, STRIPE_MAT, STRIPE_MAT, Cmd::FP16, done);
        }
        if constexpr (ApplyKeep) {
            Cmd::binary<VP>(Cmd::MaskMul, dst_vp, Cfg.keep_addr / 16 + row_off, dst_vp, HEAD_FULL, HEAD_FULL, Cmd::FP16,
                            Cmd::Sync | (signals::kVectorReduceBase + VP));
        }
    }

    template<bool ScaleQ>
    static HDPL_KEYWORD_DEVICE void part_a(Context &ctx, uint64_t block_out_addr, unsigned h_local,
                                           uint16_t qk_eps_bits) {
        constexpr uint64_t STRIPE_IN =
            cmd::TensorLayout<1, 256, 4, 32>::bits;
        constexpr uint64_t STRIPE_OUT =
            cmd::linearLayout(1024);
        using Trans = cmd::Fp16Transpose32x32<8>;

        const auto target    = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{0}, ctx.tileId, ctx.corePhyId);
        const uint64_t route = SmCmd::route(target, 1ULL << ctx.chipId);
        const uint64_t base  = block_out_addr / 16 + h_local * 16;

#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t s = base + c * 4;
            const uint64_t d = Cfg.qk_stripe_addr / 16 + c * 1024;
            dma::issueCopy(route, SmCmd::addresses(s, d) | SmCmd::Local | (signals::kRowTransferBase + c), STRIPE_OUT,
                           STRIPE_IN, SmCmd::buffers(s, d));
        }
        sync::waitAll<signals::kRowTransferBase, 4>();

#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t s = Cfg.qk_stripe_addr / 16 + c * 1024;
            const uint64_t d = Cfg.qk_trans_addr / 16 + c * 1024;
            dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (signals::kRowTransferBase + c),
                                Trans::trans, Trans::native, 0, 0, 0, Cmd::buffers(s, d));
        }
        sync::waitAll<signals::kRowTransferBase, 4>();

        qk_norm_vp<0, ScaleQ>(qk_eps_bits);
        qk_norm_vp<1, ScaleQ>(qk_eps_bits);
        qk_norm_vp<2, ScaleQ>(qk_eps_bits);
        qk_norm_vp<3, ScaleQ>(qk_eps_bits);
        sync::waitAll<signals::kVectorReduceBase, 4>();

#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const uint64_t s = Cfg.qk_trans_addr / 16 + c * 1024;
            const uint64_t d = Cfg.qk_stripe_addr / 16 + c * 1024;
            dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (signals::kRowTransferBase + c),
                                Trans::native, Trans::trans, 0, 0, 0, Cmd::buffers(s, d));
        }
        sync::waitAll<signals::kRowTransferBase, 4>();
    }

    template<bool ApplyKeep>
    static HDPL_KEYWORD_DEVICE void part_b(uint64_t norm_w_addr, uint64_t dst_contig_addr) {
        const uint64_t norm_w = norm_w_addr / 16;
        const uint64_t dst    = dst_contig_addr / 16;
        norm_w_rope_vp<0, ApplyKeep>(norm_w, dst);
        norm_w_rope_vp<1, ApplyKeep>(norm_w, dst);
        norm_w_rope_vp<2, ApplyKeep>(norm_w, dst);
        norm_w_rope_vp<3, ApplyKeep>(norm_w, dst);
        sync::waitAll<signals::kVectorReduceBase, 4>();
    }
};
} // namespace tiiny::tile
