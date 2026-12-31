#pragma once
// Parameterized W4 2-macro (KERNELS=16) SwiGLU/GeGLU expert engine for XH2.
// The plan checks Gate/Up and Down against the supported K steps and WB layouts.
#include <cstdint>
#include <type_traits>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/te/weight_panel.h>

namespace tiiny::moe::generic {
using sync::wait;

template<typename Config>
struct W4Geom {
    static constexpr unsigned HIDDEN     = Config::HiddenSize;
    static constexpr unsigned INTER_REAL = Config::IntermediateSize;
    static constexpr unsigned INTER_PAD  = Config::PaddedIntermediate;
    static constexpr unsigned EXPERTS    = Config::NumExperts;
    static constexpr unsigned CAPACITY   = Config::Capacity;

    static constexpr unsigned TILES            = 4;
    static constexpr unsigned PAIRS            = 2;
    static constexpr unsigned MACROS           = 4;
    static constexpr unsigned SLOTS            = 3;
    static constexpr unsigned SM_WORD          = 16;
    static constexpr unsigned GM_LINE          = 64;
    static constexpr unsigned GROUPS_PER_MACRO = 9;

    static constexpr unsigned FIELDS_WORDS  = 72 * 1024 / SM_WORD;
    static constexpr unsigned RECORD_BYTES  = 1152;
    static constexpr unsigned RECORD_WORDS  = RECORD_BYTES / SM_WORD;
    static constexpr unsigned SLOT_WORDS    = FIELDS_WORDS + MACROS * RECORD_WORDS;
    static constexpr unsigned EXP_OFF_WORDS = 256 / SM_WORD;
    static constexpr unsigned SIG_OFF_WORDS = (256 + (GROUPS_PER_MACRO + 1) * 32) / SM_WORD;

    static constexpr unsigned GATE_K_GROUPS     = HIDDEN / 64;
    static constexpr unsigned DOWN_K_GROUPS     = INTER_REAL / 64;
    static constexpr unsigned DOWN_K_PAD_GROUPS = INTER_PAD / 64;
    static constexpr unsigned GATE_N_BLOCKS     = INTER_PAD / 256;
    static constexpr unsigned DOWN_N_BLOCKS     = HIDDEN / 256;

    static constexpr unsigned INPUT_WORDS      = HIDDEN / 64;
    static constexpr unsigned INPUT_BYTES      = INPUT_WORDS * SM_WORD;
    static constexpr unsigned HIDDEN_ROW_WORDS = INTER_PAD / 32;
    static constexpr unsigned HIDDEN_ROW_BYTES = HIDDEN_ROW_WORDS * SM_WORD;
    static constexpr unsigned PRODUCT_WORDS    = INTER_PAD / 64;
    static constexpr unsigned PRODUCT_BYTES    = PRODUCT_WORDS * SM_WORD;
    static constexpr unsigned OUTPUT_WORDS     = HIDDEN / 32;
    static constexpr unsigned OUTPUT_BYTES     = OUTPUT_WORDS * SM_WORD;

    static constexpr unsigned GATE_EXP_BYTES = INTER_PAD * HIDDEN / (TILES * 64);
    static constexpr unsigned GATE_SIG_BYTES = GATE_EXP_BYTES * 2;
    static constexpr unsigned DOWN_EXP_BYTES = HIDDEN * INTER_REAL / (TILES * 64);
    static constexpr unsigned DOWN_SIG_BYTES = DOWN_EXP_BYTES * 2;

    static_assert(HIDDEN > 1024 && HIDDEN % 256 == 0);
    static_assert(INTER_REAL > 0 && INTER_REAL % 64 == 0 && INTER_PAD % 256 == 0);
    static_assert(INTER_PAD >= INTER_REAL && INTER_PAD < INTER_REAL + 128);
    static_assert(GATE_EXP_BYTES % GM_LINE == 0 && DOWN_EXP_BYTES % GM_LINE == 0);
    static_assert(RECORD_WORDS * SM_WORD == RECORD_BYTES);
    static_assert(CAPACITY >= 1 && CAPACITY <= 256);
};

// Tile-local signal assignments kept disjoint from signals::kTensorDone (7) and kNlTableDone (210).
struct Signals {
    static constexpr unsigned WB_BASE         = signals::kPanelStageBase; // 8 signals: 55..62 (band 0 + records)
    static constexpr unsigned WB_BAND2_BASE   = 63;                       // 4 signals: 63..66 (2-band WB load)
    static constexpr unsigned MANTISSA_BASE   = 163;                      // 6 signals: 163..168 (2 per slot)
    static constexpr unsigned FIELD_COPY_BASE = 256;
    static constexpr unsigned FIELD_PLANES    = 6;   // Three chunks with two sending tiles each.
    static constexpr unsigned EXP_COPY_BASE   = 170; // 6 signals: 170..175 (up to 3 chunks x 2 halves)
    static constexpr unsigned SCATTER_BASE    = 180; // 4 signals: 180..183
    static constexpr unsigned SIG_COPY_BASE   = 184; // 6 signals: 184..189 (up to 3 chunks x 2 halves)
    static constexpr unsigned LOAD_EXP        = 228; // +2 per ping-pong scale buffer (228, 230->wait, use 233!)
    static constexpr unsigned LOAD_SIG        = 229;
    static constexpr unsigned LOAD_EXP1       = 233;
    static constexpr unsigned LOAD_SIG1       = 234;
    static constexpr unsigned PRODUCT_DONE    = 169;
    static constexpr unsigned PACK_PAIR_BASE  = 210; // 2 signals: 210..211 (reused after NL)
    static constexpr unsigned PACK_DONE       = 227;
    static constexpr unsigned SCATTER_BASE1   = 235; // 4 signals: 235..238 (double-buffered partial)
};

template<typename T, typename = void>
struct HasDoublePartial : std::false_type {};

template<typename T>
struct HasDoublePartial<T, std::void_t<decltype(T::DoublePartial)>> : std::bool_constant<T::DoublePartial> {};

template<typename T, typename = void>
struct WeightBitsOf {
    static constexpr unsigned value = 4u;
};

template<typename T>
struct WeightBitsOf<T, std::void_t<decltype(T::WeightBits)>> {
    static constexpr unsigned value = T::WeightBits;
    static_assert(value >= 4u && value <= 8u);
};

struct ProjectionWeights {
    uint64_t mantissa;
    uint64_t exponent;
    uint64_t significand;
};

struct ExpertWeights {
    ProjectionWeights gate;
    ProjectionWeights up;
    ProjectionWeights down;
};

template<typename Config>
TK_DEVICE inline ProjectionWeights gate_projection(uint64_t base, unsigned expert_id, unsigned tile) {
    const uint64_t index = uint64_t(tile) * Config::NumExperts + expert_id;
    return {
        base + uint64_t(expert_id) * Config::GateMantissaStride,
        base + Config::GateExponentOffset + index * Config::GateExponentStride,
        base + Config::GateSignificandOffset + index * Config::GateSignificandStride,
    };
}

template<typename Config>
TK_DEVICE inline ProjectionWeights down_projection(uint64_t base, unsigned expert_id, unsigned tile) {
    const uint64_t index = uint64_t(tile) * Config::NumExperts + expert_id;
    return {
        base + uint64_t(expert_id) * Config::DownMantissaStride,
        base + Config::DownExponentOffset + index * Config::DownExponentStride,
        base + Config::DownSignificandOffset + index * Config::DownSignificandStride,
    };
}

TK_DEVICE_INLINE void sm_copy(Context &ctx, unsigned target_tile, unsigned signal, uint64_t from, uint64_t to,
                              uint64_t output_layout, uint64_t input_layout, uint64_t ctrl = 0, uint64_t ring = 0) {
    dma::copyRows(ctx, target_tile, signal, from, to, output_layout, input_layout, ctrl, ring);
}

// Clears only the small WB record prefixes/holes (3 x 4.6 KB) and scale/params tail slack
// once per kernel invocation. Mantissa slots need not be cleared because 2-band WB loads
// leave WB row 1's exponent/significand fields permanently zero.
template<typename Config>
TK_DEVICE inline void zero_weight_arena(Context &ctx) {
    using G                         = W4Geom<Config>;
    using Sm                        = typename Config::Sm;
    const auto zero                 = vec::splat(0);
    constexpr unsigned FIELDS_BYTES = G::FIELDS_WORDS * G::SM_WORD;
    constexpr unsigned REC_BYTES    = G::MACROS * G::RECORD_BYTES;
    static_assert(REC_BYTES % 64 == 0);
#pragma unroll
    for (unsigned s = 0; s < G::SLOTS; ++s) {
        const unsigned base = s * G::SLOT_WORDS * G::SM_WORD + FIELDS_BYTES;
        for (unsigned off = 0; off < REC_BYTES; off += 64) {
            vec::write(Sm::slot0 + base + off, zero);
        }
    }
    constexpr unsigned S_TAIL = Config::ScaleBufBytes - Config::ScaleTailBytes;
    constexpr unsigned P_TAIL = Config::ParamsBufBytes - Config::ParamsTailBytes;
    for (unsigned off = 0; off < Config::ScaleTailBytes; off += 64) {
        vec::write(Sm::scale0 + S_TAIL + off, zero);
        vec::write(Sm::scale1 + S_TAIL + off, zero);
    }
    for (unsigned off = 0; off < Config::ParamsTailBytes; off += 64) {
        vec::write(Sm::params0 + P_TAIL + off, zero);
        vec::write(Sm::params1 + P_TAIL + off, zero);
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

template<typename Config, unsigned ExpBytes, unsigned SigBytes>
TK_DEVICE inline void load_scales(Context &ctx, const ProjectionWeights &weights, unsigned scale_buf) {
    using Sm            = typename Config::Sm;
    const unsigned exp  = (scale_buf == 0 ? Sm::scale0 : Sm::scale1) / 16;
    const unsigned sig  = (scale_buf == 0 ? Sm::params0 : Sm::params1) / 16;
    const unsigned esig = scale_buf == 0 ? Signals::LOAD_EXP : Signals::LOAD_EXP1;
    const unsigned ssig = scale_buf == 0 ? Signals::LOAD_SIG : Signals::LOAD_SIG1;
    cmd::LoadCmd<cmd::LinearDma<ExpBytes>>::issue(ctx, weights.exponent, exp, esig);
    cmd::LoadCmd<cmd::LinearDma<SigBytes>>::issue(ctx, weights.significand, sig, ssig);
}

TK_DEVICE_INLINE void wait_scales(unsigned scale_buf) {
    if (scale_buf == 0) {
        sync::waitAll<Signals::LOAD_EXP, 2>();
    } else {
        sync::waitAll<Signals::LOAD_EXP1, 2>();
    }
}

// Each (64K x 32N) packed group occupies 256 * W_BITS bytes in GM and expands to 2048 bytes in SM.
// One 256-channel block has 8 x 32C output groups; tile t receives groups 2t (plane 0) and 2t+1 (plane 1).
template<typename Config, unsigned KGroups, unsigned GStep>
TK_DEVICE_INLINE void fetch_w4_step(Context &ctx, uint64_t gm_base, unsigned b256, unsigned g0, unsigned slot) {
    if (ctx.tileId != 0) {
        return;
    }
    using G    = W4Geom<Config>;
    using Load = cmd::GmDmaCmd;
    static_assert(GStep > 0 && GStep <= 16 && GStep <= KGroups);

    constexpr unsigned W_BITS         = WeightBitsOf<Config>::value;
    constexpr unsigned GROUP_GM_BYTES = 256u * W_BITS;
    constexpr unsigned GROUP_GM_LINES = 4u * W_BITS;
    constexpr unsigned GM_SLICE       = GStep * GROUP_GM_BYTES;
    constexpr unsigned SM_SLICE       = GStep * 2048u;
    constexpr unsigned PLANE_PITCH    = KGroups * GROUP_GM_BYTES;
    constexpr unsigned TILE_PITCH     = 2 * PLANE_PITCH;
    constexpr unsigned WORD_COUNT_LOC = SM_SLICE / G::SM_WORD;
    constexpr unsigned WORD_COUNT_OTH = 3 * WORD_COUNT_LOC;
    constexpr uint64_t DST_LOCAL      = cmd::VectorLayout<2, 1, WORD_COUNT_LOC, 0, G::FIELDS_WORDS / 2>::bits;
    constexpr uint64_t DST_OTHER      = cmd::VectorLayout<2, 1, WORD_COUNT_OTH, 0, G::FIELDS_WORDS / 2>::bits;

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
        base_line + uint64_t(b256 * 8) * (KGroups * GROUP_GM_LINES) + uint64_t(g0) * GROUP_GM_LINES;
    const uint64_t dst_word = uint64_t(slot) * G::SLOT_WORDS;

    // Issue remote tiles first, then local tile 0.
    {
        uint64_t route = Load::template packedWeight<W_BITS>();
        uint64_t buf   = 0;
        uint64_t ctrl =
            Load::DestinationSync | Load::distribute(SM_SLICE / G::GM_LINE, true) | (Signals::MANTISSA_BASE + 2 * slot);
        uint64_t gm   = OtherSrc::Gm;
        uint64_t chip = OtherSrc::Extent;
        Load::chipMask(1ULL << ctx.chipId, route);
        Load::sourceChip(ctx.chipId, chip);
        Load::targets(cmd::physical_mask(cmd::TileMask{0b1110U}, 0, 0).value << ctx.corePhyId, route);
        Load::gmLine(step_line + 2 * KGroups * GROUP_GM_LINES, gm);
        Load::loadDestination(dst_word, ctrl);
        Load::buffer(dst_word, buf);
        Load::issue(chip, buf, DST_OTHER, gm, route, ctrl);
    }
    {
        uint64_t route = Load::template packedWeight<W_BITS>();
        uint64_t buf   = 0;
        uint64_t ctrl  = Load::DestinationSync | Load::distribute(SM_SLICE / G::GM_LINE, false) |
                         (Signals::MANTISSA_BASE + 2 * slot + 1);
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

// Copies one (b128, g0) exponent+significand slice from the sender tile into the
// target tile's WB field records, matching the hardware WB row traversal order (0, 2, 1).
template<typename Config, unsigned KGroups, unsigned GStep>
TK_DEVICE inline void stage_fields_step(Context &ctx, unsigned b256, unsigned g0, unsigned slot, unsigned scale_buf) {
    using G    = W4Geom<Config>;
    using Sm   = typename Config::Sm;
    using Copy = cmd::SmDmaCmd;
    using cmd::VectorLayout;
    static_assert(GStep > 0 && GStep <= 16 && GStep <= KGroups);

    const unsigned tile       = ctx.tileId;
    const uint64_t dst_base   = uint64_t(slot) * G::SLOT_WORDS + G::FIELDS_WORDS + 2 * G::RECORD_WORDS * (tile % 2);
    const uint64_t exp_dst    = dst_base + G::EXP_OFF_WORDS;
    const uint64_t sig_dst    = dst_base + G::SIG_OFF_WORDS;
    const uint64_t scale_base = (scale_buf == 0 ? Sm::scale0 : Sm::scale1) / G::SM_WORD;
    const uint64_t param_base = (scale_buf == 0 ? Sm::params0 : Sm::params1) / G::SM_WORD;
    constexpr unsigned REC    = G::RECORD_WORDS;
    // Each sender targets two tiles. One receiver may still be waiting for
    // this step when the other starts prefetching the next ring slot.
    constexpr unsigned STRIDE = 2 * Signals::FIELD_PLANES;
    static_assert(Signals::FIELD_COPY_BASE + G::SLOTS * STRIDE <= signals::kIndicatorCount);
    const unsigned exp_base = Signals::FIELD_COPY_BASE + slot * STRIDE;
    const unsigned sig_base = exp_base + Signals::FIELD_PLANES;
    const auto wait_fields  = [](unsigned base, unsigned count) {
        for (unsigned i = 0; i < count; ++i) {
            wait(base + i);
        }
    };
    const unsigned exp_sig = exp_base + (tile % 2);
    const unsigned sig_sig = sig_base + (tile % 2);

    if constexpr (GStep == 16) {
        // Exact 1-DMA circular 3-row copy (rows 0, 2, 1). Safe tail bytes are reserved in Sm::scale/params.
#pragma unroll
        for (unsigned i = 0; i < G::PAIRS; ++i) {
            const unsigned b128   = 2 * b256 + i;
            const unsigned target = tile / 2 + 2 * i;
            const unsigned offset = b128 * KGroups + g0;
            sm_copy(ctx, target, exp_sig, scale_base + offset * 2, exp_dst,
                    VectorLayout<3, 2, 6, REC, 6>::bits, VectorLayout<1, 3, 12, 24>::bits, Copy::C16x16, REC / 2);
        }
        wait(exp_sig);
        wait(exp_base + (1 - tile % 2));
#pragma unroll
        for (unsigned i = 0; i < G::PAIRS; ++i) {
            const unsigned b128   = 2 * b256 + i;
            const unsigned target = tile / 2 + 2 * i;
            const unsigned offset = b128 * KGroups + g0;
            sm_copy(ctx, target, sig_sig, param_base + offset * 4, sig_dst,
                    VectorLayout<3, 2, 12, REC, 12>::bits, VectorLayout<1, 3, 24, 48>::bits, 0, REC);
        }
        wait(sig_sig);
        wait(sig_base + (1 - tile % 2));
    } else if constexpr (GStep == 12) {
        // Exactly 2 WB rows: groups 0..5 -> WB row 0 (+0), groups 6..11 -> WB row 2 (+12 exp / +24 sig).
        // WB row 1 stays permanently zero from zero_weight_arena.
#pragma unroll
        for (unsigned i = 0; i < G::PAIRS; ++i) {
            const unsigned b128   = 2 * b256 + i;
            const unsigned target = tile / 2 + 2 * i;
            const unsigned offset = b128 * KGroups + g0;
            sm_copy(ctx, target, exp_sig, scale_base + offset * 2, exp_dst,
                    VectorLayout<2, 2, 6, REC, 12>::bits, VectorLayout<1, 2, 12, 12>::bits, Copy::C16x16);
        }
        wait(exp_sig);
        wait(exp_base + (1 - tile % 2));
#pragma unroll
        for (unsigned i = 0; i < G::PAIRS; ++i) {
            const unsigned b128   = 2 * b256 + i;
            const unsigned target = tile / 2 + 2 * i;
            const unsigned offset = b128 * KGroups + g0;
            sm_copy(ctx, target, sig_sig, param_base + offset * 4, sig_dst,
                    VectorLayout<2, 2, 12, REC, 24>::bits, VectorLayout<1, 2, 24, 24>::bits, 0);
        }
        wait(sig_sig);
        wait(sig_base + (1 - tile % 2));
    } else if constexpr (GStep >= 7 && GStep <= 11) {
        // Fast barrier-free 3-chunk copy for GStep in [7, 11] (e.g. Qwen3-4B GStep=8, Gemma4 Down GStep=11).
        // Chunk 0: groups 0..5 -> M0/M1 WB row 0. Chunk 1: groups 6..min(8,GStep-1) -> M0 WB row 2.
        // Chunk 2: groups 9..GStep-1 -> M1 WB row 2. Unused groups stay zero from zero_weight_arena.
        constexpr unsigned MID_G  = (GStep >= 9) ? 3 : (GStep - 6);
        constexpr unsigned TAIL_G = (GStep > 9) ? (GStep - 9) : 0;
#pragma unroll
        for (unsigned i = 0; i < G::PAIRS; ++i) {
            const unsigned b128   = 2 * b256 + i;
            const unsigned target = tile / 2 + 2 * i;
            const unsigned offset = b128 * KGroups + g0;
            sm_copy(ctx, target, exp_sig, scale_base + offset * 2, exp_dst,
                    VectorLayout<1, 2, 6, REC>::bits, VectorLayout<1, 2, 6, 6>::bits, Copy::C16x16);
            sm_copy(ctx, target, exp_sig + 2, scale_base + (offset + 6) * 2,
                    exp_dst + 12, cmd::linearLayout(MID_G * 2), cmd::linearLayout(MID_G * 2), Copy::C16x16);
            if constexpr (TAIL_G > 0) {
                sm_copy(ctx, target, exp_sig + 4, scale_base + (offset + 9) * 2,
                        exp_dst + REC + 12, cmd::linearLayout(TAIL_G * 2), cmd::linearLayout(TAIL_G * 2), Copy::C16x16);
            }
        }
        wait_fields(exp_base, TAIL_G > 0 ? 6 : 4);
#pragma unroll
        for (unsigned i = 0; i < G::PAIRS; ++i) {
            const unsigned b128   = 2 * b256 + i;
            const unsigned target = tile / 2 + 2 * i;
            const unsigned offset = b128 * KGroups + g0;
            sm_copy(ctx, target, sig_sig, param_base + offset * 4, sig_dst,
                    VectorLayout<1, 2, 12, REC>::bits, VectorLayout<1, 2, 12, 12>::bits, 0);
            sm_copy(ctx, target, sig_sig + 2, param_base + (offset + 6) * 4,
                    sig_dst + 24, cmd::linearLayout(MID_G * 4), cmd::linearLayout(MID_G * 4), 0);
            if constexpr (TAIL_G > 0) {
                sm_copy(ctx, target, sig_sig + 4, param_base + (offset + 9) * 4,
                        sig_dst + REC + 24, cmd::linearLayout(TAIL_G * 4), cmd::linearLayout(TAIL_G * 4), 0);
            }
        }
        wait_fields(sig_base, TAIL_G > 0 ? 6 : 4);
    } else {
        // General 1 <= GStep <= 6: groups 0..2 -> M0 row0, 3..5 -> M1 row0.
        static_assert(GStep <= 6, "No WB scale layout for 13..15 K-groups");
        auto copy_chunk = [&](unsigned macro, unsigned group_start, unsigned count, bool is_sig) {
            const unsigned word_scale = is_sig ? 4 : 2;
            const unsigned dst_off    = macro * REC;
            const unsigned c_words    = count * word_scale;
            const uint64_t layout     = cmd::linearLayout(c_words);
            const unsigned sig        = (is_sig ? sig_base : exp_base) + 2 * macro + (tile % 2);
            const uint64_t base_src   = is_sig ? param_base : scale_base;
            const uint64_t base_dst   = is_sig ? sig_dst : exp_dst;
            const uint64_t ctrl       = is_sig ? 0 : Copy::C16x16;
            for (unsigned i = 0; i < G::PAIRS; ++i) {
                const unsigned b128   = 2 * b256 + i;
                const unsigned target = tile / 2 + 2 * i;
                const unsigned offset = b128 * KGroups + g0 + group_start;
                sm_copy(ctx, target, sig, base_src + offset * word_scale, base_dst + dst_off, layout, layout, ctrl);
            }
        };
        const unsigned n0 = GStep >= 3 ? 3 : GStep;
        copy_chunk(0, 0, n0, false);
        if constexpr (GStep > 3) {
            copy_chunk(1, 3, GStep - 3, false);
        }
        wait_fields(exp_base, GStep > 3 ? 4 : 2);
        copy_chunk(0, 0, n0, true);
        if constexpr (GStep > 3) {
            copy_chunk(1, 3, GStep - 3, true);
        }
        wait_fields(sig_base, GStep > 3 ? 4 : 2);
    }
}

// When GStep <= 12, WB row 1 (offset 1536 in SM ring -> WbWord 384) has zero scales in the
// record, so only band 0 (groups 0..5 -> WbWord 0) and band 2 (groups 6..11 -> WbWord 768)
// need to be transferred to the Weight Buffer, cutting SM->WB traffic by 33%.
template<typename Config, unsigned GStep = 16>
TK_DEVICE_INLINE void stage_wb_step(Context &ctx, unsigned bank, unsigned slot) {
    using G                           = W4Geom<Config>;
    using WB                          = cmd::WeightBufferCmd;
    constexpr unsigned MACRO_WORDS    = G::FIELDS_WORDS / G::MACROS;
    constexpr unsigned FRAGMENT_WORDS = MACRO_WORDS / 3;
    constexpr auto PARAMETERS         = cmd::WbLayout::BIAS;
    static_assert(MACRO_WORDS == PARAMETERS.value);

    const uint64_t base         = uint64_t(slot) * G::SLOT_WORDS;
    const uint64_t records_sm16 = base + G::FIELDS_WORDS;
    wait(Signals::MANTISSA_BASE + 2 * slot + (ctx.tileId == 0 ? 1 : 0));
    if constexpr (GStep <= 12) {
        constexpr uint64_t BAND_SHAPE = cmd::linearLayout(FRAGMENT_WORDS);
#pragma unroll
        for (unsigned i = 0; i < G::MACROS; ++i) {
            const uint64_t plane_off = base + i * FRAGMENT_WORDS + (i >= 2 ? 4 * FRAGMENT_WORDS : 0);
            const cmd::SmWord addr0{plane_off};
            dma::loadWeight<0>(ctx, WB::target(bank, i), WB::control(addr0, cmd::WbWord{0}, Signals::WB_BASE + i),
                               BAND_SHAPE, WB::buffer(addr0));
            if constexpr (GStep > 6) {
                const cmd::SmWord addr2{plane_off + 2 * FRAGMENT_WORDS};
                dma::loadWeight<0>(
                    ctx, WB::target(bank, i),
                    WB::control(addr2, cmd::WbWord{2 * FRAGMENT_WORDS}, Signals::WB_BAND2_BASE + i), BAND_SHAPE,
                    WB::buffer(addr2));
            }
        }
        te::WeightPanel::records<Signals::WB_BASE + G::MACROS>(ctx, bank, cmd::SmWord{records_sm16});
        sync::waitAll<Signals::WB_BASE, 2 * G::MACROS>();
        if constexpr (GStep > 6) {
            sync::waitAll<Signals::WB_BAND2_BASE, G::MACROS>();
        }
    } else {
        using Panel = te::WeightPanel;
        static_assert(Panel::PAGE_WORDS == G::FIELDS_WORDS && Panel::RECORD_WORDS == G::RECORD_WORDS);
        Panel::stage<Panel::Order::Interleaved2, Signals::WB_BASE>(
            ctx, bank, cmd::SmWord{base}, cmd::SmWord{records_sm16});
    }
}

template<unsigned KGroups, unsigned Step, unsigned Steps>
constexpr unsigned step_groups() {
    if constexpr (Steps >= 2 && (KGroups % 16) == 8) {
        if constexpr (Step < 2) {
            return 12;
        }
        return 16;
    }
    if constexpr (Step == 0 && (KGroups % 16) != 0) {
        return KGroups % 16;
    }
    return 16;
}

template<unsigned KGroups, unsigned Step, unsigned Steps>
constexpr unsigned step_offset() {
    if constexpr (Steps >= 2 && (KGroups % 16) == 8) {
        if constexpr (Step == 0) {
            return KGroups - 12;
        }
        if constexpr (Step == 1) {
            return KGroups - 24;
        }
        return (Steps - 1 - Step) * 16;
    }
    return (Steps - 1 - Step) * 16;
}

template<unsigned KGroups, unsigned Steps>
constexpr unsigned slot_for(unsigned block, unsigned step) {
    if constexpr (Steps > 1 && (KGroups % 16) != 0) {
        return step == 0 ? 2 : (block * (Steps - 1) + (step - 1)) % 2;
    }
    return (block * Steps + step) % 3;
}

template<typename Config, unsigned OutRowWords>
TK_DEVICE inline void scatter_block_128c_issue(Context &ctx, unsigned rows, unsigned b256, uint64_t partial,
                                               uint64_t output_sm_word, unsigned sig_base) {
    using G                 = W4Geom<Config>;
    using Copy              = cmd::SmDmaCmd;
    constexpr unsigned BITS = cmd::channel_bits_for_width(G::CAPACITY);
    // Tiles 1 and 3 write at output_sm_word % 4 == 2, so each SM2SM destination span must fit PRIMARY_WORDS.
    constexpr unsigned MAX_ROWS = (cmd::SmBuffer::PRIMARY_WORDS - 4) / OutRowWords + 1;
    static_assert(MAX_ROWS >= 1);
    const unsigned tile = ctx.tileId;

    for (unsigned r0 = 0; r0 < rows; r0 += MAX_ROWS) {
        const unsigned cnt = (rows - r0 < MAX_ROWS) ? (rows - r0) : MAX_ROWS;
        const uint64_t src_layout =
            cmd::VectorLayout<1, 1, 2, 16, 0, cmd::Consecutive::Channels, BITS>::with_width(cnt);
        const uint64_t dst_layout =
            cmd::VectorLayout<1, 1, 2, OutRowWords, 0, cmd::Consecutive::Channels, BITS>::with_width(cnt);

#pragma unroll
        for (unsigned i = 0; i < G::TILES; ++i) {
            sm_copy(ctx, tile / 2 + 2 * (i % 2), sig_base + (tile % 2) + 2 * (i / 2), partial + uint64_t(r0) * 16 + 4 * i,
                    output_sm_word + uint64_t(r0) * OutRowWords + b256 * 8 + 2 * (tile % 2) + 4 * (i / 2), dst_layout,
                    src_layout, Copy::C16x16);
        }
        if (r0 + cnt < rows) {
            for (unsigned i = 0; i < G::TILES; ++i) {
                wait(sig_base + i);
            }
            device::barrier::alignCmdInThisCore(ctx);
        }
    }
}

template<typename Config, unsigned OutRowWords>
TK_DEVICE inline void scatter_block_128c(Context &ctx, unsigned rows, unsigned b256, uint64_t output_sm_word) {
    using G                = W4Geom<Config>;
    using Sm               = typename Config::Sm;
    const uint64_t partial = Sm::partial / G::SM_WORD;
    device::barrier::alignCmdInThisCore(ctx);
    scatter_block_128c_issue<Config, OutRowWords>(ctx, rows, b256, partial, output_sm_word, Signals::SCATTER_BASE);
    sync::waitAll<Signals::SCATTER_BASE, G::TILES>();
    device::barrier::alignCmdInThisCore(ctx);
}

// Generic pipelined W4 projection producing 128C FP16 output in output_sm_word.
// Input must be packed G32E8 with KPadGroups SM words per row.
// When NextKGroups > 0 and has_next is true, the last (block, step) overlaps prefetching
// block 0 step 0 of the next projection (mantissas + fields from next_scale_buf).
template<typename Config, unsigned KGroups, unsigned KPadGroups, unsigned NBlocks, unsigned OutRowWords,
         unsigned NextKGroups = 0>
TK_DEVICE inline unsigned project_w4(Context &ctx, unsigned rows, uint64_t gm_base, uint64_t input_sm_word,
                                     uint64_t output_sm_word, unsigned slot_base, unsigned scale_buf, bool primed,
                                     uint64_t next_gm_base = 0, unsigned next_scale_buf = 0, bool has_next = false) {
    using G  = W4Geom<Config>;
    using Sm = typename Config::Sm;
    using TE = cmd::TensorCmd;
    using cmd::TensorInput;
    using cmd::TensorOperand;
    using cmd::TensorOutput;
    using cmd::TensorShape;
    using cmd::TensorStrides;

    constexpr unsigned STEPS       = (KGroups + 15) / 16;
    constexpr bool DOUBLE_PART     = (STEPS > 1) && HasDoublePartial<Config>::value;
    constexpr uint64_t PART0_WORD  = Sm::partial / G::SM_WORD;
    constexpr uint64_t PART_STRIDE = G::CAPACITY * 16;
    constexpr uint64_t IN_STRIDE   = TensorStrides<0, KPadGroups>::bits;
    constexpr unsigned BITS        = cmd::channel_bits_for_width(G::CAPACITY);
    static_assert(STEPS >= 1 && STEPS <= 4);

    if (!primed) {
        constexpr unsigned G0_STEP = step_groups<KGroups, 0, STEPS>();
        constexpr unsigned G0_OFF  = step_offset<KGroups, 0, STEPS>();
        device::barrier::alignCmdInThisCore(ctx);
        fetch_w4_step<Config, KGroups, G0_STEP>(ctx, gm_base, 0, G0_OFF, slot_base % 3);
        wait_scales(scale_buf);
        stage_fields_step<Config, KGroups, G0_STEP>(ctx, 0, G0_OFF, slot_base % 3, scale_buf);
    }

    bool pending_scatter = false;
    unsigned pending_sig = Signals::SCATTER_BASE;
    bool pending_te_last = false;
    unsigned pending_blk = 0;

    for (unsigned block = 0; block < NBlocks; ++block) {
        const uint64_t part_word = DOUBLE_PART ? (PART0_WORD + (block & 1U) * PART_STRIDE) : PART0_WORD;
        const TensorOperand PART{part_word, TensorStrides<16, 16>::bits};
        const unsigned cur_sig = (DOUBLE_PART && (block & 1U)) ? Signals::SCATTER_BASE1 : Signals::SCATTER_BASE;

        auto run_step = [&]<unsigned S>(std::integral_constant<unsigned, S>) {
            constexpr unsigned G_STEP = step_groups<KGroups, S, STEPS>();
            constexpr unsigned G_OFF  = step_offset<KGroups, S, STEPS>();
            static_assert(G_STEP >= 10 && G_STEP <= 16, "2-macro TE requires G_STEP in [10, 16]");
            static_assert(G_OFF % 4 == 0, "TE input SM offset must be 64B-aligned (4 SM words)");
            const unsigned iter      = block * STEPS + S;
            const unsigned cur_idx   = slot_base + iter;
            const unsigned cur_slot  = cur_idx % 3;
            const unsigned next_slot = (cur_idx + 1) % 3;
            const unsigned bank      = cur_idx & 1U;

            if constexpr (S + 1 < STEPS) {
                constexpr unsigned NG_STEP = step_groups<KGroups, S + 1, STEPS>();
                constexpr unsigned NG_OFF  = step_offset<KGroups, S + 1, STEPS>();
                if (iter >= 2 && (iter % 2) == 0) {
                    device::barrier::alignCmdInThisCore(ctx);
                }
                fetch_w4_step<Config, KGroups, NG_STEP>(ctx, gm_base, block, NG_OFF, next_slot);
                stage_wb_step<Config, G_STEP>(ctx, bank, cur_slot);
                stage_fields_step<Config, KGroups, NG_STEP>(ctx, block, NG_OFF, next_slot, scale_buf);
            } else if (block + 1 < NBlocks) {
                constexpr unsigned NG_STEP = step_groups<KGroups, 0, STEPS>();
                constexpr unsigned NG_OFF  = step_offset<KGroups, 0, STEPS>();
                if (iter >= 2 && (iter % 2) == 0) {
                    device::barrier::alignCmdInThisCore(ctx);
                }
                fetch_w4_step<Config, KGroups, NG_STEP>(ctx, gm_base, block + 1, NG_OFF, next_slot);
                stage_wb_step<Config, G_STEP>(ctx, bank, cur_slot);
                stage_fields_step<Config, KGroups, NG_STEP>(ctx, block + 1, NG_OFF, next_slot, scale_buf);
            } else if constexpr (NextKGroups > 0) {
                if (has_next) {
                    constexpr unsigned NSTEPS  = (NextKGroups + 15) / 16;
                    constexpr unsigned NG_STEP = step_groups<NextKGroups, 0, NSTEPS>();
                    constexpr unsigned NG_OFF  = step_offset<NextKGroups, 0, NSTEPS>();
                    if (iter >= 2 && (iter % 2) == 0) {
                        device::barrier::alignCmdInThisCore(ctx);
                    }
                    fetch_w4_step<Config, NextKGroups, NG_STEP>(ctx, next_gm_base, 0, NG_OFF, next_slot);
                    stage_wb_step<Config, G_STEP>(ctx, bank, cur_slot);
                    wait_scales(next_scale_buf);
                    stage_fields_step<Config, NextKGroups, NG_STEP>(ctx, 0, NG_OFF, next_slot, next_scale_buf);
                } else {
                    stage_wb_step<Config, G_STEP>(ctx, bank, cur_slot);
                }
            } else {
                stage_wb_step<Config, G_STEP>(ctx, bank, cur_slot);
            }

            if constexpr (S > 0) {
                wait(signals::kTensorDone);
            } else if constexpr (DOUBLE_PART) {
                if (pending_te_last) {
                    wait(signals::kTensorDone);
                    if (pending_scatter) {
                        if (pending_sig == Signals::SCATTER_BASE) {
                            sync::waitAll<Signals::SCATTER_BASE, G::TILES>();
                        } else {
                            sync::waitAll<Signals::SCATTER_BASE1, G::TILES>();
                        }
                    }
                    const uint64_t prev_part = PART0_WORD + (pending_blk & 1U) * PART_STRIDE;
                    const unsigned prev_sig =
                        (pending_blk & 1U) ? Signals::SCATTER_BASE1 : Signals::SCATTER_BASE;
                    device::barrier::alignCmdInThisCore(ctx);
                    scatter_block_128c_issue<Config, OutRowWords>(ctx, rows, pending_blk, prev_part, output_sm_word,
                                                                  prev_sig);
                    pending_scatter = true;
                    pending_sig     = prev_sig;
                    pending_te_last = false;
                }
            }

            constexpr bool FIRST = (S == 0);
            constexpr bool LAST  = (S + 1 == STEPS);
            const uint64_t shape = TensorShape<G_STEP, 1, 1, BITS>::with_width(rows);
            if constexpr (STEPS == 1) {
                if (block > 0) {
                    wait(signals::kTensorDone);
                }
                constexpr TensorOperand SINGLE_OUT{0, TensorStrides<0, OutRowWords>::bits};
                const auto op = TE::encode<16, TensorInput::C64C, TensorOutput::C32x16, true>(
                    shape, {input_sm_word + G_OFF, IN_STRIDE}, {output_sm_word + block * 8, SINGLE_OUT.strides}, {},
                    false, bank);
                TE::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);
            } else {
                constexpr auto OUT = LAST ? TensorOutput::C16x16 : TensorOutput::C16x32;
                const auto op      = TE::encode<16, TensorInput::C64C, OUT, true>(
                    shape, {input_sm_word + G_OFF, IN_STRIDE}, PART, FIRST ? TensorOperand{} : PART, LAST, bank);
                TE::issue<true>(op.control, op.feature, op.layout, op.shape, op.residual, op.buffers);

                if constexpr (LAST) {
                    if constexpr (DOUBLE_PART) {
                        pending_te_last = true;
                        pending_blk     = block;
                    } else {
                        wait(signals::kTensorDone);
                        scatter_block_128c<Config, OutRowWords>(ctx, rows, block, output_sm_word);
                    }
                }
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
    }
    if constexpr (STEPS == 1) {
        wait(signals::kTensorDone);
        device::barrier::alignCmdInThisCore(ctx);
    } else if constexpr (DOUBLE_PART) {
        if (pending_te_last) {
            wait(signals::kTensorDone);
            if (pending_scatter) {
                if (pending_sig == Signals::SCATTER_BASE) {
                    sync::waitAll<Signals::SCATTER_BASE, G::TILES>();
                } else {
                    sync::waitAll<Signals::SCATTER_BASE1, G::TILES>();
                }
            }
            const uint64_t prev_part = PART0_WORD + (pending_blk & 1U) * PART_STRIDE;
            const unsigned prev_sig  = (pending_blk & 1U) ? Signals::SCATTER_BASE1 : Signals::SCATTER_BASE;
            device::barrier::alignCmdInThisCore(ctx);
            scatter_block_128c_issue<Config, OutRowWords>(ctx, rows, pending_blk, prev_part, output_sm_word, prev_sig);
            pending_scatter = true;
            pending_sig     = prev_sig;
            pending_te_last = false;
        }
        if (pending_scatter) {
            if (pending_sig == Signals::SCATTER_BASE) {
                sync::waitAll<Signals::SCATTER_BASE, G::TILES>();
            } else {
                sync::waitAll<Signals::SCATTER_BASE1, G::TILES>();
            }
            device::barrier::alignCmdInThisCore(ctx);
        }
    }
    return (slot_base + NBlocks * STEPS) % 3;
}

// Gate and Up live in 128C layout on each tile (4 words = 32C per half-block).
// Multiply, saturate, swap halves between tile pairs (128C -> 256C) into Sm::up, and pack to G32E8.
template<typename Config>
TK_DEVICE inline void pack_product(Context &ctx, unsigned rows) {
    using G                  = W4Geom<Config>;
    using Sm                 = typename Config::Sm;
    using VP                 = cmd::VectorCmd;
    constexpr unsigned BITS  = cmd::channel_bits_for_width(G::CAPACITY);
    const uint64_t gate_word = Sm::gate / G::SM_WORD;
    const uint64_t up_word   = Sm::up / G::SM_WORD;
    if (rows >= 4) {
        auto mul_slice = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const unsigned b   = rows * U / 4;
            const unsigned n   = rows * (U + 1) / 4 - b;
            const uint64_t g_u = gate_word + size_t(b) * G::HIDDEN_ROW_WORDS;
            const uint64_t u_u = up_word + size_t(b) * G::HIDDEN_ROW_WORDS;
            const uint64_t lin = cmd::linearLayout(n * G::HIDDEN_ROW_WORDS);
            VP::binary<U>(VP::Mul, g_u, u_u, g_u, lin, lin);
            VP::saturate<U>(g_u, lin, signals::kVectorReduceBase + U, true);
        };
        mul_slice(std::integral_constant<unsigned, 0>{});
        mul_slice(std::integral_constant<unsigned, 1>{});
        mul_slice(std::integral_constant<unsigned, 2>{});
        mul_slice(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();
    } else {
        const uint64_t linear = cmd::linearLayout(rows * G::HIDDEN_ROW_WORDS);
        VP::binary<0>(VP::Mul, gate_word, up_word, gate_word, linear, linear);
        VP::saturate<0>(gate_word, linear, Signals::PRODUCT_DONE);
        wait(Signals::PRODUCT_DONE);
    }
    device::barrier::alignCmdInThisCore(ctx);

    // After VP::Mul completes, Sm::up is dead and holds the full (rows, HIDDEN_ROW_WORDS) 256C staging area.
    // All rows * GATE_N_BLOCKS 8-word half-block pairs are contiguous in SM, so swap in two SM2SM commands.
    const unsigned tile           = ctx.tileId;
    constexpr unsigned TRANS_BITS = cmd::channel_bits_for_width(G::CAPACITY * G::GATE_N_BLOCKS);
    const uint64_t s_layout =
        cmd::VectorLayout<1, 1, 4, 8, 0, cmd::Consecutive::Channels, TRANS_BITS>::with_width(rows * G::GATE_N_BLOCKS);
    sm_copy(ctx, tile / 2, Signals::PACK_PAIR_BASE + (tile % 2), gate_word, up_word + (tile % 2) * 4, s_layout,
            s_layout);
    sm_copy(ctx, tile / 2 + 2, Signals::PACK_PAIR_BASE + (tile % 2), gate_word + 4, up_word + (tile % 2) * 4, s_layout,
            s_layout);
    wait(Signals::PACK_PAIR_BASE);
    wait(Signals::PACK_PAIR_BASE + 1);
    sync::command_barrier_4t(ctx);

    // Pack contiguous 256C FP16 (HIDDEN_ROW_WORDS) from Sm::up to G32E8 (PRODUCT_WORDS) in Sm::gate.
    // Sm::gate is exact size CAPACITY * HIDDEN_ROW_BYTES and completely dead after the transpose barrier.
    if (rows >= 4) {
        auto pack_slice = [&]<unsigned U>(std::integral_constant<unsigned, U>) {
            const unsigned b   = rows * U / 4;
            const unsigned n   = rows * (U + 1) / 4 - b;
            const uint64_t src = up_word + size_t(b) * G::HIDDEN_ROW_WORDS;
            const uint64_t dst = gate_word + size_t(b) * G::PRODUCT_WORDS;
            const uint64_t out_u =
                cmd::VectorLayout<1, 1, G::PRODUCT_WORDS, G::PRODUCT_WORDS, 0, cmd::Consecutive::Channels, BITS>::
                    with_width(n);
            const uint64_t in_u =
                cmd::VectorLayout<1, 1, G::HIDDEN_ROW_WORDS, G::HIDDEN_ROW_WORDS, 0, cmd::Consecutive::Channels, BITS>::
                    with_width(n);
            vector::issueSplit<U>(VP::Pack,
                                  VP::Packed | VP::Sync | (signals::kVectorReduceBase + U) | VP::addresses(src, dst),
                                  out_u, in_u, VP::buffers(src, dst));
        };
        pack_slice(std::integral_constant<unsigned, 0>{});
        pack_slice(std::integral_constant<unsigned, 1>{});
        pack_slice(std::integral_constant<unsigned, 2>{});
        pack_slice(std::integral_constant<unsigned, 3>{});
        sync::waitAll<signals::kVectorReduceBase, 4>();
    } else {
        const uint64_t out_layout =
            cmd::VectorLayout<1, 1, G::PRODUCT_WORDS, G::PRODUCT_WORDS, 0, cmd::Consecutive::Channels, BITS>::
                with_width(rows);
        const uint64_t in_layout =
            cmd::VectorLayout<1, 1, G::HIDDEN_ROW_WORDS, G::HIDDEN_ROW_WORDS, 0, cmd::Consecutive::Channels, BITS>::
                with_width(rows);
        vector::issueSplit<0>(VP::Pack, VP::Packed | VP::Sync | Signals::PACK_DONE | VP::addresses(up_word, gate_word),
                              out_layout, in_layout, VP::buffers(up_word, gate_word));
        wait(Signals::PACK_DONE);
    }
    device::barrier::alignCmdInThisCore(ctx);
}

template<typename Config>
TK_DEVICE inline unsigned compute_expert(Context &ctx, const ExpertWeights &weights, unsigned rows,
                                         uint64_t input_sm_word, uint64_t output_sm_word, unsigned slot_cursor = 0,
                                         bool gate_primed = false, unsigned gate_scale = 0,
                                         const ExpertWeights *next_weights = nullptr) {
    using G               = W4Geom<Config>;
    using Sm              = typename Config::Sm;
    const unsigned up_s   = 1U - gate_scale;
    const unsigned down_s = gate_scale;
    const unsigned next_s = 1U - gate_scale;

    // 1. Gate projection (ping-pong scale buffers: gate uses gate_scale, up loads into up_s concurrently).
    if (!gate_primed) {
        load_scales<Config, G::GATE_EXP_BYTES, G::GATE_SIG_BYTES>(ctx, weights.gate, gate_scale);
    }
    load_scales<Config, G::GATE_EXP_BYTES, G::GATE_SIG_BYTES>(ctx, weights.up, up_s);
    slot_cursor =
        project_w4<Config, G::GATE_K_GROUPS, G::GATE_K_GROUPS, G::GATE_N_BLOCKS, G::HIDDEN_ROW_WORDS,
                   G::GATE_K_GROUPS>(ctx, rows, weights.gate.mantissa, input_sm_word, Sm::gate / G::SM_WORD,
                                     slot_cursor, gate_scale, gate_primed, weights.up.mantissa, up_s, true);

    // 2. Overlap Gate NL activation and Down scale DMA (into down_s) with Up projection.
    load_scales<Config, G::DOWN_EXP_BYTES, G::DOWN_SIG_BYTES>(ctx, weights.down, down_s);
    nl::applyInPlace(Sm::gate / G::SM_WORD, rows * G::HIDDEN_ROW_BYTES / G::GM_LINE, signals::kNlActivateDone);

    // 3. Up projection (already primed by Gate's last step).
    slot_cursor =
        project_w4<Config, G::GATE_K_GROUPS, G::GATE_K_GROUPS, G::GATE_N_BLOCKS, G::HIDDEN_ROW_WORDS,
                   G::DOWN_K_GROUPS>(ctx, rows, weights.up.mantissa, input_sm_word, Sm::up / G::SM_WORD, slot_cursor,
                                     up_s, true, weights.down.mantissa, down_s, true);
    wait(signals::kNlActivateDone);

    // 4. Gate*Up + 128C->256C + BFP8 pack (packed product lands in Sm::gate).
    // Overlap next expert's Gate scales (into next_s) if another expert follows.
    if (next_weights != nullptr) {
        load_scales<Config, G::GATE_EXP_BYTES, G::GATE_SIG_BYTES>(ctx, next_weights->gate, next_s);
    }
    pack_product<Config>(ctx, rows);

    // 5. Down projection (already primed by Up's last step). Optionally prefetches next expert's Gate block 0.
    slot_cursor = project_w4<Config, G::DOWN_K_GROUPS, G::DOWN_K_PAD_GROUPS, G::DOWN_N_BLOCKS, G::OUTPUT_WORDS,
                             G::GATE_K_GROUPS>(ctx, rows, weights.down.mantissa, Sm::gate / G::SM_WORD,
                                               output_sm_word, slot_cursor, down_s, true,
                                               next_weights != nullptr ? next_weights->gate.mantissa : 0, next_s,
                                               next_weights != nullptr);
    sync::command_barrier_4t(ctx);
    return slot_cursor;
}

template<typename Config, unsigned Channels, unsigned ChunkRows = Config::Rows>
struct TileShard {
    using G                            = W4Geom<Config>;
    static constexpr unsigned PITCH    = Channels * sizeof(uint16_t);
    static constexpr unsigned FRAGMENT = PITCH / G::TILES;
    static constexpr unsigned CHUNKS   = ChunkRows * (G::HIDDEN / Channels);
    using Transfer                     = cmd::LocalDma<{.rows = CHUNKS, .row_bytes = FRAGMENT, .pitch_bytes = PITCH}>;
    static_assert(CHUNKS * FRAGMENT == ChunkRows * G::OUTPUT_BYTES);
};

template<typename Config, bool IsStore>
TK_DEVICE inline void transfer_128c(Context &ctx, unsigned sm_word, uint64_t gm_base, unsigned signal) {
    using G                       = W4Geom<Config>;
    constexpr unsigned PER_ROW    = G::HIDDEN / 128;
    constexpr unsigned FULL_ROWS  = (Config::Rows * PER_ROW <= 4096) ? Config::Rows : (4096 / PER_ROW);
    constexpr unsigned FULL_CH    = Config::Rows / FULL_ROWS;
    constexpr unsigned REM_ROWS   = Config::Rows % FULL_ROWS;
    using FullShard               = TileShard<Config, 128, FULL_ROWS>;
    const uint64_t tile_off       = uint64_t(ctx.tileId) * FullShard::FRAGMENT;
    const uint64_t gm_stride_rows = uint64_t(FULL_ROWS) * G::HIDDEN * sizeof(uint16_t);

    for (unsigned i = 0; i < FULL_CH; ++i) {
        const unsigned sm = sm_word + i * FULL_ROWS * G::OUTPUT_WORDS;
        const uint64_t gm = gm_base + uint64_t(i) * gm_stride_rows + tile_off;
        if constexpr (IsStore) {
            cmd::StoreCmd<typename FullShard::Transfer>::issue(ctx, sm, gm, signal);
        } else {
            cmd::LoadCmd<typename FullShard::Transfer>::issue(ctx, gm, sm, signal);
        }
        wait(signal);
    }
    if constexpr (REM_ROWS > 0) {
        using RemShard    = TileShard<Config, 128, REM_ROWS>;
        const unsigned sm = sm_word + FULL_CH * FULL_ROWS * G::OUTPUT_WORDS;
        const uint64_t gm = gm_base + uint64_t(FULL_CH) * gm_stride_rows + tile_off;
        if constexpr (IsStore) {
            cmd::StoreCmd<typename RemShard::Transfer>::issue(ctx, sm, gm, signal);
        } else {
            cmd::LoadCmd<typename RemShard::Transfer>::issue(ctx, gm, sm, signal);
        }
        wait(signal);
    }
}

} // namespace tiiny::moe::generic
