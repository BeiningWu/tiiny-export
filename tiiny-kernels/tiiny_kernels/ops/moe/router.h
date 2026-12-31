#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/kernel.h>
#include "hmir/Hmir.h"
#endif
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include "routing_layout.h"
#ifndef TIINY_HOST_MOCK
#include "topk.h"
#endif

namespace tiiny::moe::route {
using P = PrefillLayout;
using V = cmd::VectorCmd;
using cmd::Consecutive;
using cmd::TensorLayout;
using cmd::VectorLayout;
using sync::wait;

constexpr unsigned VP_DONE     = signals::kVectorReduceBase;
constexpr unsigned TOKEN_BYTES = 384 * sizeof(uint16_t);
constexpr unsigned SM_WORD     = P::W4::SM_WORD_BYTES;
constexpr unsigned CHANNELS    = P::W4::EXPERTS;
constexpr unsigned HALF_BYTES  = 32 * CHANNELS * sizeof(uint16_t);
constexpr unsigned ROW_BYTES   = CHANNELS * sizeof(uint16_t);
static_assert(P::STRIPE == 256 && CHANNELS == 256 && SM_WORD == 16);
static_assert(P::STRIPE * ROW_BYTES <= P::REDUCED_BYTES);
static_assert(P::STRIPE * ROW_BYTES == P::CORES * P::PROB_BYTES);

// VP and DMA count SM words. The SDK mask path takes bytes.
constexpr unsigned GROUP_WORDS = HALF_BYTES / SM_WORD;
constexpr unsigned BANK        = 2 * GROUP_WORDS;
constexpr unsigned RAW = 0, MATRIX = BANK, TEMP = 2 * BANK, SCALARS = 3 * BANK, THRESHOLD = SCALARS + 8;
constexpr mem::SmRange SCRATCH[] = {
    {RAW * SM_WORD, BANK * SM_WORD},
    {MATRIX * SM_WORD, BANK * SM_WORD},
    {TEMP * SM_WORD, BANK * SM_WORD},
    {SCALARS * SM_WORD, 128},
    {THRESHOLD * SM_WORD, 64 * 64},
};
static_assert(mem::isValidLayout(SCRATCH));

// One tile has two groups of 32 tokens. Each VP updates 64 experts in both groups.
constexpr uint64_t GROUP      = VectorLayout<1, 256, 4, 4>::bits;
constexpr uint64_t LANES      = VectorLayout<1, 1, 4>::bits;
constexpr uint64_t TWO_GROUPS = VectorLayout<1, 1, 8>::bits;
constexpr uint64_t SLICE      = VectorLayout<2, 64, 4, 4, GROUP_WORDS>::bits;
constexpr uint64_t BROADCAST  = VectorLayout<2, 64, 4, 0, 4>::bits;

template<unsigned Columns, bool ToLanes>
HDPL_KEYWORD_DEVICE inline void transpose(unsigned src, unsigned dst) {
    using Cmd = cmd::SmDmaCmd;
    static_assert(Columns == 32 || Columns == CHANNELS);
    constexpr unsigned WORDS = Columns / 8;
    constexpr auto TOKENS    = cmd::Layout<{
        .h      = 2,
        .w      = Columns / 32,
        .c      = 128,
        .first  = WORDS,
        .second = 32 * WORDS,
        .axis   = Consecutive::Width,
    }>::bits;
    constexpr auto LANES_OUT = TensorLayout<2, Columns / 32, 128, 128, 32 * WORDS>::bits;
    const auto control       = Cmd::addresses(src, dst) | Cmd::Local | Cmd::Fp16Layout | signals::kTransposeDone;
    // Transpose encodes the output layout in rs2 and the input layout in rs3.
    dma::issueTranspose(Cmd::Transpose, control, ToLanes ? LANES_OUT : TOKENS, ToLanes ? TOKENS : LANES_OUT,
                        0, 0, 0, Cmd::buffers(src, dst));
    wait(signals::kTransposeDone);
}

HDPL_KEYWORD_DEVICE inline void gate(Context &ctx, uint64_t gm, uint64_t output, uint64_t table) {
    // Load one aligned block per token and store only lane 0 after transposition.
    using Shard = cmd::LocalDma<{
        .rows              = 32,
        .row_bytes         = 64,
        .pitch_bytes       = TOKEN_BYTES,
        .planes            = 2,
        .plane_pitch_bytes = 128 * TOKEN_BYTES,
    }>;
    cmd::LoadCmd<Shard>::issue(ctx, gm + ROW_BYTES + ctx.tileId * 32 * TOKEN_BYTES, RAW, signals::kInputLoadDone);
    wait(signals::kInputLoadDone);
    transpose<32, true>(RAW, MATRIX);
    nl::loadTable(ctx, table);
    wait(signals::kNlTableDone);
    nl::applyInPlace(MATRIX, 64, signals::kNlActivateDone);
    wait(signals::kNlActivateDone);
    using Gate = cmd::LocalDma<{.row_bytes = 128}, {.rows = 2, .row_bytes = 64, .pitch_bytes = 2048}>;
    cmd::StoreCmd<Gate>::issue(ctx, MATRIX, output + ctx.tileId * 128, signals::kStoreDone);
    wait(signals::kStoreDone);
}

template<unsigned VP, uint64_t Op>
HDPL_KEYWORD_DEVICE inline void reduce(unsigned source) {
    const unsigned src = source + VP * HALF_BYTES / SM_WORD, dst = SCALARS + VP * 4;
    const auto ctrl = V::addresses(src, dst) | V::Sync | (VP_DONE + VP);
    if constexpr (Op == V::Maximum) {
        vector::issueSplit<VP>(V::Maximum, ctrl | V::Input, GROUP, V::buffers(src, dst), 0);
    } else {
        vector::issueSplit<VP>(V::Sum, ctrl | V::FP16, LANES, GROUP, V::buffers(src, dst));
    }
}

template<uint64_t Op>
HDPL_KEYWORD_DEVICE inline void reduce_rows(unsigned src) {
    static_assert(Op == V::Maximum || Op == V::Sum);
    reduce<0, Op>(src);
    reduce<1, Op>(src);
    sync::waitAll<VP_DONE, 2>();
}

template<unsigned... VP>
HDPL_KEYWORD_DEVICE inline void transform(uint64_t op, unsigned src, unsigned dst) {
    (V::binary<VP>(op, src + VP * (GROUP_WORDS / 4), SCALARS, dst + VP * (GROUP_WORDS / 4), SLICE, BROADCAST), ...);
    (V::saturate<VP>(dst + VP * (GROUP_WORDS / 4), SLICE, VP_DONE + VP), ...);
    sync::waitAll<VP_DONE, 4>();
}

template<bool LocalMask = false>
HDPL_KEYWORD_DEVICE inline void softmax(Context &ctx, uint64_t logits, uint64_t exp_lut) {
    if constexpr (LocalMask) {
        // Keep the two groups that this tile normalizes, 128 tokens apart.
        using Gather = cmd::LocalDma<{
            .rows              = 32,
            .row_bytes         = ROW_BYTES,
            .pitch_bytes       = TOKEN_BYTES,
            .planes            = 2,
            .plane_pitch_bytes = 128 * TOKEN_BYTES,
        }>;
        cmd::LoadCmd<Gather>::issue(ctx, logits + ctx.tileId * 32 * TOKEN_BYTES, RAW, signals::kInputLoadDone);
    } else {
        // The SDK mask primitive owns tokens tileId, tileId+4, ... on each tile.
        using Gather = cmd::LocalDma<{.rows = 64, .row_bytes = ROW_BYTES, .pitch_bytes = 4 * TOKEN_BYTES}>;
        cmd::LoadCmd<Gather>::issue(ctx, logits + ctx.tileId * TOKEN_BYTES, RAW, signals::kInputLoadDone);
    }
    wait(signals::kInputLoadDone);
    transpose<256, true>(RAW, MATRIX);
    reduce_rows<V::Maximum>(MATRIX);
    transform<0, 1, 2, 3>(V::Sub, MATRIX, TEMP);
    nl::loadTable(ctx, exp_lut);
    wait(signals::kNlTableDone);
    nl::applyInPlace(TEMP, BANK * SM_WORD / 64, signals::kNlActivateDone);
    wait(signals::kNlActivateDone);
    reduce_rows<V::Sum>(TEMP);
    vector::issueSplit<0>(V::Reciprocal, V::FP16 | V::addresses(SCALARS, SCALARS),
                          TWO_GROUPS, TWO_GROUPS, V::buffers(SCALARS, SCALARS));
    V::saturate<0>(SCALARS, TWO_GROUPS, VP_DONE);
    wait(VP_DONE);
    transform<0, 1, 2, 3>(V::Mul, TEMP, MATRIX);
    transpose<256, false>(MATRIX, RAW);
}

HDPL_KEYWORD_DEVICE inline void normalize(Context &ctx, uint64_t dst) {
    transpose<256, true>(TEMP, MATRIX);
    reduce_rows<V::Sum>(MATRIX);
    V::saturate<0>(SCALARS, LANES, VP_DONE);
    V::saturate<1>(SCALARS + 4, LANES, VP_DONE + 1);
    sync::waitAll<VP_DONE, 2>();
    // Keep the final single-round FP16 division.
    transform<0, 1, 2, 3>(V::Div, MATRIX, RAW);
    // One tile owns the same 32 lanes in both 128W groups of every expert.
    using Store       = cmd::GmRows<{.rows = 2 * CHANNELS, .row_bytes = 64, .pitch_bytes = 256}>;
    constexpr auto SM = cmd::Layout<{
        .h            = CHANNELS,
        .w            = 2,
        .c            = 4,
        .first        = GROUP_WORDS,
        .second       = 64 / SM_WORD,
        .axis         = Consecutive::Channels,
        .channel_bits = 12,
        .height_bits  = 8,
    }>::bits;
    static_assert(Store::Bytes == BANK * SM_WORD);
    dma::storeLocal(ctx, RAW, dst + ctx.tileId * 64, SM, Store::Gm, signals::kStoreDone, Store::Extent);
    wait(signals::kStoreDone);
}

#ifndef TIINY_HOST_MOCK
using Top                     = RouteTopK<cmd::TopKOutput::Values>;
constexpr unsigned KEEP       = P::TOP_K;
constexpr unsigned TOKEN_ROWS = P::STRIPE / P::W4::TILES;
constexpr unsigned LINE       = Top::OUTPUT_WORDS * SM_WORD;
static_assert(Top::INPUT_WORDS * SM_WORD == ROW_BYTES);
static_assert(TOKEN_ROWS * LINE == SCRATCH[4].size);
static_assert(KEEP <= vec::lanes);

// Each row owns one line, so the VP can run ahead of RVV selection.
HDPL_KEYWORD_DEVICE inline void thresholds(Context &ctx) {
    for (unsigned row = 0; row < TOKEN_ROWS; ++row) {
        const cmd::SmWord src{RAW + row * Top::INPUT_WORDS};
        const cmd::SmWord dst{THRESHOLD + row * Top::OUTPUT_WORDS};
        topk_row<cmd::TopKOutput::Values>(src, dst);
    }
    device::barrier::rvWaitForAllCmd(ctx);
}

TK_DEVICE_INLINE unsigned hits(vbool2_t mask) {
    unsigned n;
    const auto vl = __riscv_vsetvl_e16m8(CHANNELS);
    asm volatile("vpopc.m %0, %1" : "=r"(n) : "vr"(mask), "r"(vl));
    return n;
}

HDPL_KEYWORD_DEVICE __attribute__((noinline)) inline void mask_row(Context &ctx, unsigned row) {
    const auto addr         = THRESHOLD * SM_WORD + row * LINE;
    const auto threshold    = tiiny::bit_cast<float16_t>(vec::lane_bits(vec::read(addr), KEEP - 1));
    const auto *src         = reinterpret_cast<const float16_t *>(RAW * SM_WORD + row * ROW_BYTES);
    const auto values       = __riscv_vle16_v_f16m8(src, CHANNELS);
    const unsigned selected = hits(__riscv_vmfge(values, threshold, CHANNELS));
    if (selected < KEEP) {
        ctx.unsupported("Fewer than eight valid experts");
        return;
    }
    auto drop = __riscv_vmflt(values, threshold, CHANNELS);
    if (selected > KEEP) {
        const unsigned above = hits(__riscv_vmfgt(values, threshold, CHANNELS));
        if (above >= KEEP) {
            ctx.unsupported("Invalid expert threshold");
            return;
        }
        // Keep exactly KEEP - above tied experts, in ascending ID order.
        const auto tied   = __riscv_vmfeq(values, threshold, CHANNELS);
        const auto excess = vec::after_first(tied, __riscv_vid_v_u16m8(CHANNELS), KEEP - above, CHANNELS);
        drop              = __riscv_vmor(drop, excess, CHANNELS);
    }
    auto *dst        = reinterpret_cast<uint16_t *>(TEMP * SM_WORD + row * ROW_BYTES);
    const auto probs = __riscv_vreinterpret_v_f16m8_u16m8(values);
    __riscv_vse16_v_u16m8(dst, __riscv_vmerge(probs, uint16_t{0}, drop, CHANNELS), CHANNELS);
}

#endif

HDPL_KEYWORD_DEVICE inline void mask(Context &ctx, uint64_t scratch) {
    device::barrier::rvWaitForAllCmd(ctx);
    primitive_hmir_moe_topk_mask(ctx, scratch, RAW * SM_WORD, THRESHOLD * SM_WORD, TEMP * SM_WORD, CHANNELS, P::TOP_K, P::STRIPE);
    // Top-K writes token-major rows through all four tiles. Wait before reading two contiguous groups of 32.
    device::barrier::rvWaitForAllCmd(ctx);
    device::barrier::alignCmdInThisCore(ctx);
    using Shard = cmd::LocalDma<{
        .rows              = 32,
        .row_bytes         = ROW_BYTES,
        .pitch_bytes       = ROW_BYTES,
        .planes            = 2,
        .plane_pitch_bytes = 128 * ROW_BYTES,
    }>;
    cmd::LoadCmd<Shard>::issue(ctx, scratch + ctx.tileId * HALF_BYTES, TEMP, signals::kInputLoadDone);
    wait(signals::kInputLoadDone);
}

} // namespace tiiny::moe::route

namespace tiiny::moe {
// Keep direct primitive callers compatible. The generated entry passes its
// policy explicitly, with no translation-unit-wide scheduling switches.
#if TK_MOE_GROUPED
constexpr bool DEFAULT_GROUPED = true;
#else
constexpr bool DEFAULT_GROUPED = false;
#endif

// Collective on one core. The caller joins both producers before dispatch.
template<bool Grouped = DEFAULT_GROUPED>
TK_DEVICE inline void route_stripe(Context &ctx, uint64_t work, uint64_t logits, uint64_t exp_lut, uint64_t sigmoid_lut) {
#ifndef TIINY_HOST_MOCK
    if constexpr (Grouped) {
        // Each tile owns its 64 tokens until the final probability store. Join
        // all four RVs at each VP/RVV handoff, including the last mask write.
        if (ctx.hartId % PrefillLayout::RVS == 0) {
            route::gate(ctx, logits, work + PrefillLayout::SHARED_GATE_OFFSET, sigmoid_lut);
            route::softmax<true>(ctx, logits, exp_lut);
            route::thresholds(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        const unsigned rv = ctx.hartId % PrefillLayout::RVS;
        for (unsigned row = rv; row < route::TOKEN_ROWS; row += PrefillLayout::RVS) {
            route::mask_row(ctx, row);
        }
        device::barrier::rvWaitForRvvDone(ctx);
        device::barrierForRVsInThisTile(ctx);
        if (!rv) {
            route::normalize(ctx, work + PrefillLayout::PROB_OFFSET);
            device::barrier::rvWaitForAllCmd(ctx);
        }
        device::barrierForRVsInThisTile(ctx);
        return;
    }
#else
    static_assert(!Grouped);
#endif
    if (ctx.hartId % PrefillLayout::RVS == 0) {
        route::gate(ctx, logits, work + PrefillLayout::SHARED_GATE_OFFSET, sigmoid_lut);
        route::softmax(ctx, logits, exp_lut);
        // The temporary token-major mask retires before the experts reuse this prefix for reduction.
        route::mask(ctx, work);
        route::normalize(ctx, work + PrefillLayout::PROB_OFFSET);
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}
} // namespace tiiny::moe
