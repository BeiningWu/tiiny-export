#pragma once
// Shared pure-C++ D=256 Q384xKV1024 first & steady block implementations for solo / left / right roles.
// Define Q384_ROLE (solo, left, or right) before including this header.
#include <tiiny/xh2/core/device.h>

#include "layout.h"

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/exchange.h>
#include <tiiny/xh2/mem/hmfp8.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/transpose.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

#include "../../q384/declarations.h"
#include "../../q384/online_softmax.h"
#include "../../q384/row_max.h"
#include "../../q384/score_dma.h"
#include "../../q384/score_mask.h"
#include "../../q384/tile_sync.h"
#include "../../tiled/packing.h"

#include "product.h"
#include "transfer.h"

namespace d256 {
using tiiny::sync::wait;
static_assert(online_softmax::PreviousWeight == sm::SoftmaxTempBegin);
static_assert(online_softmax::Sum + 0x600 == sm::SoftmaxTempEnd);

// Deferred-norm softmax helpers (exact same math & layouts as q384/schedule.h)
namespace softmax {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;
constexpr uint64_t SingleStripe    = VectorLayout<1, 1024, 4, 4, 0>::bits;
constexpr uint64_t SingleBroadcast = VectorLayout<1, 1024, 4, 0, 0>::bits;

template<unsigned VP>
TK_DEVICE_INLINE void shiftToExpBuf(unsigned s, uint64_t rows, unsigned signal) {
    const uint64_t src = s * 4096ULL;
    const uint64_t dst = sm::ScoreBase + src;
    VectorCmd::binary<VP>(VectorCmd::Sub, src, rows + s * 4ULL, dst, SingleStripe, SingleBroadcast, VectorCmd::FP16,
                          VectorCmd::Sync | signal);
}

TK_DEVICE_INLINE void nlExpToZero(unsigned start, uint64_t signal) {
    const uint64_t out = start * 4096ULL, in = sm::ScoreBase + out;
    tiiny::nl::apply_grouped(in, out, 1024, signal);
}

template<unsigned VP, bool Last>
TK_DEVICE_INLINE void vpSum(unsigned row, uint64_t srcBase, uint64_t dstBase) {
    const uint64_t src = srcBase + row * 4096ULL, dst = dstBase + row * 4ULL;
    uint64_t control = VectorCmd::FP16;
    if constexpr (Last) {
        control |= VectorCmd::Sync | (211 + VP);
    }
    control |= VectorCmd::addresses(src, dst);
    tiiny::vector::issue<VP>(VectorCmd::Sum, control, VectorLayout<1, 1, 4>::bits, VectorLayout<1, 1024, 4, 4>::bits,
                             VectorCmd::buffers(src, dst));
}

template<bool Pong>
TK_DEVICE_INLINE void shiftExpTransposeDeferred() {
    using W = online_softmax::Window<Pong>;
    using namespace online_softmax;
    tiiny::nl::apply(Scratch, Scale, 12, 210);
    shiftToExpBuf<1>(1, W::NewMax, 216);
    shiftToExpBuf<2>(2, W::NewMax, 217);
    shiftToExpBuf<3>(3, W::NewMax, 218);
    wait(210);
    binary<0>(Mul, W::OldSum, Scale, Scratch);
    saturate<0>(Scratch, 210);
    wait(210);
    shiftToExpBuf<0>(0, W::NewMax, 215);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, W::NewMax, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, W::NewMax, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, W::NewMax, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, W::NewMax, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, W::NewMax, 227);
    wait(220);
    nlExpToZero(5, 255);
    shiftToExpBuf<1>(9, W::NewMax, 228);
    wait(221);
    nlExpToZero(6, 256);
    shiftToExpBuf<2>(10, W::NewMax, 229);
    wait(222);
    nlExpToZero(7, 257);
    shiftToExpBuf<3>(11, W::NewMax, 230);

    wait(227);
    nlExpToZero(8, 258);
    wait(228);
    nlExpToZero(9, 259);
    wait(229);
    nlExpToZero(10, 260);
    wait(230);
    nlExpToZero(11, 261);

    wait(250);
    wait(251);
    pv::transpose<0>();
    vpSum<0, false>(0, 0, Sum);
    vpSum<1, false>(1, 0, Sum);
    wait(252);
    wait(253);
    pv::transpose<1>();
    vpSum<2, false>(2, 0, Sum);
    vpSum<3, false>(3, 0, Sum);

    wait(254);
    vpSum<0, false>(4, 0, Sum);
    wait(255);
    vpSum<1, false>(5, 0, Sum);
    wait(256);
    vpSum<2, false>(6, 0, Sum);
    wait(257);
    vpSum<3, false>(7, 0, Sum);

    wait(258);
    vpSum<0, true>(8, 0, Sum);
    wait(259);
    vpSum<1, true>(9, 0, Sum);
    wait(260);
    vpSum<2, true>(10, 0, Sum);
    wait(261);
    vpSum<3, true>(11, 0, Sum);
}

template<bool Pong>
TK_DEVICE_INLINE void normalizeScalarsOnly() {
    using W = online_softmax::Window<Pong>;
    using namespace online_softmax;
    constexpr uint64_t InvSum = PreviousWeight + 48ULL;
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(W::NewSum, InvSum), Rows, Rows,
                                 buffers(W::NewSum, InvSum));
    saturate<0>(InvSum, 216);
    wait(216);
    binary<0>(Mul, W::OldSum, InvSum, PreviousWeight);
    saturate<0>(PreviousWeight, 217);
    wait(217);
    binary<0>(Mul, PreviousWeight, Scale, PreviousWeight);
    saturate<0>(PreviousWeight, 218);
    wait(218);
}

// First-block row_max directly into Max = StateBase.
template<unsigned VP, bool Last>
TK_DEVICE_INLINE void firstMaxRows(int64_t group) {
    const uint64_t src = uint64_t(group) * 4096ULL + VP * 12288ULL;
    const uint64_t dst = q384_layout::StateBase + uint64_t(group) * 4ULL + VP * 12ULL;
    uint64_t control   = VectorCmd::Input | (Last ? VectorCmd::Sync | (210 + VP) : 0);
    control |= VectorCmd::addresses(src, dst);
    tiiny::vector::issueSplit<VP>(VectorCmd::Maximum, control, VectorLayout<1, 1024, 4, 4>::bits,
                                  VectorCmd::buffers(src, dst), 0);
}

TK_DEVICE_INLINE void firstBlockSoftmax(Context &ctx) {
    using namespace online_softmax;
    constexpr uint64_t Max   = q384_layout::StateBase;
    constexpr uint64_t Total = q384_layout::StateBase + 0x600;
    // 1. Row max directly into StateBase.
    firstMaxRows<0, false>(0);
    firstMaxRows<1, false>(0);
    firstMaxRows<2, false>(0);
    firstMaxRows<3, false>(0);
    firstMaxRows<0, false>(1);
    firstMaxRows<1, false>(1);
    firstMaxRows<2, false>(1);
    firstMaxRows<3, false>(1);
    firstMaxRows<0, true>(2);
    firstMaxRows<1, true>(2);
    firstMaxRows<2, true>(2);
    firstMaxRows<3, true>(2);
    wait(210);
    wait(211);
    wait(212);
    wait(213);

    // 2. Load exp LUT on first window (left or solo); right reuses LUT0.
    if constexpr (!q384_layout::Second) {
        tiiny::nl::loadTable(ctx);
        wait(210);
    }

    // 3. Shift to 0x0c000 + NL exp to 0x00000 + row sum into Total.
    shiftToExpBuf<0>(0, Max, 215);
    shiftToExpBuf<1>(1, Max, 216);
    shiftToExpBuf<2>(2, Max, 217);
    shiftToExpBuf<3>(3, Max, 218);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, Max, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, Max, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, Max, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, Max, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, Max, 227);
    wait(220);
    nlExpToZero(5, 255);
    shiftToExpBuf<1>(9, Max, 228);
    wait(221);
    nlExpToZero(6, 256);
    shiftToExpBuf<2>(10, Max, 229);
    wait(222);
    nlExpToZero(7, 257);
    shiftToExpBuf<3>(11, Max, 230);

    wait(227);
    nlExpToZero(8, 258);
    wait(228);
    nlExpToZero(9, 259);
    wait(229);
    nlExpToZero(10, 260);
    wait(230);
    nlExpToZero(11, 261);

    wait(250);
    vpSum<0, false>(0, 0, Total);
    wait(251);
    vpSum<1, false>(1, 0, Total);
    wait(252);
    vpSum<2, false>(2, 0, Total);
    wait(253);
    vpSum<3, false>(3, 0, Total);

    wait(254);
    vpSum<0, false>(4, 0, Total);
    wait(255);
    vpSum<1, false>(5, 0, Total);
    wait(256);
    vpSum<2, false>(6, 0, Total);
    wait(257);
    vpSum<3, false>(7, 0, Total);

    wait(258);
    vpSum<0, true>(8, 0, Total);
    wait(259);
    vpSum<1, true>(9, 0, Total);
    wait(260);
    vpSum<2, true>(10, 0, Total);
    wait(261);
    vpSum<3, true>(11, 0, Total);
    wait(211);
    wait(212);
    wait(213);
    wait(214);

    // 4. Reciprocal(Total) -> Scratch, then normalize exp(S-Max) in-place at 0x00000..0x0c000.
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(Total, Scratch), Rows, Rows,
                                 buffers(Total, Scratch));
    saturate<0>(Scratch, 216);
    wait(216);
    binary<0, true>(Mul, 0 * 12288ULL, Scratch + 0 * 12ULL, 0 * 12288ULL, FP16, VectorCmd::Sync | 219);
    binary<1, true>(Mul, 1 * 12288ULL, Scratch + 1 * 12ULL, 1 * 12288ULL, FP16, VectorCmd::Sync | 220);
    binary<2, true>(Mul, 2 * 12288ULL, Scratch + 2 * 12ULL, 2 * 12288ULL, FP16, VectorCmd::Sync | 221);
    binary<3, true>(Mul, 3 * 12288ULL, Scratch + 3 * 12ULL, 3 * 12288ULL, FP16, VectorCmd::Sync | 222);
    wait(219);
    wait(220);
    wait(221);
    wait(222);

    pv::transpose<0>();
    pv::transpose<1>();
}
} // namespace softmax

// Pipelined D=256 QK loop (double-buffered K staging in KStage0/KStage1)
template<unsigned Tile, bool Stream, unsigned Idx>
TK_DEVICE_INLINE void qkStep256(Context &ctx) {
    static_assert(Idx >= 1 && Idx < 16);
    constexpr unsigned bank        = Idx & 1;
    constexpr uint64_t curScratch  = bank ? sm::KStage1 : sm::KStage0;
    constexpr unsigned curSigA     = bank ? 53 : 57;
    constexpr unsigned curSigB     = bank ? 54 : 58;
    constexpr uint64_t nextScratch = bank ? sm::KStage0 : sm::KStage1;
    constexpr unsigned nextSigA    = bank ? 57 : 53;
    constexpr unsigned nextSigB    = bank ? 58 : 54;
    constexpr unsigned head        = Idx / 4;
    constexpr unsigned sub         = Idx % 4;
    constexpr uint64_t query       = q384_layout::QueryBase + head * sm::HeadQueryUnits;
    constexpr uint64_t score       = sm::ScoreBase + head * 12288ULL + sub * 8ULL;

    // Wait for current step's K staging, immediately kick off next step's staging into opposite buffer.
    wait(curSigA);
    wait(curSigB);
    if constexpr (Idx < 15) {
        stageKeyStep256<Idx + 1, nextScratch, nextSigA, nextSigB>(ctx);
    }
    loadKeyAllLanes256<Tile, bank, curScratch>(ctx);
    wait(7);
    queryKey256<bank>(ctx, query, score);
    if constexpr (Stream) {
        if constexpr (Idx == 4) {
            score_dma::streamed<Tile, 0>();
        }
        if constexpr (Idx == 8) {
            score_dma::streamed<Tile, 1>();
        }
        if constexpr (Idx == 12) {
            score_dma::streamed<Tile, 2>();
        }
    }
}

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void runAllQK256(Context &ctx, bool hasPreloadedK) {
    if (!hasPreloadedK) {
        prepareQuery256<Tile>(ctx);
    }
    stageKeyStep256<1, sm::KStage1, 53, 54>(ctx);
    queryKey256<0>(ctx, q384_layout::QueryBase, sm::ScoreBase);
    qkStep256<Tile, Stream, 1>(ctx);
    qkStep256<Tile, Stream, 2>(ctx);
    qkStep256<Tile, Stream, 3>(ctx);
    qkStep256<Tile, Stream, 4>(ctx);
    qkStep256<Tile, Stream, 5>(ctx);
    qkStep256<Tile, Stream, 6>(ctx);
    qkStep256<Tile, Stream, 7>(ctx);
    qkStep256<Tile, Stream, 8>(ctx);
    qkStep256<Tile, Stream, 9>(ctx);
    qkStep256<Tile, Stream, 10>(ctx);
    qkStep256<Tile, Stream, 11>(ctx);
    qkStep256<Tile, Stream, 12>(ctx);
    qkStep256<Tile, Stream, 13>(ctx);
    qkStep256<Tile, Stream, 14>(ctx);
    qkStep256<Tile, Stream, 15>(ctx);
    wait(7);
}

// P pack + exchange with optional overlapped K prefetch
template<unsigned Stripe>
TK_DEVICE_INLINE void packProb() {
    constexpr unsigned ready = Stripe == 0 ? 223 : 241 + (Stripe - 1) * 34;
    wait(ready);
    pv::pack<Stripe>();
    wait(ready + 16);
    wait(ready + 17);
    if constexpr (Stripe < 4) {
        pv::transpose<Stripe + 2>();
    }
}

template<unsigned Tile, unsigned Stripe>
TK_DEVICE_INLINE void exchangeProb(Context &ctx, bool prefetchK) {
    pv::exchange<Stripe, Tile>(ctx);
    if constexpr (Stripe == 0) {
        if (prefetchK) {
            for (int64_t h = 2; h < 4; ++h) {
                wait(210);
                alignCore(ctx);
                if constexpr (Tile == 0) {
                    loadKeyHead256<BlockSlots::memspace(BlockSlots::NextKey)>(ctx, h);
                }
            }
        }
    }
    constexpr unsigned first = pv::arrival_base(Stripe);
    tile_sync::Exchange<{.tile = Tile, .first = first}>::run(ctx);
    if constexpr (Stripe < 4) {
        packProb<Stripe + 2>();
    }
    if constexpr (Stripe < 5) {
        alignCore(ctx);
    }
}

template<unsigned Tile>
TK_DEVICE_INLINE void packAndExchangeAllProb(Context &ctx, bool prefetchK) {
    packProb<0>();
    if (prefetchK) {
        wait(210);
    }
    alignCore(ctx);
    if (prefetchK && Tile == 0) {
        loadKeyHead256<BlockSlots::memspace(BlockSlots::NextKey)>(ctx, 1);
    }
    packProb<1>();
    alignCore(ctx);
    exchangeProb<Tile, 0>(ctx, prefetchK);
    exchangeProb<Tile, 1>(ctx, prefetchK);
    exchangeProb<Tile, 2>(ctx, prefetchK);
    exchangeProb<Tile, 3>(ctx, prefetchK);
    exchangeProb<Tile, 4>(ctx, prefetchK);
    exchangeProb<Tile, 5>(ctx, prefetchK);
    if (prefetchK) {
        wait(210);
    }
    alignCore(ctx);
}

// Score finalize + V transpose + row_max
template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void finishScoresAndMax(Context &ctx, bool isFirst) {
    if constexpr (Stream) {
        score_dma::streamed<Tile, 3>();
        if constexpr (!q384_layout::Second) {
            wait(210); // loadValue256 complete
            alignCore(ctx);
            transposeValue256<Tile>();
            tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
        }
        wait(235);
        wait(236);
        wait(237);
        wait(238);
        row_max::roundRobin<0, 231>();
        row_max::roundRobin<1, 231>();
        row_max::roundRobin<2, 231>();
        row_max::roundRobin<3, 231>();
        row_max::roundRobin<4, 231>();
        row_max::roundRobin<5, 231>();
        row_max::roundRobin<6, 231>();
        row_max::roundRobin<7, 231>();
        row_max::roundRobin<8, 231>();
        row_max::roundRobin<9, 231>();
        row_max::roundRobin<10, 231>();
        row_max::roundRobin<11, 231>();
        alignCore(ctx);
        tile_sync::Exchange<{.tile = Tile, .first = 210, .deferred = true, .ready = 235}>::run(ctx);
        wait(231);
        wait(232);
        wait(233);
        wait(234);
    } else {
        if constexpr (!q384_layout::Second) {
            wait(210); // loadValue256 complete
        }
        alignCore(ctx);
        if constexpr (!q384_layout::Second) {
            transposeValue256<Tile>();
        }
        if constexpr (Tile == 0) {
            loadMask256(ctx);
        }
        if constexpr (!q384_layout::Second) {
            tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
        }
        wait(226);
        score_mask::Stripe<0>::addMask();
        score_mask::Stripe<1>::addMask();
        score_mask::Stripe<2>::addMask();
        score_mask::Stripe<3>::addMask();
        score_mask::Stripe<0>::convert<227>();
        score_mask::Stripe<1>::convert<227>();
        score_mask::Stripe<2>::convert<227>();
        score_mask::Stripe<3>::convert<227>();
        wait(227);
        wait(228);
        wait(229);
        wait(230);
        score_mask::Stripe<0>::addMask();
        score_mask::Stripe<1>::addMask();
        score_mask::Stripe<2>::addMask();
        score_mask::Stripe<3>::addMask();
        score_mask::Stripe<0>::convert<231>();
        score_mask::Stripe<1>::convert<231>();
        score_mask::Stripe<2>::convert<231>();
        score_mask::Stripe<3>::convert<231>();
        wait(231);
        wait(232);
        wait(233);
        wait(234);
        alignCore(ctx);
        score_dma::round<Tile, 0, 12, 210>();
        tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
        if (!isFirst) {
            row_max::roundRobin<0>();
            row_max::roundRobin<1>();
            row_max::roundRobin<2>();
            row_max::roundRobin<3>();
            row_max::roundRobin<4>();
            row_max::roundRobin<5>();
            row_max::roundRobin<6>();
            row_max::roundRobin<7>();
            row_max::roundRobin<8>();
            row_max::roundRobin<9>();
            row_max::roundRobin<10>();
            row_max::roundRobin<11>();
            wait(210);
            wait(211);
            wait(212);
            wait(213);
        }
    }
}

// First block PV (writes normalized O_0 directly to ResultBase in 128C)
template<unsigned Tile>
TK_DEVICE_INLINE void runFirstPV(Context &ctx) {
    constexpr bool Stage = !q384_layout::Second;
    PersistentVTransfer256<0, Tile, Stage>::issue(ctx);
    PersistentVTransfer256<0, Tile, Stage>::finish();
    multiplyValue256<0, q384_layout::ResultBase>(ctx);

    PersistentVTransfer256<1, Tile, Stage>::issue(ctx);
    PersistentVTransfer256<1, Tile, Stage>::finish();
    wait(7);
    multiplyValue256<1, q384_layout::ResultBase>(ctx);

    PersistentVTransfer256<2, Tile, Stage>::issue(ctx);
    PersistentVTransfer256<2, Tile, Stage>::finish();
    wait(7);
    multiplyValue256<2, q384_layout::ResultBase>(ctx);

    PersistentVTransfer256<3, Tile, Stage>::issue(ctx);
    PersistentVTransfer256<3, Tile, Stage>::finish();
    wait(7);
    multiplyValue256<3, q384_layout::ResultBase>(ctx);
    wait(7);
}

// Steady block PV + deferred-norm + permanently-transposed Output + optional WB0 preload
template<unsigned Tile>
TK_DEVICE_INLINE void runSteadyPV(Context &ctx) {
    constexpr bool Stage    = !q384_layout::Second;
    const uint64_t flags    = ctx.variableMemSpaces[BlockSlots::Flags];
    const bool preloadNextK = (flags & 2ULL) != 0;
    const bool enterT       = (flags & 4ULL) != 0;
    const bool exitT        = (flags & 8ULL) != 0;

    state::broadcastVec96<210, Tile>(ctx);
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
    state::rescaleOutputAsync(enterT);

    PersistentVTransfer256<0, Tile, Stage>::issue(ctx);
    PersistentVTransfer256<0, Tile, Stage>::finish();
    multiplyValue256<0, sm::DeltaO>(ctx);

    PersistentVTransfer256<1, Tile, Stage>::issue(ctx);
    PersistentVTransfer256<1, Tile, Stage>::finish();
    wait(7);
    multiplyValue256<1, sm::DeltaO>(ctx);
    state::startTransposeDelta<0>();

    PersistentVTransfer256<2, Tile, Stage>::issue(ctx);
    state::finishFuseHeadAsync<0>(exitT);
    PersistentVTransfer256<2, Tile, Stage>::finish();
    wait(7);
    multiplyValue256<2, sm::DeltaO>(ctx);
    state::startTransposeDelta<1>();

    PersistentVTransfer256<3, Tile, Stage>::issue(ctx);
    state::finishFuseHeadAsync<1>(exitT);
    PersistentVTransfer256<3, Tile, Stage>::finish();
    wait(7);
    if (preloadNextK) {
        alignCore(ctx);
    }
    multiplyValue256<3, sm::DeltaO>(ctx);
    state::startTransposeDelta<2>();
    state::finishFuseHeadAsync<2>(exitT);
    if (preloadNextK) {
        if (!exitT) {
            wait(214);
        }
        prepareQuery256<Tile>(ctx);
    }
    wait(7);

    state::startTransposeDelta<3>();
    state::finishFuseHeadAsync<3>(exitT);
    if (exitT) {
        wait(224);
        wait(225);
        wait(226);
        wait(227);
    } else {
        if (!preloadNextK) {
            wait(214);
        }
        wait(215);
        wait(216);
        wait(217);
    }
}

// Tile-specialized block entry templates
template<unsigned Tile>
TK_DEVICE_INLINE void runFirstTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const bool prefetchK = (ctx.variableMemSpaces[BlockSlots::Flags] & 16ULL) != 0;

    // Pack FP16 Q -> HMFP8 QueryBase while loading K_0 (on left / solo).
    packQueryHalf256<0>(q384_layout::QueryBase);
    packQueryHalf256<1>(q384_layout::QueryBase);
    if constexpr (!q384_layout::Second) {
        for (int64_t h = 0; h < 4; ++h) {
            if constexpr (Tile == 0) {
                loadKeyHead256<BlockSlots::memspace(BlockSlots::Key)>(ctx, h);
            }
            wait(210);
            alignCore(ctx);
        }
    }
    wait(211);
    wait(212);
    if constexpr (!q384_layout::Second) {
        prepareZero<0>(ctx);
        prepareZero<1>(ctx);
        if constexpr (Tile == 0) {
            loadValue256(ctx);
        }
    }

    runAllQK256<Tile, false>(ctx, false);
    finishScoresAndMax<Tile, false>(ctx, true);

    softmax::firstBlockSoftmax(ctx);
    alignCore(ctx);
    if (prefetchK && Tile == 0) {
        loadKeyHead256<BlockSlots::memspace(BlockSlots::NextKey)>(ctx, 0);
    }
    packAndExchangeAllProb<Tile>(ctx, prefetchK);
    runFirstPV<Tile>(ctx);
    alignCore(ctx);
}

template<unsigned Tile, bool Stream, bool Ping>
TK_DEVICE_INLINE void runSteadyTile(Context &ctx) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const uint64_t flags     = ctx.variableMemSpaces[BlockSlots::Flags];
    const bool hasPreloadedK = (flags & 1ULL) != 0;
    const bool prefetchK     = (flags & 16ULL) != 0;

    if constexpr (!q384_layout::Second && Tile == 0) {
        loadValue256(ctx);
    }
    runAllQK256<Tile, Stream>(ctx, hasPreloadedK);
    finishScoresAndMax<Tile, Stream>(ctx, false);

    using W = online_softmax::Window<Ping>;
    W::updateMax();
    softmax::shiftExpTransposeDeferred<Ping>();
    alignCore(ctx);
    if (prefetchK && Tile == 0) {
        loadKeyHead256<BlockSlots::memspace(BlockSlots::NextKey)>(ctx, 0);
    }
    W::updateSum();
    softmax::normalizeScalarsOnly<Ping>();

    packAndExchangeAllProb<Tile>(ctx, prefetchK);
    runSteadyPV<Tile>(ctx);
    alignCore(ctx);
}

TK_DEVICE_INLINE void dispatchFirst(Context &ctx) {
    switch (ctx.tileId) {
    case 0:
        runFirstTile<0>(ctx);
        break;
    case 1:
        runFirstTile<1>(ctx);
        break;
    case 2:
        runFirstTile<2>(ctx);
        break;
    case 3:
        runFirstTile<3>(ctx);
        break;
    }
}

template<bool Stream, bool Ping>
TK_DEVICE_INLINE void dispatchSteady(Context &ctx) {
    switch (ctx.tileId) {
    case 0:
        runSteadyTile<0, Stream, Ping>(ctx);
        break;
    case 1:
        runSteadyTile<1, Stream, Ping>(ctx);
        break;
    case 2:
        runSteadyTile<2, Stream, Ping>(ctx);
        break;
    case 3:
        runSteadyTile<3, Stream, Ping>(ctx);
        break;
    }
}

} // namespace d256
