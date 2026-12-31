#pragma once
// Pure-hardware (zero RVV) unpadded D=64 Q384xKV1024 attention block pipeline with fused QK-Norm and RoPE.
#include <tiiny/xh2/core/device.h>

#include "layout.h"

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/exchange.h>
#include <tiiny/xh2/mem/hmfp8.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/transpose.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

#include "q384/score_dma.h"
#include "tiled/packing.h"
#include "tiled/probability.h"

#include "transfer.h"
#include "product.h"

namespace d64 {
using tiiny::sync::wait;

template<unsigned Tile, unsigned Head, unsigned Groups>
TK_DEVICE_INLINE void send_score() {
    constexpr uint64_t src = sm::ScoreBase + Head * 12288ULL;
    constexpr uint64_t dst = Tile * 128ULL;
    score_dma::transpose<Tile, Head, Groups, 235>(src, dst);
}

namespace softmax {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;

constexpr uint64_t PreviousWeight = sm::SoftmaxTempBegin;
constexpr uint64_t InvSum         = PreviousWeight + 48; // Immediately follows PreviousWeight for 96-unit broadcast
constexpr uint64_t Scratch        = PreviousWeight + 0x600;
constexpr uint64_t Scale          = Scratch + 0x600;
constexpr uint64_t Sum            = Scale + 0x600;

constexpr uint64_t Rows            = VectorLayout<1, 1, 48>::bits;
constexpr uint64_t SingleStripe    = VectorLayout<1, 1024, 4, 4, 0>::bits;
constexpr uint64_t SingleBroadcast = VectorLayout<1, 1024, 4, 0, 0>::bits;
constexpr uint64_t FullStripe      = VectorLayout<3, 1024, 4, 4, 4096>::bits;
constexpr uint64_t FullBroadcast   = VectorLayout<3, 1024, 4, 0, 4>::bits;

template<unsigned VP, bool Last>
TK_DEVICE_INLINE void maxStripe(unsigned stripe, uint64_t dstBase) {
    const uint64_t src = uint64_t(stripe) * 4096ULL;
    const uint64_t dst = dstBase + uint64_t(stripe) * 4ULL;
    uint64_t control   = VectorCmd::Input | (Last ? VectorCmd::Sync | (210ULL + VP) : 0ULL);
    control |= VectorCmd::addresses(src, dst);
    tiiny::vector::issueSplit<VP>(VectorCmd::Maximum, control, VectorLayout<1, 1024, 4, 4>::bits,
                                  VectorCmd::buffers(src, dst), 0);
}

template<unsigned Groups>
TK_DEVICE_INLINE void reduceMaxRows(uint64_t dstBase) {
    static_assert(Groups == 9 || Groups == 12);
    maxStripe<0, false>(0, dstBase);
    maxStripe<1, false>(1, dstBase);
    maxStripe<2, false>(2, dstBase);
    maxStripe<3, false>(3, dstBase);
    if constexpr (Groups == 9) {
        maxStripe<0, false>(4, dstBase);
        maxStripe<1, true>(5, dstBase);
        maxStripe<2, true>(6, dstBase);
        maxStripe<3, true>(7, dstBase);
        maxStripe<0, true>(8, dstBase);
    } else {
        maxStripe<0, false>(4, dstBase);
        maxStripe<1, false>(5, dstBase);
        maxStripe<2, false>(6, dstBase);
        maxStripe<3, false>(7, dstBase);
        maxStripe<0, true>(8, dstBase);
        maxStripe<1, true>(9, dstBase);
        maxStripe<2, true>(10, dstBase);
        maxStripe<3, true>(11, dstBase);
    }
    wait(210);
    wait(211);
    wait(212);
    wait(213);
}

template<unsigned VP>
TK_DEVICE_INLINE void shiftToExpBuf(unsigned s, uint64_t maxVec, unsigned signal) {
    const uint64_t src = s * 4096ULL;
    const uint64_t dst = sm::ScoreBase + src;
    VectorCmd::binary<VP>(VectorCmd::Sub, src, maxVec + s * 4ULL, dst, SingleStripe, SingleBroadcast, VectorCmd::FP16,
                          VectorCmd::Sync | signal);
}

TK_DEVICE_INLINE void nlExpToZero(unsigned s, uint64_t signal) {
    const uint64_t out = s * 4096ULL;
    const uint64_t in  = sm::ScoreBase + out;
    tiiny::nl::apply_grouped(in, out, 1024, signal);
}

template<unsigned VP, bool Last>
TK_DEVICE_INLINE void vpSumRow(unsigned row, uint64_t dstBase) {
    const uint64_t src = row * 4096ULL;
    const uint64_t dst = dstBase + row * 4ULL;
    uint64_t control   = VectorCmd::FP16 | VectorCmd::addresses(src, dst);
    if constexpr (Last) {
        control |= VectorCmd::Sync | (211 + VP);
    }
    tiiny::vector::issue<VP>(VectorCmd::Sum, control, VectorLayout<1, 1, 4>::bits, VectorLayout<1, 1024, 4, 4>::bits,
                             VectorCmd::buffers(src, dst));
}

template<unsigned VP>
TK_DEVICE_INLINE void normalizeProbRows(uint64_t scaleVec) {
    constexpr uint64_t base = VP * 12288ULL;
    VectorCmd::binary<VP>(VectorCmd::Mul, base, scaleVec + VP * 12ULL, base, FullStripe, FullBroadcast, VectorCmd::FP16,
                          VectorCmd::Sync | (219 + VP));
}

template<unsigned Groups>
TK_DEVICE_INLINE void shiftAndExpAll(uint64_t maxVec, uint64_t sumDst) {
    static_assert(Groups == 9 || Groups == 12);
    shiftToExpBuf<0>(0, maxVec, 215);
    shiftToExpBuf<1>(1, maxVec, 216);
    shiftToExpBuf<2>(2, maxVec, 217);
    shiftToExpBuf<3>(3, maxVec, 218);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, maxVec, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, maxVec, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, maxVec, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, maxVec, 222);

    if constexpr (Groups == 9) {
        wait(219);
        nlExpToZero(4, 254);
        shiftToExpBuf<0>(8, maxVec, 227);
        wait(220);
        nlExpToZero(5, 255);
        wait(221);
        nlExpToZero(6, 256);
        wait(222);
        nlExpToZero(7, 257);
        wait(227);
        nlExpToZero(8, 258);

        wait(250);
        vpSumRow<0, false>(0, sumDst);
        wait(251);
        vpSumRow<1, false>(1, sumDst);
        wait(252);
        vpSumRow<2, false>(2, sumDst);
        wait(253);
        vpSumRow<3, false>(3, sumDst);

        wait(254);
        vpSumRow<0, false>(4, sumDst);
        wait(255);
        vpSumRow<1, true>(5, sumDst);
        wait(256);
        vpSumRow<2, true>(6, sumDst);
        wait(257);
        vpSumRow<3, true>(7, sumDst);
        wait(258);
        vpSumRow<0, true>(8, sumDst);
    } else {
        wait(219);
        nlExpToZero(4, 254);
        shiftToExpBuf<0>(8, maxVec, 227);
        wait(220);
        nlExpToZero(5, 255);
        shiftToExpBuf<1>(9, maxVec, 228);
        wait(221);
        nlExpToZero(6, 256);
        shiftToExpBuf<2>(10, maxVec, 229);
        wait(222);
        nlExpToZero(7, 257);
        shiftToExpBuf<3>(11, maxVec, 230);

        wait(227);
        nlExpToZero(8, 258);
        wait(228);
        nlExpToZero(9, 259);
        wait(229);
        nlExpToZero(10, 260);
        wait(230);
        nlExpToZero(11, 261);

        wait(250);
        vpSumRow<0, false>(0, sumDst);
        wait(251);
        vpSumRow<1, false>(1, sumDst);
        wait(252);
        vpSumRow<2, false>(2, sumDst);
        wait(253);
        vpSumRow<3, false>(3, sumDst);

        wait(254);
        vpSumRow<0, false>(4, sumDst);
        wait(255);
        vpSumRow<1, false>(5, sumDst);
        wait(256);
        vpSumRow<2, false>(6, sumDst);
        wait(257);
        vpSumRow<3, false>(7, sumDst);

        wait(258);
        vpSumRow<0, true>(8, sumDst);
        wait(259);
        vpSumRow<1, true>(9, sumDst);
        wait(260);
        vpSumRow<2, true>(10, sumDst);
        wait(261);
        vpSumRow<3, true>(11, sumDst);
    }
    wait(211);
    wait(212);
    wait(213);
    wait(214);
}

template<unsigned Groups>
TK_DEVICE_INLINE void shiftAndExpAndTranspose(uint64_t maxVec, uint64_t sumDst) {
    static_assert(Groups == 9 || Groups == 12);
    shiftToExpBuf<0>(0, maxVec, 215);
    shiftToExpBuf<1>(1, maxVec, 216);
    shiftToExpBuf<2>(2, maxVec, 217);
    shiftToExpBuf<3>(3, maxVec, 218);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, maxVec, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, maxVec, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, maxVec, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, maxVec, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, maxVec, 227);
    wait(250);
    wait(251);
    pv::transpose<0>();
    vpSumRow<0, false>(0, sumDst);
    vpSumRow<1, false>(1, sumDst);

    if constexpr (Groups == 9) {
        wait(220);
        nlExpToZero(5, 255);
        wait(221);
        nlExpToZero(6, 256);
        wait(222);
        nlExpToZero(7, 257);
        wait(252);
        wait(253);
        pv::transpose<1>();
        vpSumRow<2, false>(2, sumDst);
        vpSumRow<3, false>(3, sumDst);

        wait(227);
        nlExpToZero(8, 258);

        wait(254);
        vpSumRow<0, false>(4, sumDst);
        wait(255);
        vpSumRow<1, true>(5, sumDst);
        wait(256);
        vpSumRow<2, true>(6, sumDst);
        wait(257);
        vpSumRow<3, true>(7, sumDst);
        wait(258);
        vpSumRow<0, true>(8, sumDst);
    } else {
        wait(220);
        nlExpToZero(5, 255);
        shiftToExpBuf<1>(9, maxVec, 228);
        wait(221);
        nlExpToZero(6, 256);
        shiftToExpBuf<2>(10, maxVec, 229);
        wait(222);
        nlExpToZero(7, 257);
        shiftToExpBuf<3>(11, maxVec, 230);
        wait(252);
        wait(253);
        pv::transpose<1>();
        vpSumRow<2, false>(2, sumDst);
        vpSumRow<3, false>(3, sumDst);

        wait(227);
        nlExpToZero(8, 258);
        wait(228);
        nlExpToZero(9, 259);
        wait(229);
        nlExpToZero(10, 260);
        wait(230);
        nlExpToZero(11, 261);

        wait(254);
        vpSumRow<0, false>(4, sumDst);
        wait(255);
        vpSumRow<1, false>(5, sumDst);
        wait(256);
        vpSumRow<2, false>(6, sumDst);
        wait(257);
        vpSumRow<3, false>(7, sumDst);

        wait(258);
        vpSumRow<0, true>(8, sumDst);
        wait(259);
        vpSumRow<1, true>(9, sumDst);
        wait(260);
        vpSumRow<2, true>(10, sumDst);
        wait(261);
        vpSumRow<3, true>(11, sumDst);
    }
    wait(211);
    wait(212);
    wait(213);
    wait(214);
}

template<unsigned Groups>
TK_DEVICE_INLINE void runFirstSoftmax(bool normalizeNow) {
    constexpr uint64_t maxDst = sm::StatePing;
    constexpr uint64_t sumDst = sm::StatePing + 0x600;
    reduceMaxRows<Groups>(maxDst);

    if (normalizeNow) {
        shiftAndExpAll<Groups>(maxDst, sumDst);
        tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, VectorCmd::FP16 | VectorCmd::addresses(sumDst, Scratch), Rows,
                                     Rows, VectorCmd::buffers(sumDst, Scratch));
        VectorCmd::saturate<0>(Scratch, Rows, 216);
        wait(216);
        normalizeProbRows<0>(Scratch);
        normalizeProbRows<1>(Scratch);
        normalizeProbRows<2>(Scratch);
        if constexpr (Groups == 12) {
            normalizeProbRows<3>(Scratch);
        }
        wait(219);
        wait(220);
        wait(221);
        if constexpr (Groups == 12) {
            wait(222);
        }
        pv::transpose<0>();
        pv::transpose<1>();
    } else {
        shiftAndExpAndTranspose<Groups>(maxDst, sumDst);
    }
}

template<bool WriteToPong, unsigned Groups>
TK_DEVICE_INLINE void runSteadySoftmax(Context &ctx, bool isLastKv) {
    constexpr uint64_t oldMax = WriteToPong ? sm::StatePing : sm::StatePong;
    constexpr uint64_t oldSum = oldMax + 0x600;
    constexpr uint64_t newMax = WriteToPong ? sm::StatePong : sm::StatePing;
    constexpr uint64_t newSum = newMax + 0x600;

    reduceMaxRows<Groups>(Scratch);

    VectorCmd::binary<0>(VectorCmd::CompareMax, Scratch, oldMax, Sum, Rows, Rows, VectorCmd::Compare);
    VectorCmd::binary<0>(VectorCmd::MaskSub, Scratch, oldMax, newMax, Rows, Rows, VectorCmd::Select);
    VectorCmd::binary<0>(VectorCmd::MaskMul, newMax, Sum, newMax, Rows, Rows, VectorCmd::Select);
    VectorCmd::binary<0>(VectorCmd::MaskAdd, newMax, oldMax, newMax, Rows, Rows, VectorCmd::Select, VectorCmd::Sync | 210);
    wait(210);
    VectorCmd::binary<0>(VectorCmd::Sub, oldMax, newMax, Scratch, Rows, Rows, VectorCmd::FP16);
    VectorCmd::saturate<0>(Scratch, Rows, 210);
    wait(210);

    tiiny::nl::apply(Scratch, Scale, 12, 210);
    shiftToExpBuf<1>(1, newMax, 216);
    shiftToExpBuf<2>(2, newMax, 217);
    shiftToExpBuf<3>(3, newMax, 218);
    wait(210);
    VectorCmd::binary<0>(VectorCmd::Mul, oldSum, Scale, Scratch, Rows, Rows, VectorCmd::FP16);
    VectorCmd::saturate<0>(Scratch, Rows, 210);
    wait(210);
    shiftToExpBuf<0>(0, newMax, 215);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, newMax, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, newMax, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, newMax, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, newMax, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, newMax, 227);
    wait(250);
    wait(251);
    pv::transpose<0>();
    vpSumRow<0, false>(0, Sum);
    vpSumRow<1, false>(1, Sum);

    if constexpr (Groups == 9) {
        wait(220);
        nlExpToZero(5, 255);
        wait(221);
        nlExpToZero(6, 256);
        wait(222);
        nlExpToZero(7, 257);
        wait(252);
        wait(253);
        pv::transpose<1>();
        vpSumRow<2, false>(2, Sum);
        vpSumRow<3, false>(3, Sum);

        wait(227);
        nlExpToZero(8, 258);

        wait(254);
        vpSumRow<0, false>(4, Sum);
        wait(255);
        vpSumRow<1, true>(5, Sum);
        wait(256);
        vpSumRow<2, true>(6, Sum);
        wait(257);
        vpSumRow<3, true>(7, Sum);
        wait(258);
        vpSumRow<0, true>(8, Sum);
    } else {
        wait(220);
        nlExpToZero(5, 255);
        shiftToExpBuf<1>(9, newMax, 228);
        wait(221);
        nlExpToZero(6, 256);
        shiftToExpBuf<2>(10, newMax, 229);
        wait(222);
        nlExpToZero(7, 257);
        shiftToExpBuf<3>(11, newMax, 230);
        wait(252);
        wait(253);
        pv::transpose<1>();
        vpSumRow<2, false>(2, Sum);
        vpSumRow<3, false>(3, Sum);

        wait(227);
        nlExpToZero(8, 258);
        wait(228);
        nlExpToZero(9, 259);
        wait(229);
        nlExpToZero(10, 260);
        wait(230);
        nlExpToZero(11, 261);

        wait(254);
        vpSumRow<0, false>(4, Sum);
        wait(255);
        vpSumRow<1, false>(5, Sum);
        wait(256);
        vpSumRow<2, false>(6, Sum);
        wait(257);
        vpSumRow<3, false>(7, Sum);

        wait(258);
        vpSumRow<0, true>(8, Sum);
        wait(259);
        vpSumRow<1, true>(9, Sum);
        wait(260);
        vpSumRow<2, true>(10, Sum);
        wait(261);
        vpSumRow<3, true>(11, Sum);
    }
    wait(211);
    wait(212);
    wait(213);
    wait(214);

    VectorCmd::binary<0>(VectorCmd::Add, Sum, Scratch, newSum, Rows, Rows, VectorCmd::FP16);
    VectorCmd::saturate<0>(newSum, Rows, 215);
    wait(215);

    if (isLastKv) {
        tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, VectorCmd::FP16 | VectorCmd::addresses(newSum, InvSum), Rows,
                                     Rows, VectorCmd::buffers(newSum, InvSum));
        VectorCmd::saturate<0>(InvSum, Rows, 216);
        wait(216);
        VectorCmd::binary<0>(VectorCmd::Mul, Scale, InvSum, PreviousWeight, Rows, Rows, VectorCmd::FP16);
        VectorCmd::saturate<0>(PreviousWeight, Rows, 217);
        wait(217);
    } else {
        using Cmd = tiiny::cmd::SmDmaCmd;
        tiiny::dma::stageWeight(ctx, Cmd::addresses(Scale, PreviousWeight) | Cmd::Fp16Layout | Cmd::Local | 217ULL,
                                tiiny::cmd::linearLayout(48), tiiny::cmd::linearLayout(48),
                                Cmd::buffers(Scale, PreviousWeight));
        wait(217);
    }
}
} // namespace softmax

// Direct-from-resident D=64 QK loop (16 steps, zero SM staging)
template<unsigned Head, unsigned Groups, unsigned Signal>
TK_DEVICE_INLINE void maskAndConvertScore() {
    static_assert(Head < 4 && (Groups == 9 || Groups == 12) && (Signal == 227 || Signal == 231));
    using tiiny::cmd::VectorCmd;
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t Shape     = VectorLayout<1, Groups * 32, 32, 32>::bits;
    constexpr uint64_t MaskShape = VectorLayout<1, Groups * 32, 32>::bits;
    constexpr uint64_t base      = sm::ScoreBase + Head * 12288ULL;
    VectorCmd::binary<Head>(VectorCmd::Add, base, sm::MaskRes, base, Shape, MaskShape);
    VectorCmd::saturate<Head>(base, Shape, Signal + Head);
}

template<unsigned Tile, unsigned Idx, uint64_t KRawBase, unsigned Groups, bool Masked>
TK_DEVICE_INLINE void qkStep64(Context &ctx) {
    static_assert(Idx >= 1 && Idx < 16);
    constexpr unsigned bank  = Idx & 1;
    constexpr unsigned head  = Idx / 4;
    constexpr unsigned sub   = Idx % 4;
    constexpr uint64_t query = sm::QueryBase + head * sm::HeadQUnits;
    constexpr uint64_t score = sm::ScoreBase + head * 12288ULL + sub * 8ULL;

    loadKeyAllLanes64<Tile, bank, KRawBase, Idx>(ctx);
    wait(7);
    queryKey64<bank, Groups>(ctx, query, score);
    // Overlap the previous head's two saturated mask additions and transfer with this head's TE.
    if constexpr (head > 0) {
        constexpr unsigned prev = head - 1;
        if constexpr (!Masked && sub == 0) {
            send_score<Tile, prev, Groups>();
        } else if constexpr (Masked && sub == 0) {
            maskAndConvertScore<prev, Groups, 227>();
        } else if constexpr (Masked && sub == 1) {
            wait(227 + prev);
            maskAndConvertScore<prev, Groups, 231>();
        } else if constexpr (Masked && sub == 2) {
            wait(231 + prev);
            send_score<Tile, prev, Groups>();
        }
    }
}

template<unsigned Tile, uint64_t KRawBase, unsigned Groups, bool Masked>
TK_DEVICE_INLINE void runAllQK64(Context &ctx) {
    loadKeyAllLanes64<Tile, 0, KRawBase, 0>(ctx);
    queryKey64<0, Groups>(ctx, sm::QueryBase, sm::ScoreBase);
    qkStep64<Tile, 1, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 2, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 3, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 4, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 5, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 6, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 7, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 8, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 9, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 10, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 11, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 12, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 13, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 14, KRawBase, Groups, Masked>(ctx);
    qkStep64<Tile, 15, KRawBase, Groups, Masked>(ctx);
    wait(7);
    if constexpr (Masked) {
        maskAndConvertScore<3, Groups, 227>();
        wait(230);
        maskAndConvertScore<3, Groups, 231>();
        wait(234);
    }
    send_score<Tile, 3, Groups>();
}

// P pack + exchange
template<unsigned Stripe, unsigned NumStripes>
TK_DEVICE_INLINE void packProb() {
    constexpr unsigned ready = Stripe == 0 ? 223 : 241 + (Stripe - 1) * 34;
    wait(ready);
    pv::pack<Stripe>();
    wait(ready + 16);
    wait(ready + 17);
    if constexpr (Stripe + 2 < NumStripes) {
        pv::transpose<Stripe + 2>();
    }
}

template<unsigned Tile, unsigned Stripe, unsigned NumStripes>
TK_DEVICE_INLINE void exchangeProb(Context &ctx) {
    pv::exchange_local_last<Stripe, Tile>(ctx);
    tiiny::sync::waitAll<pv::arrival_base(Stripe), 4>();
    if constexpr (Stripe + 2 < NumStripes) {
        packProb<Stripe + 2, NumStripes>();
    }
}

template<unsigned Tile, unsigned Groups>
TK_DEVICE_INLINE void packAndExchangeAllProb(Context &ctx) {
    constexpr unsigned NumStripes = (Groups + 1) / 2;
    packProb<0, NumStripes>();
    packProb<1, NumStripes>();
    alignCore(ctx);
    exchangeProb<Tile, 0, NumStripes>(ctx);
    exchangeProb<Tile, 1, NumStripes>(ctx);
    exchangeProb<Tile, 2, NumStripes>(ctx);
    exchangeProb<Tile, 3, NumStripes>(ctx);
    exchangeProb<Tile, 4, NumStripes>(ctx);
    if constexpr (NumStripes == 6) {
        exchangeProb<Tile, 5, NumStripes>(ctx);
    }
    alignCore(ctx);
}

// PV (direct from pre-staged VStagedBase, optional O rescale overlap -> sm::DeltaO)
template<unsigned Tile, uint64_t VStagedBase, unsigned Groups, bool OverlapO>
TK_DEVICE_INLINE void runAllPV64(Context &ctx) {
    if constexpr (OverlapO) {
        broadcastAllVec96<Tile>(ctx);
        startOTrans<Tile, Groups>();
    }
    ValueBroadcast64<0, Tile, VStagedBase>::run(ctx);
    multiplyValue64<0, sm::DeltaO, Groups>(ctx);
    if constexpr (OverlapO) {
        startORescale<Tile, Groups>();
    }

    ValueBroadcast64<1, Tile, VStagedBase>::run(ctx);
    wait(7);
    multiplyValue64<1, sm::DeltaO, Groups>(ctx);

    alignCore(ctx);
    ValueBroadcast64<2, Tile, VStagedBase>::run(ctx);
    wait(7);
    multiplyValue64<2, sm::DeltaO, Groups>(ctx);

    alignCore(ctx);
    ValueBroadcast64<3, Tile, VStagedBase>::run(ctx);
    wait(7);
    multiplyValue64<3, sm::DeltaO, Groups>(ctx);
    wait(7);
}

// Preload, norm/RoPE, pack, transpose & pre-stage one KV1024 block into SM-resident KRaw & VStaged
template<unsigned Tile, uint64_t DstKRaw, uint64_t DstVStaged>
TK_DEVICE_INLINE void prepareKvPackAndStage(Context &ctx, uint64_t vHeadBase, unsigned kvStart, unsigned n) {
    packKeys64();
    transposeKeys64<Tile, DstKRaw>(ctx);
    finishLoadAndTransposeValues64(ctx, vHeadBase, kvStart, n);
    packValues64();
    // Tile 0 must release scratch and indicators 210..211 before peers can send their V slices.
    tiiny::sync::command_barrier_4t(ctx);
    transposeAndGatherValues64<Tile, sm::VTrans>(ctx);
    if constexpr (Tile == 0) {
        stageAllVHeads64<sm::VTrans, DstVStaged>(ctx);
    }
    alignCore(ctx);
}

template<unsigned Tile, uint64_t DstKRaw, uint64_t DstVStaged>
TK_DEVICE_INLINE void prepareKvResident(Context &ctx, uint64_t kHeadBase, uint64_t vHeadBase, uint64_t ropeGmAddr,
                                        unsigned kvStart, unsigned n) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    loadKeysAndRopeFused64(ctx, kHeadBase, ropeGmAddr, kvStart, n);
    startLoadValues64(ctx, vHeadBase, kvStart, n);
    qkNormRopeK64VP();
    prepareKvPackAndStage<Tile, DstKRaw, DstVStaged>(ctx, vHeadBase, kvStart, n);
}

// Compute one Q(Groups*32) x KV1024 block using SM-resident KRaw & VStaged
template<unsigned Tile, unsigned KvIdx, unsigned Groups>
TK_DEVICE_INLINE void runKvBlockFromSm(Context &ctx) {
    static_assert(KvIdx < KV_BLOCKS);
    constexpr uint64_t K_RAW    = KvIdx == 0 ? sm::KRawRes0 : sm::KRawRes1;
    constexpr uint64_t V_STAGED = KvIdx == 0 ? sm::VStagedRes0 : sm::VStagedRes1;
    constexpr bool LAST         = KvIdx + 1 == KV_BLOCKS;
    constexpr bool MASKED       = LAST && HAS_KV_TAIL;

    runAllQK64<Tile, K_RAW, Groups, MASKED>(ctx);
    tiiny::sync::waitAll<235, 4>();
    tiiny::sync::command_barrier_4t(ctx);

    if constexpr (KvIdx == 0) {
        softmax::runFirstSoftmax<Groups>(LAST);
    } else {
        softmax::runSteadySoftmax<true, Groups>(ctx, LAST);
    }
    packAndExchangeAllProb<Tile, Groups>(ctx);

    if constexpr (KvIdx == 0) {
        runAllPV64<Tile, V_STAGED, Groups, false>(ctx);
        convertO16W32CTo128C<Tile, sm::OResult>(ctx);
    } else {
        runAllPV64<Tile, V_STAGED, Groups, true>(ctx);
        finishOAccumulate128C<Tile, Groups>(ctx, LAST);
    }
}

} // namespace d64
