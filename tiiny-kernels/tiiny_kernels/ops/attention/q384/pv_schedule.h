#pragma once
// Deferred-norm PV & state schedule:
//  - Left PV stages V head-by-head into persistent [0x1e200..0x22a00) (PersistentVTransfer<..., true>, zero softmax SM contention);
//    Right PV reuses staged V directly via PersistentVTransfer<..., false> (zero stageWeight)
//  - Single contiguous 96-unit broadcastVec96 (PreviousWeight + InvSum in 1 SM2SM + 1 tile_sync)
//  - Permanently-transposed Output across interior steady blocks (Flags bit 2 enter, bit 3 exit)
//  - Non-blocking 4-VP deferred normalization overlapped with PV Heads 1..3
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/sm_copy.h>

namespace attention_state {
// BroadcastVecBase holds 4 * 96 units = [0x1e000..0x1e180) (head h: prev_w at +h*96, inv_sum at +h*96+48).
constexpr uint64_t BroadcastVecBase = tiled::Sm::Broadcast / 16;
constexpr uint64_t DeltaOBase       = tiled::Sm::DeltaOutput / 16;
constexpr uint64_t TempDBase        = tiled::Sm::Transpose / 16;
constexpr uint64_t InPlaceMatrix    = VectorLayout<12, 32, 4, 4, 128>::bits;
constexpr uint64_t InPlaceWeight    = VectorLayout<12, 32, 4, 0, 4>::bits;
constexpr uint64_t FlatHead         = VectorLayout<1, 1, HeadSize>::bits;

constexpr uint64_t prevAddr(unsigned head) {
    return BroadcastVecBase + head * 96ULL;
}

constexpr uint64_t invAddr(unsigned head) {
    return BroadcastVecBase + head * 96ULL + 48ULL;
}

template<unsigned FirstSig, unsigned Sender, unsigned Target>
TK_DEVICE_INLINE void sendVec96(Context &ctx) {
    static_assert(Sender < 4 && Target < 4);
    using Cmd                 = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t src    = online_softmax::PreviousWeight;
    constexpr uint64_t dst    = BroadcastVecBase + Sender * 96ULL;
    constexpr unsigned mask   = Target == Sender ? 0 : 1u << Target;
    constexpr unsigned done   = FirstSig + Sender;
    constexpr uint64_t layout = tiiny::cmd::linearLayout(96);
    const auto target         = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{mask}, ctx.tileId, ctx.corePhyId);
    const uint64_t route      = Cmd::route(target, 1ULL << ctx.chipId);
    const uint64_t control    = Cmd::addresses(src, dst) | (mask ? Cmd::Remote : Cmd::Local) | done;
    tiiny::dma::issueCopy(route, control, layout, layout, Cmd::buffers(src, dst));
}

template<unsigned FirstSig, unsigned Tile>
TK_DEVICE_INLINE void broadcastVec96(Context &ctx) {
    sendVec96<FirstSig, Tile, score_dma::Order[Tile][0]>(ctx);
    sendVec96<FirstSig, Tile, score_dma::Order[Tile][1]>(ctx);
    sendVec96<FirstSig, Tile, score_dma::Order[Tile][2]>(ctx);
    sendVec96<FirstSig, Tile, score_dma::Order[Tile][3]>(ctx);
}

template<uint64_t Src, uint64_t Dst, unsigned Signal>
TK_DEVICE_INLINE void localTransposeHead() {
    using Cmd                  = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t control = Cmd::addresses(Src, Dst) | Cmd::Fp16Layout | Cmd::Local | Signal;
    tiiny::dma::issueTranspose(Cmd::Transpose, control, Distributed, Distributed, 0, 0, 0, Cmd::buffers(Src, Dst));
}

TK_DEVICE_INLINE void rescaleOutputAsync(bool enterTransposed) {
    if (enterTransposed) {
        localTransposeHead<Output + 0 * HeadSize, TempDBase + 0 * HeadSize, 220>();
        localTransposeHead<Output + 1 * HeadSize, TempDBase + 1 * HeadSize, 221>();
        localTransposeHead<Output + 2 * HeadSize, TempDBase + 2 * HeadSize, 222>();
        localTransposeHead<Output + 3 * HeadSize, TempDBase + 3 * HeadSize, 223>();
        tiiny::sync::wait(220);
        VectorCmd::binary<0>(VectorCmd::Mul, TempDBase + 0 * HeadSize, prevAddr(0), Output + 0 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 430);
        tiiny::sync::wait(221);
        VectorCmd::binary<1>(VectorCmd::Mul, TempDBase + 1 * HeadSize, prevAddr(1), Output + 1 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 431);
        tiiny::sync::wait(222);
        VectorCmd::binary<2>(VectorCmd::Mul, TempDBase + 2 * HeadSize, prevAddr(2), Output + 2 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 432);
        tiiny::sync::wait(223);
        VectorCmd::binary<3>(VectorCmd::Mul, TempDBase + 3 * HeadSize, prevAddr(3), Output + 3 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 433);
    } else {
        VectorCmd::binary<0>(VectorCmd::Mul, Output + 0 * HeadSize, prevAddr(0), Output + 0 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 430);
        VectorCmd::binary<1>(VectorCmd::Mul, Output + 1 * HeadSize, prevAddr(1), Output + 1 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 431);
        VectorCmd::binary<2>(VectorCmd::Mul, Output + 2 * HeadSize, prevAddr(2), Output + 2 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 432);
        VectorCmd::binary<3>(VectorCmd::Mul, Output + 3 * HeadSize, prevAddr(3), Output + 3 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 433);
    }
}

template<unsigned Head>
TK_DEVICE_INLINE void startTransposeDelta() {
    // On entry to transposed mode rescaleOutputAsync still reads this head's TempD.
    tiiny::sync::wait(430 + Head);
    localTransposeHead<DeltaOBase + Head * HeadSize, TempDBase + Head * HeadSize, 220 + Head>();
}

template<unsigned Head>
TK_DEVICE_INLINE void finishFuseHeadAsync(bool exitTransposed) {
    constexpr uint64_t outAddr = Output + Head * HeadSize;
    constexpr uint64_t tmpAddr = TempDBase + Head * HeadSize;
    constexpr uint64_t inv     = invAddr(Head);
    tiiny::sync::wait(220 + Head);
    VectorCmd::binary<Head>(VectorCmd::Mul, tmpAddr, inv, tmpAddr, InPlaceMatrix, InPlaceWeight);
    if (exitTransposed) {
        VectorCmd::binary<Head>(VectorCmd::Add, outAddr, tmpAddr, tmpAddr, FlatHead, FlatHead);
        VectorCmd::saturate<Head>(tmpAddr, FlatHead, 214 + Head);
        tiiny::sync::wait(214 + Head);
        localTransposeHead<tmpAddr, outAddr, 224 + Head>();
    } else {
        VectorCmd::binary<Head>(VectorCmd::Add, outAddr, tmpAddr, outAddr, FlatHead, FlatHead);
        VectorCmd::saturate<Head>(outAddr, FlatHead, 214 + Head);
    }
}

template<unsigned Head>
TK_DEVICE_INLINE void finishFirstHeadAsync() {
    constexpr uint64_t outAddr = Output + Head * HeadSize;
    constexpr uint64_t tmpAddr = TempDBase + Head * HeadSize;
    constexpr uint64_t inv     = invAddr(Head);
    tiiny::sync::wait(220 + Head);
    VectorCmd::binary<Head>(VectorCmd::Mul, tmpAddr, inv, outAddr, InPlaceMatrix, InPlaceWeight);
    VectorCmd::saturate<Head>(outAddr, FlatHead, 214 + Head);
}

} // namespace attention_state

namespace q384 {
using tiiny::attention::BlockSlots;

TK_DEVICE_INLINE bool shouldPrefetchK(const Context &ctx) {
    if constexpr (!q384_layout::PrefetchK) {
        return false;
    } else {
        return (ctx.variableMemSpaces[BlockSlots::Flags] & 16ULL) != 0;
    }
}

template<unsigned Stripe>
TK_DEVICE_INLINE void pack() {
    constexpr unsigned ready  = Stripe == 0 ? 223 : 241 + (Stripe - 1) * 34;
    constexpr unsigned pkDone = Stripe == 0 ? 235 : 253 + (Stripe - 1) * 34;
    wait(ready);
    pv::packVp4<Stripe>();
    wait(pkDone);
    wait(pkDone + 1);
    wait(pkDone + 2);
    wait(pkDone + 3);
    if constexpr (Stripe < 4) {
        pv::transpose<Stripe + 2>();
    }
}

TK_DEVICE_INLINE void packFirstTwo() {
    wait(223);
    pv::packVp4<0>();
    wait(241);
    pv::packVp4<1>();
    wait(235);
    wait(236);
    wait(237);
    wait(238);
    pv::transpose<2>();
    wait(253);
    wait(254);
    wait(255);
    wait(256);
    pv::transpose<3>();
}

template<unsigned Tile, unsigned Stripe>
TK_DEVICE_INLINE void exchange(Context &ctx) {
    pv::exchange<Stripe, Tile>(ctx);
    constexpr unsigned first = Stripe == 5 ? 411 : 259 + Stripe * 34;
    tile_sync::Exchange<{.tile = Tile, .first = first}>::run(ctx);
    if constexpr (Stripe < 4) {
        pack<Stripe + 2>();
    }
    if constexpr (Stripe < 5) {
        alignCore(ctx);
    }
}

// Keep original multiply for first.h / boundary_pv.h callers.
template<unsigned Tile, bool Wide, unsigned Head, bool Accumulate = true>
TK_DEVICE_INLINE void multiply(Context &ctx) {
    using Transfer = pv::Transfer<{.head = Head, .sender = Tile % 2, .wide = Wide}>;
    if constexpr (Tile < 2 && !(Wide && Head == 0)) {
        Transfer::issue(ctx);
    }
    if constexpr (Tile >= 2 || Wide) {
        Transfer::finish();
    }
    if constexpr (Head < 3) {
        if constexpr (Head > 0) {
            wait(7);
        }
        product::probabilityValue<Head, Accumulate>(ctx);
        if constexpr (Head == 0) {
            product::prepareZero<1>(ctx);
        }
        if constexpr (Wide && Head > 0) {
            attention_state::convert<Head - 1, true>();
        }
    }
}

template<unsigned Tile, bool Wide, unsigned Head>
TK_DEVICE_INLINE void transferHead(Context &ctx) {
    if constexpr (q384_layout::Paired && Wide) {
        using Transfer = pv_deferred::PersistentVTransfer<Head, Tile % 2, !q384_layout::Second>;
        if constexpr (Tile < 2 && Head > 0) {
            Transfer::issue(ctx);
        }
        Transfer::finish();
    } else {
        using Transfer = pv::Transfer<{.head = Head, .sender = Tile % 2, .wide = Wide}>;
        if constexpr (Tile < 2 && !(Wide && Head == 0)) {
            Transfer::issue(ctx);
        }
        if constexpr (Tile >= 2 || Wide) {
            Transfer::finish();
        }
    }
}

template<unsigned Tile, bool Wide>
TK_DEVICE_INLINE void restorePermTrans(Context &ctx) {
    attention_state::broadcastVec96<210, Tile>(ctx);
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
    attention_state::rescaleOutputAsync((ctx.variableMemSpaces[BlockSlots::Flags] & 4) != 0);
    if constexpr (Wide && Tile < 2) {
        if constexpr (q384_layout::Paired) {
            pv_deferred::PersistentVTransfer<0, Tile, !q384_layout::Second>::issue(ctx);
        } else {
            pv::Transfer<{.head = 0, .sender = Tile, .wide = true}>::issue(ctx);
        }
    }
}

template<unsigned Tile, bool Wide>
TK_DEVICE_INLINE void multiplyAndFinishPermTrans(Context &ctx) {
    const bool exitT = (ctx.variableMemSpaces[BlockSlots::Flags] & 8) != 0;
    transferHead<Tile, Wide, 0>(ctx);
    product::multiplyValue<0, false, attention_state::DeltaOBase>(ctx);
    transferHead<Tile, Wide, 1>(ctx);
    wait(7);

    product::multiplyValue<1, false, attention_state::DeltaOBase>(ctx);
    attention_state::startTransposeDelta<0>();
    transferHead<Tile, Wide, 2>(ctx);
    attention_state::finishFuseHeadAsync<0>(exitT);
    wait(7);

    product::multiplyValue<2, false, attention_state::DeltaOBase>(ctx);
    attention_state::startTransposeDelta<1>();
    transferHead<Tile, Wide, 3>(ctx);
    attention_state::finishFuseHeadAsync<1>(exitT);
    wait(7);

    if constexpr (Wide) {
        if (ctx.variableMemSpaces[BlockSlots::Flags] & 2) {
            alignCore(ctx);
        }
    }
    product::multiplyValue<3, false, attention_state::DeltaOBase>(ctx);
    attention_state::startTransposeDelta<2>();
    attention_state::finishFuseHeadAsync<2>(exitT);
    if constexpr (Wide) {
        if (ctx.variableMemSpaces[BlockSlots::Flags] & 2) {
            if (!exitT) {
                wait(214);
            }
            prepareQuery<Tile>(ctx);
        }
    }
    wait(7);

    attention_state::startTransposeDelta<3>();
    attention_state::finishFuseHeadAsync<3>(exitT);
    if (exitT) {
        wait(224);
        wait(225);
        wait(226);
        wait(227);
    } else {
        if constexpr (!Wide) {
            wait(214);
        } else if (!(ctx.variableMemSpaces[BlockSlots::Flags] & 2)) {
            wait(214);
        }
        wait(215);
        wait(216);
        wait(217);
    }
}

// Boundary finish used by prefetched_pv.in (tiiny_q384_steady_{ping,pong}_prefetch).
template<bool Wide>
TK_DEVICE_INLINE void finish(Context &ctx) {
    static_assert(!Wide);
    wait(7);
    product::probabilityValue<3>(ctx);
    wait(7);
    attention_state::convert<0, true>();
    attention_state::convert<1, true>();
    attention_state::convert<2, true>();
    attention_state::convert<3, true>();
    wait(210);
    wait(211);
    wait(212);
    wait(213);
}

} // namespace q384
