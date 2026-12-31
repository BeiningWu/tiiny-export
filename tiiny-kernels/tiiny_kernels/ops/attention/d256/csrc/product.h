#pragma once
// D=256 TE products (QK 256x1024, PV 1024x256), K/V WB transfers, and deferred-norm output state.
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

#include "layout.h"
#include "../../zero_weight.h"

namespace d256 {
using tiiny::sync::wait;
using tiiny::attention::WeightTransfer;
using tiiny::cmd::WeightBufferCmd;

using tiiny::attention::prepareZero;

// Stage one QK step (256 rows = 192 + 64 rows = 1024 units) from sm::KRaw into double-buffered scratch.
template<unsigned Idx, uint64_t Scratch, unsigned SigA, unsigned SigB>
TK_DEVICE_INLINE void stageKeyStep256(Context &ctx) {
    static_assert(Idx < 16);
    using Cmd               = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t src0 = sm::KRaw + Idx * sm::QKStepUnits;
    constexpr uint64_t dst0 = Scratch;
    tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src0, dst0, SigA),
                            WeightTransfer::staged(192), WeightTransfer::rows(192), Cmd::buffers(src0, dst0));
    constexpr uint64_t src1 = src0 + 768ULL;
    constexpr uint64_t dst1 = Scratch + 768ULL;
    tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src1, dst1, SigB),
                            WeightTransfer::staged(64), WeightTransfer::rows(64), Cmd::buffers(src1, dst1));
}

// Multicast one QK lane (96 rows @ WB+0 + 32 rows @ WB+12288) for D=256.
template<unsigned Tile, unsigned Bank, unsigned Lane, uint64_t Scratch>
TK_DEVICE_INLINE void loadKeyLane256(Context &ctx) {
    static_assert(Tile < 4 && Bank < 2 && Lane < 8);
    constexpr unsigned owner = Lane / 2;
    constexpr unsigned sigA  = 59 + Bank * 48 + Lane * 3;
    constexpr unsigned sigB  = sigA + 2;
    if constexpr (Tile == owner) {
        constexpr unsigned mask  = owner < 2 ? 5 : 10;
        constexpr uint64_t route = WeightBufferCmd::target(Bank, Lane % 4);
        constexpr bool local     = !(mask & (1u << Tile));
        constexpr uint64_t srcA  = Scratch + (Lane % 2) * 384ULL;
        tiiny::dma::loadWeight<mask>(ctx, route, WeightTransfer::control(srcA, 0, sigA, local),
                                     WeightTransfer::rows(96), WeightBufferCmd::buffer(srcA));
        constexpr uint64_t srcB = Scratch + 768ULL + (Lane % 2) * 384ULL;
        tiiny::dma::loadWeight<mask>(ctx, route, WeightTransfer::control(srcB, 2, sigB, local),
                                     WeightTransfer::rows(32), WeightBufferCmd::buffer(srcB));
    }
    if constexpr (Tile == owner || Tile % 2 == owner / 2) {
        wait(sigA);
        wait(sigB);
    }
}

template<unsigned Tile, unsigned Bank, uint64_t Scratch>
TK_DEVICE_INLINE void loadKeyAllLanes256(Context &ctx) {
    loadKeyLane256<Tile, Bank, 0, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 1, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 2, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 3, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 4, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 5, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 6, Scratch>(ctx);
    loadKeyLane256<Tile, Bank, 7, Scratch>(ctx);
}

// Synchronous step-0 K transfer into WB Bank 0 (used by prepareQuery256).
template<unsigned Tile>
TK_DEVICE_INLINE void prepareQuery256(Context &ctx) {
    stageKeyStep256<0, sm::KStage0, 57, 58>(ctx);
    wait(57);
    wait(58);
    loadKeyAllLanes256<Tile, 0, sm::KStage0>(ctx);
}

// D=256 QK TE: 384 x 256 (C64C) * 256 x 256 -> 384 x 256 (C32x16).
template<unsigned Bank>
TK_DEVICE_INLINE void queryKey256(Context &ctx, uint64_t query, uint64_t score) {
    using namespace tiiny::cmd;
    static_assert(Bank < 2);
    constexpr auto base = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        TensorShape<4, 48, 8, 12>::bits, {0, TensorStrides<32, 4, Consecutive::Channels>::bits},
        {0, TensorStrides<32, 256>::bits});
    uint64_t control = base.control | TensorCmd::bankBit(Bank);
    uint64_t feature = base.feature;
    uint64_t layout  = base.layout | TensorCmd::mapping(tiiny::cmd::Target::from(ctx).auto_map(false));
    uint64_t buffers = base.buffers;
    TensorCmd::setInput(query, control, feature);
    TensorCmd::setOutput(score, feature, buffers);
    TensorCmd::issue(control, feature, layout, base.shape, base.residual, buffers);
}

// D=256 PV TE: 384 x 1024 (C64C) * 1024 x 256 -> 384 x 256 (C32x16).
template<unsigned Head, uint64_t OutputBase>
TK_DEVICE_INLINE void multiplyValue256(Context &ctx) {
    using namespace tiiny::cmd;
    static_assert(Head < 4);
    constexpr uint64_t src = sm::ScoreBase + Head * 6144ULL;
    constexpr uint64_t dst = OutputBase + Head * sm::HeadOutputUnits;
    constexpr auto base    = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        TensorShape<16, 48, 8, 12>::bits, {src, TensorStrides<16, 128>::bits},
        {dst, TensorStrides<8, 64>::bits});
    uint64_t layout = base.layout | TensorCmd::mapping(tiiny::cmd::Target::from(ctx).auto_map(false));
    TensorCmd::issue(base.control | TensorCmd::bankBit(Head % 2), base.feature, layout, base.shape, base.residual,
                     base.buffers);
}

// 100% tile-local persistent V staging + WB loading for D=256 (zero cross-tile multicast!).
// Stage=true (left / solo): stages V head-by-head into sm::StagedV;
// Stage=false (right): reads persistent sm::StagedV directly into local WB with zero stageWeight.
template<unsigned Head, unsigned Index>
TK_DEVICE_INLINE void stageVStripe256(Context &ctx) {
    static_assert(Head < 4 && Index < 6);
    using Cmd               = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t src  = sm::VTrans + Head * sm::HeadKVUnits + Index * 768ULL;
    constexpr uint64_t dst  = sm::StagedV + Head * 4608ULL + (Index / 2) * 1536ULL + (Index % 2) * 768ULL;
    constexpr unsigned sig  = 200 + Index;
    constexpr unsigned rows = Index == 5 ? 64 : 192;
    tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src, dst, sig),
                            WeightTransfer::staged(rows), WeightTransfer::rows(rows), Cmd::buffers(src, dst));
}

template<unsigned Head, unsigned Tile, bool Stage>
struct PersistentVTransfer256 {
    static_assert(Head < 4 && Tile < 4);
    static constexpr unsigned Bank    = Head % 2;
    static constexpr unsigned Mask    = 1u << Tile;
    static constexpr unsigned First   = 59 + 48 * Bank + 12 * Tile;
    static constexpr unsigned Lane[4] = {0, 2, 1, 3};
    static constexpr unsigned Slot[3] = {0, 2, 1};

    static constexpr uint64_t base(unsigned pair) {
        return sm::StagedV + Head * 4608ULL + pair * 1536ULL;
    }

    template<unsigned Pair, unsigned Part>
    static TK_DEVICE_INLINE void load(Context &ctx) {
        constexpr uint64_t src  = base(Pair) + Part * 384ULL;
        constexpr unsigned done = First + 3 * Lane[Part] + Slot[Pair];
        constexpr auto route    = WeightBufferCmd::target(Bank, Lane[Part]);
        constexpr auto control  = WeightTransfer::control(src, Slot[Pair], done);
        constexpr auto shape    = WeightTransfer::rows(Pair == 2 && Part >= 2 ? 32 : 96);
        tiiny::dma::loadWeight<Mask>(ctx, route, control, shape, WeightBufferCmd::buffer(src));
    }

    template<unsigned Pair>
    static TK_DEVICE_INLINE void issuePair(Context &ctx) {
        if constexpr (Stage) {
            wait(200 + 2 * Pair);
            wait(200 + 2 * Pair + 1);
        }
        load<Pair, 0>(ctx);
        load<Pair, 1>(ctx);
        load<Pair, 2>(ctx);
        load<Pair, 3>(ctx);
    }

    static TK_DEVICE_INLINE void issue(Context &ctx) {
        if constexpr (Stage) {
            stageVStripe256<Head, 0>(ctx);
            stageVStripe256<Head, 1>(ctx);
            stageVStripe256<Head, 2>(ctx);
            stageVStripe256<Head, 3>(ctx);
            stageVStripe256<Head, 4>(ctx);
            stageVStripe256<Head, 5>(ctx);
        }
        issuePair<0>(ctx);
        issuePair<1>(ctx);
        issuePair<2>(ctx);
    }

    template<unsigned Pair>
    static TK_DEVICE_INLINE void waitPair() {
        wait(First + Slot[Pair]);
        wait(First + Slot[Pair] + 6);
        wait(First + Slot[Pair] + 3);
        wait(First + Slot[Pair] + 9);
    }

    static TK_DEVICE_INLINE void finish() {
        waitPair<0>();
        waitPair<1>();
        waitPair<2>();
    }
};

// Deferred-norm output state for D=256 (384 x 64 FP16 per tile per head = 3072 units).
namespace state {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;

constexpr uint64_t Output   = q384_layout::ResultBase;
constexpr uint64_t HeadSize = sm::HeadOutputUnits; // 3072 units
// 128C_local: H=12, W=2, C=128 (2048B), d1_stride=8 (128B), d3_stride=256 (4096B), axis=2
constexpr uint64_t Native128C = tiiny::cmd::Layout<{
    .h      = 12,
    .w      = 2,
    .c      = 128,
    .first  = 8,
    .second = 256,
    .axis   = tiiny::cmd::Consecutive::Width,
}>::bits;
// 4H32W_local: H=12, W=2, C=128 (2048B), d2_stride=128 (2048B), d3_stride=256 (4096B), axis=1
constexpr uint64_t LocalTransposed = tiiny::cmd::TensorLayout<12, 2, 128, 128, 256>::bits;

// Transposed local layout: 12 groups of 32 rows x 64 channels x (32 rows in 64B vector).
constexpr uint64_t InPlaceMatrix = VectorLayout<12, 64, 4, 4, 256>::bits;
constexpr uint64_t InPlaceWeight = VectorLayout<12, 64, 4, 0, 4>::bits;
constexpr uint64_t FlatHead      = VectorLayout<1, 1, HeadSize>::bits;

constexpr uint64_t prevAddr(unsigned head) {
    return sm::BroadcastVec + head * 96ULL;
}

constexpr uint64_t invAddr(unsigned head) {
    return sm::BroadcastVec + head * 96ULL + 48ULL;
}

template<unsigned FirstSig, unsigned Sender, unsigned Target>
TK_DEVICE_INLINE void sendVec96(Context &ctx) {
    static_assert(Sender < 4 && Target < 4);
    using Cmd                 = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t src    = sm::SoftmaxTempBegin; // online_softmax::PreviousWeight
    constexpr uint64_t dst    = sm::BroadcastVec + Sender * 96ULL;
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
    constexpr unsigned order[4][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}};
    sendVec96<FirstSig, Tile, order[Tile][0]>(ctx);
    sendVec96<FirstSig, Tile, order[Tile][1]>(ctx);
    sendVec96<FirstSig, Tile, order[Tile][2]>(ctx);
    sendVec96<FirstSig, Tile, order[Tile][3]>(ctx);
}

// ToTransposed=true: 128C -> LocalTransposed; ToTransposed=false: LocalTransposed -> 128C.
template<uint64_t Src, uint64_t Dst, unsigned Signal, bool ToTransposed>
TK_DEVICE_INLINE void localTransposeHead() {
    using Cmd                  = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t control = Cmd::addresses(Src, Dst) | Cmd::Fp16Layout | Cmd::Local | Signal;
    constexpr uint64_t outDesc = ToTransposed ? LocalTransposed : Native128C;
    constexpr uint64_t inDesc  = ToTransposed ? Native128C : LocalTransposed;
    tiiny::dma::issueTranspose(Cmd::Transpose, control, outDesc, inDesc, 0, 0, 0, Cmd::buffers(Src, Dst));
}

TK_DEVICE_INLINE void rescaleOutputAsync(bool enterTransposed) {
    if (enterTransposed) {
        localTransposeHead<Output + 0 * HeadSize, sm::TempD + 0 * HeadSize, 220, true>();
        localTransposeHead<Output + 1 * HeadSize, sm::TempD + 1 * HeadSize, 221, true>();
        localTransposeHead<Output + 2 * HeadSize, sm::TempD + 2 * HeadSize, 222, true>();
        localTransposeHead<Output + 3 * HeadSize, sm::TempD + 3 * HeadSize, 223, true>();
        wait(220);
        VectorCmd::binary<0>(VectorCmd::Mul, sm::TempD + 0 * HeadSize, prevAddr(0), Output + 0 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 430);
        wait(221);
        VectorCmd::binary<1>(VectorCmd::Mul, sm::TempD + 1 * HeadSize, prevAddr(1), Output + 1 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 431);
        wait(222);
        VectorCmd::binary<2>(VectorCmd::Mul, sm::TempD + 2 * HeadSize, prevAddr(2), Output + 2 * HeadSize,
                             InPlaceMatrix, InPlaceWeight, VectorCmd::FP16, VectorCmd::Sync | 432);
        wait(223);
        VectorCmd::binary<3>(VectorCmd::Mul, sm::TempD + 3 * HeadSize, prevAddr(3), Output + 3 * HeadSize,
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
    wait(430 + Head);
    localTransposeHead<sm::DeltaO + Head * HeadSize, sm::TempD + Head * HeadSize, 220 + Head, true>();
}

template<unsigned Head>
TK_DEVICE_INLINE void finishFuseHeadAsync(bool exitTransposed) {
    constexpr uint64_t outAddr = Output + Head * HeadSize;
    constexpr uint64_t tmpAddr = sm::TempD + Head * HeadSize;
    constexpr uint64_t inv     = invAddr(Head);
    wait(220 + Head);
    VectorCmd::binary<Head>(VectorCmd::Mul, tmpAddr, inv, tmpAddr, InPlaceMatrix, InPlaceWeight);
    if (exitTransposed) {
        VectorCmd::binary<Head>(VectorCmd::Add, outAddr, tmpAddr, tmpAddr, FlatHead, FlatHead);
        VectorCmd::saturate<Head>(tmpAddr, FlatHead, 214 + Head);
        wait(214 + Head);
        localTransposeHead<tmpAddr, outAddr, 224 + Head, false>();
    } else {
        VectorCmd::binary<Head>(VectorCmd::Add, outAddr, tmpAddr, outAddr, FlatHead, FlatHead);
        VectorCmd::saturate<Head>(outAddr, FlatHead, 214 + Head);
    }
}
} // namespace state

} // namespace d256
