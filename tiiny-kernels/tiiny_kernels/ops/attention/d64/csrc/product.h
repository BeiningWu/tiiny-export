#pragma once
// D=64 TE products (QK 384x64*64x1024, PV 384x1024*1024x64), K/V WB transfers, and 128C O state.
#include <tiiny/xh2/core/barrier.h>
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

namespace d64 {
using tiiny::sync::wait;
using tiiny::attention::WeightTransfer;
using tiiny::cmd::WeightBufferCmd;

using tiiny::attention::prepareZero;

// QK 64-key step transfers (direct from pre-staged KRawBase, zero per-step SM staging)
template<unsigned Tile, unsigned Bank, unsigned Lane, uint64_t KRawBase, unsigned Idx>
TK_DEVICE_INLINE void issueKeyLane64(Context &ctx) {
    static_assert(Tile < 4 && Bank < 2 && Lane < 8 && Idx < 16);
    constexpr unsigned owner = Lane / 2;
    constexpr unsigned sig   = 59 + Bank * 48 + Lane * 3;
    if constexpr (Tile == owner) {
        constexpr unsigned mask  = owner < 2 ? 5 : 10;
        constexpr uint64_t route = WeightBufferCmd::target(Bank, Lane % 4);
        constexpr bool local     = !(mask & (1u << Tile));
        constexpr uint64_t src   = KRawBase + Idx * 256ULL + (Lane % 2) * 128ULL;
        tiiny::dma::loadWeight<mask>(ctx, route, WeightTransfer::control(src, 0, sig, local),
                                     WeightTransfer::rows(32), WeightBufferCmd::buffer(src));
    }
}

template<unsigned Tile, unsigned Bank, unsigned Lane>
TK_DEVICE_INLINE void waitKeyLane64() {
    static_assert(Tile < 4 && Bank < 2 && Lane < 8);
    constexpr unsigned owner = Lane / 2;
    constexpr unsigned sig   = 59 + Bank * 48 + Lane * 3;
    if constexpr (Tile == owner || Tile % 2 == owner / 2) {
        wait(sig);
    }
}

template<unsigned Tile, unsigned Bank, uint64_t KRawBase, unsigned Idx>
TK_DEVICE_INLINE void loadKeyAllLanes64(Context &ctx) {
    issueKeyLane64<Tile, Bank, 0, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 1, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 2, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 3, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 4, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 5, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 6, KRawBase, Idx>(ctx);
    issueKeyLane64<Tile, Bank, 7, KRawBase, Idx>(ctx);
    waitKeyLane64<Tile, Bank, 0>();
    waitKeyLane64<Tile, Bank, 1>();
    waitKeyLane64<Tile, Bank, 2>();
    waitKeyLane64<Tile, Bank, 3>();
    waitKeyLane64<Tile, Bank, 4>();
    waitKeyLane64<Tile, Bank, 5>();
    waitKeyLane64<Tile, Bank, 6>();
    waitKeyLane64<Tile, Bank, 7>();
}

// D=64 QK TE: (Groups*32) x 64 (W64C) * 64 x 16 -> (Groups*32) x 16 (C32x16).
template<unsigned Bank, unsigned Groups = 12>
TK_DEVICE_INLINE void queryKey64(Context &ctx, uint64_t query, uint64_t score) {
    using namespace tiiny::cmd;
    static_assert(Bank < 2 && (Groups == 9 || Groups == 12));
    constexpr auto base = TensorCmd::encode<16, TensorInput::W64C, TensorOutput::C32x16>(
        TensorShape<1, Groups, 32, 16>::bits, {0, TensorStrides<32, 4, Consecutive::Channels>::bits},
        {0, TensorStrides<32, 1024>::bits});
    uint64_t control = base.control | TensorCmd::bankBit(Bank);
    uint64_t feature = base.feature;
    uint64_t layout  = base.layout | TensorCmd::mapping(tiiny::cmd::Target::from(ctx).auto_map(false));
    uint64_t buffers = base.buffers;
    TensorCmd::setInput(query, control, feature);
    TensorCmd::setOutput(score, feature, buffers);
    TensorCmd::issue(control, feature, layout, base.shape, base.residual, buffers);
}

// PV V pre-staging (once per 4-head group) + broadcast loadWeight from Tile 0 -> all 4 tiles' WB
template<uint64_t VTransBase, uint64_t DstVStaged>
TK_DEVICE_INLINE void stageAllVHeads64(Context &ctx) {
    using Cmd = tiiny::cmd::SmDmaCmd;
    for (unsigned h = 0; h < 4; ++h) {
        for (unsigned pair = 0; pair < 3; ++pair) {
            for (unsigned lane = 0; lane < 2; ++lane) {
                const unsigned idx  = pair * 2 + lane;
                const uint64_t src  = VTransBase + h * sm::HeadVUnits + idx * 768ULL;
                const uint64_t dst  = DstVStaged + h * 4608ULL + idx * 768ULL;
                const unsigned rows = idx == 5 ? 64 : 192;
                tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src, dst, (57ULL + lane)),
                                        WeightTransfer::staged(rows), WeightTransfer::rows(rows), Cmd::buffers(src, dst));
            }
            wait(57);
            wait(58);
        }
    }
}

template<unsigned Head, unsigned Tile, uint64_t VStagedBase>
struct ValueBroadcast64 {
    static_assert(Head < 4 && Tile < 4);
    static constexpr unsigned Bank    = Head % 2;
    static constexpr unsigned First   = 59 + Bank * 48;
    static constexpr unsigned Lane[4] = {0, 2, 1, 3};
    static constexpr unsigned Slot[3] = {0, 2, 1};

    template<unsigned Pair, unsigned Part>
    TK_DEVICE_INLINE static void load(Context &ctx) {
        constexpr uint64_t src  = VStagedBase + Head * 4608ULL + Pair * 1536ULL + Part * 384ULL;
        constexpr unsigned done = First + 3 * Lane[Part] + Slot[Pair];
        constexpr auto route    = WeightBufferCmd::target(Bank, Lane[Part]);
        constexpr auto control  = WeightTransfer::control(src, Slot[Pair], done);
        constexpr auto shape    = WeightTransfer::rows(Pair == 2 && Part >= 2 ? 32 : 96);
        tiiny::dma::loadWeight<15>(ctx, route, control, shape, WeightBufferCmd::buffer(src));
    }

    template<unsigned Pair>
    TK_DEVICE_INLINE static void issuePair(Context &ctx) {
        if constexpr (Tile == 0) {
            load<Pair, 0>(ctx);
            load<Pair, 1>(ctx);
            load<Pair, 2>(ctx);
            load<Pair, 3>(ctx);
        }
    }

    template<unsigned Pair>
    TK_DEVICE_INLINE static void waitPair() {
        wait(First + Slot[Pair]);
        wait(First + Slot[Pair] + 6);
        wait(First + Slot[Pair] + 3);
        wait(First + Slot[Pair] + 9);
    }

    TK_DEVICE_INLINE static void run(Context &ctx) {
        issuePair<0>(ctx);
        issuePair<1>(ctx);
        issuePair<2>(ctx);
        waitPair<0>();
        waitPair<1>();
        waitPair<2>();
    }
};

// D=64 PV TE: (Groups*32) x 1024 (C64C) * 1024 x 64 -> (Groups*32) x 64 (W_SPLIT 32C 16b).
template<unsigned Head, uint64_t OutputBase, unsigned Groups = 12>
TK_DEVICE_INLINE void multiplyValue64(Context &ctx) {
    using namespace tiiny::cmd;
    static_assert(Head < 4 && (Groups == 9 || Groups == 12));
    constexpr uint64_t src = sm::ScoreBase + Head * 6144ULL;
    constexpr uint64_t dst = OutputBase + Head * sm::HeadOUnits16W32C;
    constexpr auto base    = TensorCmd::encode<4, TensorInput::C64C, TensorOutput::W32x16>(
        TensorShape<16, Groups, 32, 16>::bits, {src, TensorStrides<16, 512>::bits},
        {dst, TensorStrides<32, 64>::bits});
    uint64_t layout = base.layout | TensorCmd::mapping(tiiny::cmd::Target::from(ctx).auto_map(false));
    TensorCmd::issue(base.control | TensorCmd::bankBit(Head % 2), base.feature, layout, base.shape, base.residual,
                     base.buffers);
}

// 16W32C -> 128C O layout conversion (distributes to Tiles 0 & 1)
template<unsigned TargetTile, uint64_t Src, uint64_t Dst, unsigned Sig>
TK_DEVICE_INLINE void sendOHalfPair(Context &ctx, unsigned currentTile) {
    static_assert(TargetTile < 2);
    using Cmd                    = tiiny::cmd::SmDmaCmd;
    const unsigned mask          = (currentTile == TargetTile) ? 0u : (1u << TargetTile);
    const auto target            = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{mask}, currentTile, ctx.corePhyId);
    const uint64_t route         = Cmd::route(target, 1ULL << ctx.chipId);
    const uint64_t control       = Cmd::addresses(Src, Dst) | Cmd::Fp16Layout | (mask ? Cmd::Remote : Cmd::Local) | Sig;
    constexpr uint64_t srcLayout = tiiny::cmd::Layout<{
        .h      = 48,
        .w      = 4,
        .c      = 4,
        .first  = 0,
        .second = 32,
        .axis   = tiiny::cmd::Consecutive::Width,
    }>::bits;
    tiiny::dma::issueCopy(route, control, tiiny::cmd::TensorLayout<48, 4, 4, 4, 64>::bits, srcLayout, Cmd::buffers(Src, Dst));
}

template<unsigned Tile, uint64_t Dst128C>
TK_DEVICE_INLINE void convertO16W32CTo128C(Context &ctx) {
    static_assert(Tile < 4);
    constexpr uint64_t tileDst01 = Dst128C + Tile * 16ULL; // 256B per tile step inside 1024B group
    constexpr uint64_t tileDst23 = Dst128C + 2 * sm::HeadOUnits128C + Tile * 16ULL;
    if constexpr (Tile % 2 == 0) {
        sendOHalfPair<0, sm::DeltaO + 0ULL, tileDst01, 210 + Tile>(ctx, Tile);
        sendOHalfPair<1, sm::DeltaO + 16ULL, tileDst01, 210 + Tile>(ctx, Tile);
        sendOHalfPair<0, sm::DeltaO + 1536ULL, tileDst23, 226 + Tile>(ctx, Tile);
        sendOHalfPair<1, sm::DeltaO + 1552ULL, tileDst23, 226 + Tile>(ctx, Tile);
    } else {
        sendOHalfPair<1, sm::DeltaO + 16ULL, tileDst01, 210 + Tile>(ctx, Tile);
        sendOHalfPair<0, sm::DeltaO + 0ULL, tileDst01, 210 + Tile>(ctx, Tile);
        sendOHalfPair<1, sm::DeltaO + 1552ULL, tileDst23, 226 + Tile>(ctx, Tile);
        sendOHalfPair<0, sm::DeltaO + 1536ULL, tileDst23, 226 + Tile>(ctx, Tile);
    }
    if constexpr (Tile < 2) {
        tiiny::sync::waitAll<210, 4>();
        tiiny::sync::waitAll<226, 4>();
    }
    // Both receivers must finish before the local transpose can reuse DeltaO.
    tiiny::sync::command_barrier_4t(ctx);
}

// Deferred-norm online O rescaling + accumulation on Tiles 0 & 1 (zero RVV)
template<unsigned Sender, unsigned Target>
TK_DEVICE_INLINE void sendVec96(Context &ctx) {
    static_assert(Sender < 4 && Target < 2);
    using Cmd                 = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t src    = sm::SoftmaxTempBegin; // online_softmax PreviousWeight (48) + InvSum (48)
    constexpr uint64_t dst    = sm::BroadcastVec + Sender * 96ULL;
    constexpr unsigned mask   = (Target == Sender) ? 0u : (1u << Target);
    constexpr unsigned done   = 210 + Sender;
    constexpr uint64_t layout = tiiny::cmd::linearLayout(96); // H=1, W=1, C=96 units (1536B)
    const auto target         = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{mask}, ctx.tileId, ctx.corePhyId);
    const uint64_t route      = Cmd::route(target, 1ULL << ctx.chipId);
    const uint64_t control    = Cmd::addresses(src, dst) | (mask ? Cmd::Remote : Cmd::Local) | done;
    tiiny::dma::issueCopy(route, control, layout, layout, Cmd::buffers(src, dst));
}

template<unsigned Tile>
TK_DEVICE_INLINE void broadcastAllVec96(Context &ctx) {
    static_assert(Tile < 4);
    if constexpr (Tile == 0) {
        sendVec96<0, 0>(ctx);
        sendVec96<0, 1>(ctx);
    } else if constexpr (Tile == 1) {
        sendVec96<1, 1>(ctx);
        sendVec96<1, 0>(ctx);
    } else if constexpr (Tile == 2) {
        sendVec96<2, 0>(ctx);
        sendVec96<2, 1>(ctx);
    } else {
        sendVec96<3, 1>(ctx);
        sendVec96<3, 0>(ctx);
    }
    if constexpr (Tile < 2) {
        tiiny::sync::waitAll<210, 4>();
    }
    tiiny::sync::command_barrier_4t(ctx);
}

template<unsigned Tile, unsigned Groups = 12>
TK_DEVICE_INLINE void startOTrans() {
    static_assert(Tile < 4 && (Groups == 9 || Groups == 12));
    if constexpr (Tile < 2) {
        using tiiny::cmd::SmDmaCmd;
        constexpr uint64_t Native128C_G = tiiny::cmd::Fp16Transpose32x32<Groups>::native;
        constexpr uint64_t LocalTrans_G = tiiny::cmd::Fp16Transpose32x32<Groups>::trans;
        for (unsigned h = 0; h < 4; ++h) {
            const uint64_t oSrc = sm::OResult + h * sm::HeadOUnits128C;
            const uint64_t oDst = sm::OTrans + h * sm::HeadOUnits128C;
            tiiny::dma::issueTranspose(SmDmaCmd::Transpose, SmDmaCmd::addresses(oSrc, oDst) | SmDmaCmd::Fp16Layout | SmDmaCmd::Local | (220ULL + h),
                                       LocalTrans_G, Native128C_G, 0, 0, 0, SmDmaCmd::buffers(oSrc, oDst));
        }
    }
}

template<unsigned Tile, unsigned Groups = 12>
TK_DEVICE_INLINE void startORescale() {
    static_assert(Tile < 4 && (Groups == 9 || Groups == 12));
    if constexpr (Tile < 2) {
        using tiiny::cmd::VectorCmd;
        using tiiny::cmd::VectorLayout;
        wait(220);
        wait(221);
        wait(222);
        wait(223);
        constexpr uint64_t matLayout = VectorLayout<Groups, 32, 4, 4, 128>::bits;
        constexpr uint64_t vecLayout = VectorLayout<Groups, 32, 4, 0, 4>::bits;
        for (unsigned h = 0; h < 4; ++h) {
            const uint64_t tAddr    = sm::OTrans + h * sm::HeadOUnits128C;
            const uint64_t prevAddr = sm::BroadcastVec + h * 96ULL;
            if (h == 0) {
                VectorCmd::binary<0>(VectorCmd::Mul, tAddr, prevAddr, tAddr, matLayout, vecLayout, VectorCmd::FP16, VectorCmd::Sync | 430);
            } else if (h == 1) {
                VectorCmd::binary<1>(VectorCmd::Mul, tAddr, prevAddr, tAddr, matLayout, vecLayout, VectorCmd::FP16, VectorCmd::Sync | 431);
            } else if (h == 2) {
                VectorCmd::binary<2>(VectorCmd::Mul, tAddr, prevAddr, tAddr, matLayout, vecLayout, VectorCmd::FP16, VectorCmd::Sync | 432);
            } else {
                VectorCmd::binary<3>(VectorCmd::Mul, tAddr, prevAddr, tAddr, matLayout, vecLayout, VectorCmd::FP16, VectorCmd::Sync | 433);
            }
        }
    }
}

template<unsigned Tile, unsigned Groups = 12>
TK_DEVICE_INLINE void finishOAccumulate128C(Context &ctx, bool applyInvSum) {
    static_assert(Tile < 4 && (Groups == 9 || Groups == 12));
    using tiiny::cmd::SmDmaCmd;
    using tiiny::cmd::VectorCmd;
    using tiiny::cmd::VectorLayout;

    convertO16W32CTo128C<Tile, sm::Scratch128C>(ctx);

    if constexpr (Tile < 2) {
        constexpr uint64_t Native128C_G = tiiny::cmd::Fp16Transpose32x32<Groups>::native;
        constexpr uint64_t LocalTrans_G = tiiny::cmd::Fp16Transpose32x32<Groups>::trans;
        for (unsigned h = 0; h < 4; ++h) {
            const uint64_t dSrc = sm::Scratch128C + h * sm::HeadOUnits128C;
            const uint64_t dDst = sm::DeltaO + h * sm::HeadOUnits128C;
            tiiny::dma::issueTranspose(SmDmaCmd::Transpose, SmDmaCmd::addresses(dSrc, dDst) | SmDmaCmd::Fp16Layout | SmDmaCmd::Local | (224ULL + h),
                                       LocalTrans_G, Native128C_G, 0, 0, 0, SmDmaCmd::buffers(dSrc, dDst));
        }
        wait(224);
        wait(225);
        wait(226);
        wait(227);
        wait(430);
        wait(431);
        wait(432);
        wait(433);

        constexpr uint64_t matLayout  = VectorLayout<Groups, 32, 4, 4, 128>::bits;
        constexpr uint64_t vecLayout  = VectorLayout<Groups, 32, 4, 0, 4>::bits;
        constexpr uint64_t flatLayout = VectorLayout<1, 1, Groups * 128>::bits;

        for (unsigned h = 0; h < 4; ++h) {
            const uint64_t tAddr   = sm::OTrans + h * sm::HeadOUnits128C;
            const uint64_t dAddr   = sm::DeltaO + h * sm::HeadOUnits128C;
            const uint64_t invAddr = sm::BroadcastVec + h * 96ULL + 48ULL;
            if (h == 0) {
                if (applyInvSum) {
                    VectorCmd::binary<0>(VectorCmd::Mul, dAddr, invAddr, dAddr, matLayout, vecLayout);
                }
                VectorCmd::binary<0>(VectorCmd::Add, tAddr, dAddr, tAddr, flatLayout, flatLayout);
                VectorCmd::saturate<0>(tAddr, flatLayout, 230);
            } else if (h == 1) {
                if (applyInvSum) {
                    VectorCmd::binary<1>(VectorCmd::Mul, dAddr, invAddr, dAddr, matLayout, vecLayout);
                }
                VectorCmd::binary<1>(VectorCmd::Add, tAddr, dAddr, tAddr, flatLayout, flatLayout);
                VectorCmd::saturate<1>(tAddr, flatLayout, 231);
            } else if (h == 2) {
                if (applyInvSum) {
                    VectorCmd::binary<2>(VectorCmd::Mul, dAddr, invAddr, dAddr, matLayout, vecLayout);
                }
                VectorCmd::binary<2>(VectorCmd::Add, tAddr, dAddr, tAddr, flatLayout, flatLayout);
                VectorCmd::saturate<2>(tAddr, flatLayout, 232);
            } else {
                if (applyInvSum) {
                    VectorCmd::binary<3>(VectorCmd::Mul, dAddr, invAddr, dAddr, matLayout, vecLayout);
                }
                VectorCmd::binary<3>(VectorCmd::Add, tAddr, dAddr, tAddr, flatLayout, flatLayout);
                VectorCmd::saturate<3>(tAddr, flatLayout, 233);
            }
        }
        wait(230);
        wait(231);
        wait(232);
        wait(233);

        for (unsigned h = 0; h < 4; ++h) {
            const uint64_t src = sm::OTrans + h * sm::HeadOUnits128C;
            const uint64_t dst = sm::OResult + h * sm::HeadOUnits128C;
            tiiny::dma::issueTranspose(SmDmaCmd::Transpose, SmDmaCmd::addresses(src, dst) | SmDmaCmd::Fp16Layout | SmDmaCmd::Local | (220ULL + h),
                                       Native128C_G, LocalTrans_G, 0, 0, 0, SmDmaCmd::buffers(src, dst));
        }
        wait(220);
        wait(221);
        wait(222);
        wait(223);
    }
    alignCore(ctx);
}

} // namespace d64
