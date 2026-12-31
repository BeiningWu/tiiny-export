// Pure-C++ device primitives for resident-KV D=128 Q384xKV1024 cross-attention.
#include <tiiny/xh2/core/device.h>

#include "cross128_config_gen.h"
#include "layout.h"

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/core/route_load.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/exchange.h>
#include <tiiny/xh2/mem/hmfp8.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/transpose.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

// Reuse shared D=128 Q384xKV1024 primitives (score_dma, pv pack/transpose/exchange, tile_sync, TE cmds).
constexpr unsigned QueryRows = cross128::QueryRows;
#include "../../weight_transfer.h"
#include "../../q384/product.h"
#include "../../q384/score_dma.h"
#include "../../q384/tile_sync.h"
#include "../../tiled/packing.h"
#include "../../tiled/probability.h"
#include "../../tiled/tensor.h"

namespace cross128 {
using tiiny::cmd::SmDmaCmd;
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;
using tiiny::sync::wait;
using tiiny::attention::WeightTransfer;
using tiiny::cmd::WeightBufferCmd;

TK_DEVICE_INLINE void alignCore(Context &ctx) {
    device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
}

// Once-per-head-group K and V staging into resident sm::StagedK and sm::StagedV
template<unsigned Tile, unsigned Receiver>
TK_DEVICE_INLINE void transposeValueHead(uint64_t src) {
    static_assert(Tile < 4 && Receiver < 2);
    constexpr uint64_t dst   = sm::VScratch + Tile * 1024ULL;
    constexpr uint64_t route = Tile == Receiver ? SmDmaCmd::Local : SmDmaCmd::Remote;
    const uint64_t control   = SmDmaCmd::addresses(src, dst) | route | (210ULL + Tile);
    const uint64_t buffers   = SmDmaCmd::buffers(src, dst);
    tiiny::dma::issueTranspose(Tile == Receiver ? SmDmaCmd::Transpose : SmDmaCmd::RemoteTranspose, control, tiiny::cmd::TensorLayout<4, 64, 4, 4, 256>::bits,
                               tiiny::cmd::TensorLayout<4, 64, 4, 16, 4>::bits, 0, Receiver, 0, buffers);
}

template<unsigned Tile, unsigned Bank, unsigned Lane, uint64_t StagedBase>
TK_DEVICE_INLINE void loadKeyLane(Context &ctx) {
    constexpr unsigned owner  = Lane / 2;
    constexpr unsigned signal = 59 + Bank * 48 + Lane * 3;
    if constexpr (Tile == owner) {
        constexpr unsigned mask  = owner < 2 ? 5 : 10;
        constexpr uint64_t src   = StagedBase + (Lane % 2) * 384ULL;
        constexpr uint64_t route = WeightBufferCmd::target(Bank, Lane % 4);
        constexpr bool local     = !(mask & (1u << Tile));
        tiiny::dma::loadWeight<mask>(ctx, route, WeightTransfer::control(src, 0, signal, local),
                                     WeightTransfer::rows(64), WeightBufferCmd::buffer(src));
    }
    if constexpr (Tile == owner || Tile % 2 == owner / 2) {
        wait(signal);
    }
}

template<unsigned Tile, unsigned Bank, uint64_t StagedBase>
TK_DEVICE_INLINE void loadKeyLanes(Context &ctx) {
    loadKeyLane<Tile, Bank, 0, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 1, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 2, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 3, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 4, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 5, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 6, StagedBase>(ctx);
    loadKeyLane<Tile, Bank, 7, StagedBase>(ctx);
}

template<unsigned Tile>
TK_DEVICE_INLINE void prepareKvTile(Context &ctx, uint64_t kGmAddr, uint64_t vGmAddr) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    alignCore(ctx);
    // 1. Load 4 heads of K_txt (131,072B each) into sm::KRaw.
    for (unsigned h = 0; h < 4; ++h) {
        if constexpr (Tile == 0) {
            tiiny::dma::load_distributed<64>(ctx, tiiny::cmd::Bytes{kGmAddr + uint64_t(h) * HeadKVBytes}, tiiny::cmd::SmWord{sm::KRaw + uint64_t(h) * 2048ULL}, tiiny::cmd::TensorLayout<128, 4, 16, 512, 4>::bits, 0, tiiny::cmd::gmExtent(HeadKVBytes), 210);
        }
        wait(210);
        alignCore(ctx);
    }
    // 2. Load all 4 heads of V_txt (524,288B) into sm::VRaw while staging all 16 K stripes -> sm::StagedK.
    if constexpr (Tile == 0) {
        tiiny::dma::load_distributed<64>(ctx, tiiny::cmd::Bytes{vGmAddr}, tiiny::cmd::SmWord{sm::VRaw}, tiiny::cmd::TensorLayout<1, 2048, 16, 4>::bits, 0, tiiny::cmd::gmExtent(4 * HeadKVBytes), 210);
    }
    for (unsigned idx = 0; idx < 16; ++idx) {
        const uint64_t src = sm::KRaw + uint64_t(idx) * 512ULL;
        const uint64_t dst = sm::StagedK + uint64_t(idx) * 768ULL;
        tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src, dst, 57),
                                WeightTransfer::staged(128), WeightTransfer::rows(128), SmDmaCmd::buffers(src, dst));
        wait(57);
    }
    wait(210);
    alignCore(ctx);

    // 3. Transpose, gather, and stage each of the 4 heads of V_txt into resident sm::StagedV (Tiles 0..1).
    for (unsigned h = 0; h < 4; ++h) {
        const uint64_t headSrc = sm::VRaw + uint64_t(h) * 2048ULL;
        transposeValueHead<Tile, Tile % 2>(headSrc + (Tile % 2) * 1024ULL);
        transposeValueHead<Tile, 1 - (Tile % 2)>(headSrc + (1 - (Tile % 2)) * 1024ULL);
        tile_sync::Exchange<{.tile = Tile, .first = 210, .receivers = 2}>::run(ctx);
        if constexpr (Tile < 2) {
            for (unsigned lane = 0; lane < 4; ++lane) {
                product::gatherValue(ctx, sm::VScratch + uint64_t(lane) * 1024ULL, sm::VHeadBuf + uint64_t(lane) * 256ULL);
                wait(218);
            }
            for (unsigned idx = 0; idx < 6; ++idx) {
                const uint64_t src  = sm::VHeadBuf + uint64_t(idx) * 768ULL;
                const uint64_t dst  = sm::StagedV + uint64_t(h) * 4608ULL + uint64_t(idx) * 768ULL;
                const unsigned rows = idx == 5 ? 64 : 192;
                tiiny::dma::stageWeight(ctx, WeightTransfer::stage_control(src, dst, (200ULL + idx)),
                                        WeightTransfer::staged(rows), WeightTransfer::rows(rows), SmDmaCmd::buffers(src, dst));
            }
            wait(200);
            wait(201);
            wait(202);
            wait(203);
            wait(204);
            wait(205);
        }
        alignCore(ctx);
    }

    // 4. Preload K stripe 0 into WB Bank 0 so the first Q384 window starts QK immediately.
    loadKeyLanes<Tile, 0, sm::StagedK>(ctx);
    alignCore(ctx);
}

// Per-window Q pack + Resident-K QK + Overlapped Mask & Score DMA
template<unsigned Half>
TK_DEVICE_INLINE void packQueryHalf() {
    static_assert(Half < 2);
    constexpr uint64_t src       = sm::QFp16 + Half * 3072ULL;
    constexpr uint64_t dst       = sm::QHmfp8 + Half * 1536ULL;
    constexpr uint64_t outLayout = tiiny::cmd::Layout<{
        .h      = 48,
        .w      = 4,
        .c      = 8,
        .first  = 16,
        .second = 32,
        .axis   = tiiny::cmd::Consecutive::Width,
    }>::bits;
    constexpr uint64_t inLayout  = tiiny::cmd::Layout<{
        .h      = 48,
        .w      = 4,
        .c      = 16,
        .first  = 16,
        .second = 64,
        .axis   = tiiny::cmd::Consecutive::Width,
    }>::bits;
    tiiny::vector::issueSplit<Half * 2>(VectorCmd::Pack,
                                        (VectorCmd::Packed | (VectorCmd::Sync | (211 + Half))) | VectorCmd::addresses(src, dst),
                                        outLayout, inLayout, VectorCmd::buffers(src, dst));
}

template<unsigned Head, unsigned Signal>
TK_DEVICE_INLINE void addMaskAndSaturate() {
    static_assert(Head < 4 && (Signal == 227 || Signal == 231));
    constexpr uint64_t base      = sm::ScoreBase + Head * 12288ULL;
    constexpr uint64_t shape     = VectorLayout<1, 384, 32, 32>::bits;
    constexpr uint64_t maskShape = VectorLayout<1, 384, 32>::bits;
    VectorCmd::binary<Head>(VectorCmd::Add, base, sm::MaskRes, base, shape, maskShape);
    VectorCmd::saturate<Head>(base, shape, Signal + Head);
}

template<unsigned Tile, bool Stream, unsigned Idx>
TK_DEVICE_INLINE void qkStepResident(Context &ctx) {
    static_assert(Idx >= 1 && Idx < 16);
    constexpr unsigned bank  = Idx & 1;
    constexpr unsigned head  = Idx / 4;
    constexpr unsigned sub   = Idx % 4;
    constexpr uint64_t query = sm::QHmfp8 + head * sm::HeadQueryUnits;
    constexpr uint64_t score = sm::ScoreBase + head * 12288ULL + sub * 8ULL;

    // Heads 2..3 pack overlaps with Heads 0..1 QK; drain before Head 2 starts.
    if constexpr (Idx == 8) {
        wait(212);
    }
    loadKeyLanes<Tile, bank, sm::StagedK + Idx * 768ULL>(ctx);
    wait(7);
    product::queryKey<bank>(tiiny::cmd::Target::from(ctx).auto_map(false), query, score);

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
    } else {
        // Overlap two-pass saturating mask clamp on VP[h] and score_dma of completed head h with QK of head h+1.
        if constexpr (Idx == 4) {
            addMaskAndSaturate<0, 227>();
        }
        if constexpr (Idx == 5) {
            wait(227);
            addMaskAndSaturate<0, 231>();
        }
        if constexpr (Idx == 6) {
            wait(231);
            score_dma::streamed<Tile, 0>();
        }
        if constexpr (Idx == 8) {
            addMaskAndSaturate<1, 227>();
        }
        if constexpr (Idx == 9) {
            wait(228);
            addMaskAndSaturate<1, 231>();
        }
        if constexpr (Idx == 10) {
            wait(232);
            score_dma::streamed<Tile, 1>();
        }
        if constexpr (Idx == 12) {
            addMaskAndSaturate<2, 227>();
        }
        if constexpr (Idx == 13) {
            wait(229);
            addMaskAndSaturate<2, 231>();
        }
        if constexpr (Idx == 14) {
            wait(233);
            score_dma::streamed<Tile, 2>();
        }
    }
}

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void runAllQKResident(Context &ctx) {
    // K stripe 0 is already loaded in WB Bank 0 (from prepareKv or previous window's PV Head 3).
    packQueryHalf<0>();
    packQueryHalf<1>();
    wait(211);
    product::queryKey<0>(tiiny::cmd::Target::from(ctx).auto_map(false), sm::QHmfp8, sm::ScoreBase);
    qkStepResident<Tile, Stream, 1>(ctx);
    qkStepResident<Tile, Stream, 2>(ctx);
    qkStepResident<Tile, Stream, 3>(ctx);
    qkStepResident<Tile, Stream, 4>(ctx);
    qkStepResident<Tile, Stream, 5>(ctx);
    qkStepResident<Tile, Stream, 6>(ctx);
    qkStepResident<Tile, Stream, 7>(ctx);
    qkStepResident<Tile, Stream, 8>(ctx);
    qkStepResident<Tile, Stream, 9>(ctx);
    qkStepResident<Tile, Stream, 10>(ctx);
    qkStepResident<Tile, Stream, 11>(ctx);
    qkStepResident<Tile, Stream, 12>(ctx);
    qkStepResident<Tile, Stream, 13>(ctx);
    qkStepResident<Tile, Stream, 14>(ctx);
    qkStepResident<Tile, Stream, 15>(ctx);
    wait(7);

    if constexpr (!Stream) {
        addMaskAndSaturate<3, 227>();
        wait(230);
        addMaskAndSaturate<3, 231>();
        wait(234);
    }
    score_dma::streamed<Tile, 3>();
}

// Single-block deferred-norm Softmax (no P*inv_sum, no online-softmax state)
template<unsigned Group, unsigned VP, unsigned Signal>
TK_DEVICE_INLINE void maxRowGroup() {
    static_assert(Group < 12 && VP < 4 && Signal < 512);
    constexpr uint64_t src        = Group * 4096ULL;
    constexpr uint64_t dst        = sm::Max + Group * 4ULL;
    constexpr uint64_t completion = Signal ? VectorCmd::Sync | Signal : 0;
    constexpr uint64_t control    = VectorCmd::addresses(src, dst) | VectorCmd::Input | completion;
    constexpr uint64_t buffers    = VectorCmd::buffers(src, dst);
    tiiny::vector::issueSplit<VP>(VectorCmd::Maximum, control, VectorLayout<1, 1024, 4, 4>::bits, buffers, 0);
}

template<unsigned VP>
TK_DEVICE_INLINE void shiftToExpBuf(unsigned s, unsigned signal) {
    constexpr uint64_t singleStripe    = VectorLayout<1, 1024, 4, 4, 0>::bits;
    constexpr uint64_t singleBroadcast = VectorLayout<1, 1024, 4, 0, 0>::bits;
    const uint64_t src                 = s * 4096ULL;
    const uint64_t dst                 = sm::ScoreBase + src;
    VectorCmd::binary<VP>(VectorCmd::Sub, src, sm::Max + s * 4ULL, dst, singleStripe, singleBroadcast, VectorCmd::FP16,
                          VectorCmd::Sync | signal);
}

TK_DEVICE_INLINE void nlExpToZero(unsigned s, uint64_t signal) {
    const uint64_t out = s * 4096ULL;
    const uint64_t in  = sm::ScoreBase + out;
    tiiny::nl::apply_grouped(in, out, 1024, signal);
}

template<unsigned VP, bool Last>
TK_DEVICE_INLINE void vpSumRow(unsigned row) {
    const uint64_t src = row * 4096ULL;
    const uint64_t dst = sm::Total + row * 4ULL;
    uint64_t control   = VectorCmd::FP16 | VectorCmd::addresses(src, dst);
    if constexpr (Last) {
        control |= VectorCmd::Sync | (211 + VP);
    }
    tiiny::vector::issue<VP>(VectorCmd::Sum, control, VectorLayout<1, 1, 4>::bits, VectorLayout<1, 1024, 4, 4>::bits,
                             VectorCmd::buffers(src, dst));
}

template<unsigned VP>
TK_DEVICE_INLINE void mulNormRow(unsigned s, unsigned signal) {
    constexpr uint64_t singleStripe    = VectorLayout<1, 1024, 4, 4, 0>::bits;
    constexpr uint64_t singleBroadcast = VectorLayout<1, 1024, 4, 0, 0>::bits;
    const uint64_t addr                = s * 4096ULL;
    VectorCmd::binary<VP>(VectorCmd::Mul, addr, sm::InvSumLocal + s * 4ULL, addr, singleStripe, singleBroadcast,
                          VectorCmd::FP16, signal ? VectorCmd::Sync | signal : 0ULL);
}

template<unsigned Tile>
TK_DEVICE_INLINE void runSingleBlockSoftmax(Context &ctx) {
    // 1. Wait for all 4 tiles' score_dma into [0x00000..0x0c000), launch row_max into sm::Max.
    wait(235);
    wait(236);
    wait(237);
    wait(238);
    maxRowGroup<0, 0, 0>();
    maxRowGroup<3, 1, 0>();
    maxRowGroup<6, 2, 0>();
    maxRowGroup<9, 3, 0>();
    maxRowGroup<1, 0, 0>();
    maxRowGroup<4, 1, 0>();
    maxRowGroup<7, 2, 0>();
    maxRowGroup<10, 3, 0>();
    maxRowGroup<2, 0, 231>();
    maxRowGroup<5, 1, 232>();
    maxRowGroup<8, 2, 233>();
    maxRowGroup<11, 3, 234>();

    // Release all senders' [0x0c000..0x18000) before shiftToExpBuf overwrites it.
    alignCore(ctx);
    tile_sync::acknowledge<Tile, 4, 214, 1>(ctx);
    tile_sync::acknowledge<Tile, 4, 214, 2>(ctx);
    tile_sync::acknowledge<Tile, 4, 214, 3>(ctx);
    wait(231);
    wait(232);
    wait(233);
    wait(234);

    // 2. Pipelined shift -> NL exp -> overlapped pv::transpose<0,1> + vpSumRow (LUT already loaded).
    shiftToExpBuf<0>(0, 215);
    shiftToExpBuf<1>(1, 216);
    shiftToExpBuf<2>(2, 217);
    shiftToExpBuf<3>(3, 218);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, 227);
    wait(220);
    nlExpToZero(5, 255);
    shiftToExpBuf<1>(9, 228);
    wait(221);
    nlExpToZero(6, 256);
    shiftToExpBuf<2>(10, 229);
    wait(222);
    nlExpToZero(7, 257);
    shiftToExpBuf<3>(11, 230);

    wait(227);
    nlExpToZero(8, 258);
    wait(228);
    nlExpToZero(9, 259);
    wait(229);
    nlExpToZero(10, 260);
    wait(230);
    nlExpToZero(11, 261);

    wait(250);
    vpSumRow<0, false>(0);
    wait(251);
    vpSumRow<1, false>(1);
    wait(252);
    vpSumRow<2, false>(2);
    wait(253);
    vpSumRow<3, false>(3);

    wait(254);
    vpSumRow<0, false>(4);
    wait(255);
    vpSumRow<1, false>(5);
    wait(256);
    vpSumRow<2, false>(6);
    wait(257);
    vpSumRow<3, false>(7);

    wait(258);
    vpSumRow<0, true>(8);
    wait(259);
    vpSumRow<1, true>(9);
    wait(260);
    vpSumRow<2, true>(10);
    wait(261);
    vpSumRow<3, true>(11);
    wait(211);
    wait(212);
    wait(213);
    wait(214);

    // 3. Reciprocal(Total) -> InvSumLocal, normalize exp(S-Max) in-place across 4 VPs, overlap pv::transpose<0,1>.
    constexpr uint64_t rows = VectorLayout<1, 1, 48>::bits;
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal,
                                 VectorCmd::FP16 | VectorCmd::addresses(sm::Total, sm::InvSumLocal), rows, rows,
                                 VectorCmd::buffers(sm::Total, sm::InvSumLocal));
    VectorCmd::saturate<0>(sm::InvSumLocal, rows, 216);
    wait(216);

    // Issue 3 round-robin passes so rows 0..127 complete first and pv::transpose<0,1> overlaps rows 128..383.
    mulNormRow<0>(0, 219);
    mulNormRow<1>(1, 220);
    mulNormRow<2>(2, 221);
    mulNormRow<3>(3, 222);
    mulNormRow<0>(4, 0);
    mulNormRow<1>(5, 0);
    mulNormRow<2>(6, 0);
    mulNormRow<3>(7, 0);
    mulNormRow<0>(8, 227);
    mulNormRow<1>(9, 228);
    mulNormRow<2>(10, 229);
    mulNormRow<3>(11, 230);
    wait(219);
    wait(220);
    pv::transpose<0>();
    wait(221);
    wait(222);
    pv::transpose<1>();
    wait(227);
    wait(228);
    wait(229);
    wait(230);
}

// P pack + exchange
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
TK_DEVICE_INLINE void exchangeProb(Context &ctx) {
    pv::exchange<Stripe, Tile>(ctx);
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
TK_DEVICE_INLINE void packAndExchangeProb(Context &ctx) {
    packProb<0>();
    packProb<1>();
    alignCore(ctx);
    exchangeProb<Tile, 0>(ctx);
    exchangeProb<Tile, 1>(ctx);
    exchangeProb<Tile, 2>(ctx);
    exchangeProb<Tile, 3>(ctx);
    exchangeProb<Tile, 4>(ctx);
    exchangeProb<Tile, 5>(ctx);
}

// Resident-V PV + Next-Window K0 Preload
template<unsigned Head, unsigned Sender>
struct ResidentVLoad {
    static_assert(Head < 4 && Sender < 2);
    static constexpr unsigned Bank    = Head % 2;
    static constexpr unsigned Mask    = Sender ? 10 : 5;
    static constexpr unsigned First   = 59 + 48 * Bank + 12 * Sender;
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
        load<Pair, 0>(ctx);
        load<Pair, 1>(ctx);
        load<Pair, 2>(ctx);
        load<Pair, 3>(ctx);
    }

    static TK_DEVICE_INLINE void issue(Context &ctx) {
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

template<unsigned Head, unsigned Tile>
TK_DEVICE_INLINE void loadResidentV(Context &ctx) {
    using Loader = ResidentVLoad<Head, Tile % 2>;
    if constexpr (Tile < 2) {
        Loader::issue(ctx);
    }
    Loader::finish();
}

template<unsigned Tile>
TK_DEVICE_INLINE void runResidentPV(Context &ctx, bool preloadNextK) {
    alignCore(ctx);
    // Head 0 (Bank 0)
    loadResidentV<0, Tile>(ctx);
    product::multiplyValue<0, false, sm::O>(ctx);

    // Head 1 (Bank 1)
    loadResidentV<1, Tile>(ctx);
    wait(7);
    product::multiplyValue<1, false, sm::O>(ctx);

    // Head 2 (Bank 0) — alignCore ensures all 4 tiles finished Head 0 TE on Bank 0 before reloading Bank 0.
    alignCore(ctx);
    loadResidentV<2, Tile>(ctx);
    wait(7);
    product::multiplyValue<2, false, sm::O>(ctx);

    // Head 3 (Bank 1) — alignCore ensures all 4 tiles finished Head 1 TE on Bank 1 before reloading Bank 1.
    alignCore(ctx);
    loadResidentV<3, Tile>(ctx);
    wait(7);
    if (preloadNextK) {
        alignCore(ctx);
    }
    product::multiplyValue<3, false, sm::O>(ctx);
    if (preloadNextK) {
        loadKeyLanes<Tile, 0, sm::StagedK>(ctx);
    }
    wait(7);
}

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void runWindowTile(Context &ctx, bool preloadNextK) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    runAllQKResident<Tile, Stream>(ctx);
    runSingleBlockSoftmax<Tile>(ctx);
    packAndExchangeProb<Tile>(ctx);
    runResidentPV<Tile>(ctx, preloadNextK);
}

} // namespace cross128

// Exported device entry points called by entry.cpp
TK_DEVICE void cross128_init(Context &ctx, uint64_t maskGmAddr, bool allZeroMask) {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    cross128::alignCore(ctx);
    tiiny::nl::loadTable(ctx);
    tiiny::sync::wait(210);
    product::prepareZero<0>(ctx);
    product::prepareZero<1>(ctx);
    if (!allZeroMask) {
        if (ctx.tileId == 0) {
            tiiny::dma::load_distributed<64>(ctx, tiiny::cmd::Bytes{maskGmAddr}, tiiny::cmd::SmWord{cross128::sm::MaskRes}, tiiny::cmd::TensorLayout<1, 8, 16, 4>::bits, 0, tiiny::cmd::gmExtent(cross128::KVLength * 2), 226);
        }
        tiiny::sync::wait(226);
    }
    cross128::alignCore(ctx);
}

TK_DEVICE void cross128_prepare_kv(Context &ctx, uint64_t kGmAddr, uint64_t vGmAddr) {
    switch (ctx.tileId) {
    case 0:
        cross128::prepareKvTile<0>(ctx, kGmAddr, vGmAddr);
        break;
    case 1:
        cross128::prepareKvTile<1>(ctx, kGmAddr, vGmAddr);
        break;
    case 2:
        cross128::prepareKvTile<2>(ctx, kGmAddr, vGmAddr);
        break;
    case 3:
        cross128::prepareKvTile<3>(ctx, kGmAddr, vGmAddr);
        break;
    }
}

TK_DEVICE void cross128_window_masked(Context &ctx, bool preloadNextK) {
    switch (ctx.tileId) {
    case 0:
        cross128::runWindowTile<0, false>(ctx, preloadNextK);
        break;
    case 1:
        cross128::runWindowTile<1, false>(ctx, preloadNextK);
        break;
    case 2:
        cross128::runWindowTile<2, false>(ctx, preloadNextK);
        break;
    case 3:
        cross128::runWindowTile<3, false>(ctx, preloadNextK);
        break;
    }
}

TK_DEVICE void cross128_window_stream(Context &ctx, bool preloadNextK) {
    switch (ctx.tileId) {
    case 0:
        cross128::runWindowTile<0, true>(ctx, preloadNextK);
        break;
    case 1:
        cross128::runWindowTile<1, true>(ctx, preloadNextK);
        break;
    case 2:
        cross128::runWindowTile<2, true>(ctx, preloadNextK);
        break;
    case 3:
        cross128::runWindowTile<3, true>(ctx, preloadNextK);
        break;
    }
}
