#pragma once
// GM/SM transfers and Q/V format conversions for D=256 Q384xKV1024 attention.
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/route_load.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>

#include "layout.h"

namespace d256 {
using tiiny::cmd::Bytes;
using tiiny::cmd::Consecutive;
using tiiny::cmd::SmWord;
using tiiny::cmd::Layout;
using tiiny::cmd::TensorLayout;

TK_DEVICE_INLINE void alignCore(Context &ctx) {
    device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
}

// Load 4 heads x 384 x 256 FP16 Q (256C layout) into sm::QFp16 via one distributed GM read.
TK_DEVICE_INLINE void loadQueries256(Context &ctx, uint64_t gmAddr, bool pendingStore) {
    if (ctx.hartId % 4) {
        return;
    }
    if (!pendingStore) {
        alignCore(ctx);
    }
    if (ctx.tileId == 0) {
        tiiny::dma::load_distributed<128>(ctx, Bytes{gmAddr}, SmWord{sm::QFp16},
                                          TensorLayout<4, 384, 32, 8, 3072>::bits, QueryStride,
                                          tiiny::cmd::gmExtent(384 * 256 * 2), 210);
    }
    tiiny::sync::wait(210);
    if (pendingStore) {
        tiiny::sync::waitAll<226, 4>();
    }
}

// Store 4 heads x 384 x 256 FP16 Output (128C layout: 768 x 64B stripes per head at 256B GM pitch).
template<uint64_t SmAddr>
TK_DEVICE_INLINE void storeOutputs256(Context &ctx, uint64_t gmBase, bool drain) {
    if (ctx.hartId % 4) {
        return;
    }
    alignCore(ctx);
    using OutputLayout = tiiny::cmd::LocalDma64<768, 256, 64>;
    using Store        = tiiny::cmd::StoreCmd<OutputLayout>;
    for (unsigned head = 0; head < 4; ++head) {
        const uint64_t src = SmAddr + head * sm::HeadOutputUnits;
        const uint64_t dst = gmBase + head * QueryPitch + ctx.tileId * 64ULL;
        Store::issue(ctx, src, dst, 226 + head);
    }
    if (drain) {
        tiiny::sync::waitAll<226, 4>();
    }
}

// Pack 4 heads x 384 x 256 FP16 (256C at sm::QFp16) -> HMFP8 g32e8 (256C at dstBase).
template<unsigned Half>
TK_DEVICE_INLINE void packQueryHalf256(uint64_t dstBase) {
    static_assert(Half < 2);
    using tiiny::cmd::VectorCmd;
    constexpr uint64_t src = sm::QFp16 + Half * 6144ULL;
    const uint64_t dst     = dstBase + Half * 3072ULL;
    tiiny::vector::issueSplit<Half * 2>(VectorCmd::Pack,
                                        VectorCmd::Packed | VectorCmd::Sync | (211 + Half) | VectorCmd::addresses(src, dst),
                                        TensorLayout<1, 768, 4, 4>::bits, TensorLayout<1, 768, 8, 8>::bits, VectorCmd::buffers(src, dst));
}

template<unsigned Space>
TK_DEVICE_INLINE void loadKeyHead256(Context &ctx, int64_t head) {
    const Bytes src{ctx.getMemSpaceBuffer(Space, 0) + uint64_t(head) * HeadBytes};
    const SmWord dst{sm::KRaw + uint64_t(head) * sm::HeadKVUnits};
    tiiny::dma::load_distributed<64>(ctx, src, dst, TensorLayout<256, 4, 16, 1024, 4>::bits, KeyStride,
                                     tiiny::cmd::gmExtent(1024), 210);
}

TK_DEVICE_INLINE void loadValue256(Context &ctx) {
    const Bytes src{uint64_t(ctx.getMemSpaceBuffer(BlockSlots::memspace(BlockSlots::Value), 0))};
    tiiny::dma::load_distributed<64>(ctx, src, SmWord{sm::VRaw}, TensorLayout<1024, 4, 16, 4, 16>::bits, ValueStride,
                                     tiiny::cmd::gmExtent(1024), 210);
}

TK_DEVICE_INLINE void loadMask256(Context &ctx) {
    const Bytes src{uint64_t(ctx.getMemSpaceBuffer(BlockSlots::memspace(BlockSlots::Mask), 0))};
    tiiny::dma::load_distributed<64>(ctx, src, SmWord{sm::Bytes::Mask / 16}, TensorLayout<1, 8, 16, 4>::bits, 0, tiiny::cmd::gmExtent(2048), 226);
}

// Direct 4-tile V transpose (256W at sm::VRaw -> 256C at sm::VTrans). No gatherValue needed for D=256.
template<unsigned Tile, unsigned Target>
TK_DEVICE_INLINE void sendValueTranspose256() {
    static_assert(Tile < 4 && Target < 4);
    using Cmd                    = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t src       = sm::VRaw + Target * 1024ULL;
    constexpr uint64_t dst       = sm::VTrans + Tile * 256ULL;
    constexpr uint64_t op        = Tile == Target ? Cmd::Transpose : Cmd::RemoteTranspose;
    constexpr uint64_t route     = Tile == Target ? Cmd::Local : Cmd::Remote;
    constexpr uint64_t control   = Cmd::addresses(src, dst) | route | (210 + Tile);
    constexpr uint64_t buffers   = Cmd::buffers(src, dst);
    constexpr uint64_t srcLayout = Layout<{
        .h      = 4,
        .w      = 4,
        .c      = 256,
        .first  = 16,
        .second = 4096,
        .axis   = Consecutive::Width,
    }>::bits;
    tiiny::dma::issueTranspose(op, control, TensorLayout<4, 4, 256, 1024, 4096>::bits, srcLayout, 0, Target, 0, buffers);
}

template<unsigned Tile>
TK_DEVICE_INLINE void transposeValue256() {
    constexpr unsigned order[4][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}};
    sendValueTranspose256<Tile, order[Tile][0]>();
    sendValueTranspose256<Tile, order[Tile][1]>();
    sendValueTranspose256<Tile, order[Tile][2]>();
    sendValueTranspose256<Tile, order[Tile][3]>();
}

} // namespace d256
