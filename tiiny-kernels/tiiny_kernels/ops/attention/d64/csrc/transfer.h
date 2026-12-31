#pragma once
// GM/SM transfers, pure-VP QK-Norm/RoPE, packing, and collaborative K/V transposes for unpadded D=64 attention.
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/route_load.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

#include "../../weight_transfer.h"
#include "layout.h"

namespace d64 {
using tiiny::cmd::Consecutive;
using tiiny::cmd::Layout;
using tiiny::cmd::TensorLayout;
using tiiny::sync::wait;

TK_DEVICE_INLINE void alignCore(Context &ctx) {
    device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
}

// Pack 4 heads x 384 x 64 FP16 (16W32C @ sm::QFp16) -> 16W64C g32e8 @ sm::QueryBase (VP0 & VP2 only).
TK_DEVICE_INLINE void packQueries64() {
    using tiiny::cmd::VectorCmd;
    constexpr uint64_t inShape  = Layout<{
        .h      = 48,
        .w      = 4,
        .c      = 8,
        .first  = 16,
        .second = 32,
        .axis   = Consecutive::Width,
    }>::bits;
    constexpr uint64_t outShape = TensorLayout<48, 4, 4, 4, 16>::bits;
    {
        constexpr uint64_t src = sm::QFp16;
        constexpr uint64_t dst = sm::QueryBase;
        tiiny::vector::issueSplit<0>(VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | 211,
                                     outShape, inShape, VectorCmd::buffers(src, dst));
    }
    {
        constexpr uint64_t src = sm::QFp16 + 1536ULL;
        constexpr uint64_t dst = sm::QueryBase + 768ULL;
        tiiny::vector::issueSplit<2>(VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | 212,
                                     outShape, inShape, VectorCmd::buffers(src, dst));
    }
    wait(211);
    wait(212);
}

// Store 4 heads x validRows x 64 FP16 Output (128C @ SmAddr on Tiles 0 & 1) -> unpadded [seq, Heads*64] GM.
template<uint64_t SmAddr = sm::OResult>
TK_DEVICE_INLINE void storeOutputs64(Context &ctx, uint64_t oWindowHeadBase, unsigned validRows, bool drain) {
    if (ctx.hartId % 4) {
        return;
    }
    alignCore(ctx);
    if (ctx.tileId < 2) {
        using Output    = tiiny::cmd::LocalDma64<384, RowFp16Bytes, 64>;
        const auto tile = Output::with_rows(validRows);
        for (unsigned h = 0; h < 4; ++h) {
            const uint64_t src = SmAddr + h * sm::HeadOUnits128C;
            const uint64_t dst = oWindowHeadBase + uint64_t(h) * 128ULL + uint64_t(ctx.tileId) * 64ULL;
            tiiny::dma::storeLocal(ctx, src, dst, tile.sm, tile.gm, 226ULL + h, Output::Extent);
        }
        if (drain) {
            tiiny::sync::waitAll<226, 4>();
        }
    }
    if (drain) {
        alignCore(ctx);
    }
}

// Pack 4 heads x 1024 x 64 FP16 K (4W32C @ sm::KFp16) -> 4W64C @ sm::KPacked (VP0 & VP2 only).
TK_DEVICE_INLINE void packKeys64() {
    using tiiny::cmd::VectorCmd;
    constexpr uint64_t inShape  = TensorLayout<1, 512, 8, 8>::bits;
    constexpr uint64_t outShape = TensorLayout<1, 512, 4, 4>::bits;
    {
        constexpr uint64_t src = sm::KFp16;
        constexpr uint64_t dst = sm::KPacked;
        tiiny::vector::issueSplit<0>(VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | 211,
                                     outShape, inShape, VectorCmd::buffers(src, dst));
    }
    {
        constexpr uint64_t src = sm::KFp16 + 4096ULL;
        constexpr uint64_t dst = sm::KPacked + 2048ULL;
        tiiny::vector::issueSplit<2>(VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | 212,
                                     outShape, inShape, VectorCmd::buffers(src, dst));
    }
    wait(211);
    wait(212);
}

// Issue one COLLABORATIVE_TRANSPOSE step for D=64 K.
template<unsigned Tile, unsigned WriterTile>
TK_DEVICE_INLINE void collabTransposeStep(uint64_t src16) {
    using Layout           = tiiny::cmd::InterleavedTranspose64<Tile, WriterTile>;
    using Cmd              = tiiny::cmd::SmDmaCmd;
    constexpr unsigned sig = 213 + Tile;
    const auto control     = Cmd::addresses(src16, sm::Scratch) | Cmd::Local | sig;
    tiiny::dma::issueTranspose(Layout::OP, control, Layout::OUTPUT, Layout::INPUT, Layout::POSITIONS,
                               Layout::DESTINATIONS, Layout::DESTINATIONS, Cmd::buffers(src16, sm::Scratch));
    wait(sig);
}

// Convert 4W64C @ sm::KPacked -> 256W @ dstKRaw (4096 units/tile) via 16-iter collaborative transpose.
template<unsigned Tile, uint64_t DstKRaw>
TK_DEVICE_INLINE void transposeKeys64(Context &ctx) {
    static_assert(Tile < 4);
    using Cmd = tiiny::cmd::SmDmaCmd;

    for (unsigned iter = 0; iter < 16; ++iter) {
        const uint64_t iterBase = sm::KPacked + iter * 256ULL;
        alignCore(ctx);
        collabTransposeStep<Tile, 0>(iterBase + 0ULL);
        alignCore(ctx);
        collabTransposeStep<Tile, 1>(iterBase + 64ULL);
        alignCore(ctx);
        collabTransposeStep<Tile, 2>(iterBase + 128ULL);
        alignCore(ctx);
        collabTransposeStep<Tile, 3>(iterBase + 192ULL);

        // Pre-stage 64x64 bytes (256 units) into two 128-unit lane halves inside dstKRaw + iter * 256.
        const uint64_t dst16   = DstKRaw + iter * 256ULL;
        using Transfer         = tiiny::attention::WeightTransfer;
        const uint64_t control = Transfer::stage_control(sm::Scratch, dst16, 221 + Tile);
        const uint64_t buffers = Cmd::buffers(sm::Scratch, dst16);
        tiiny::dma::stageWeight(ctx, control, Transfer::staged(64, 128), Transfer::rows(64), buffers);
        wait(221 + Tile);
        // All 4 tiles must finish reading/copying sm::Scratch before the next collab iteration writes sm::Scratch.
        alignCore(ctx);
    }
}

using ValueChunk = Layout<{
    .h            = 8,
    .w            = 1,
    .c            = 4,
    .first        = 4,
    .second       = 256,
    .axis         = Consecutive::Channels,
    .channel_bits = 12,
}>;

// Start async loading 4 heads x 1024 x 64 FP16 V from unpadded [seq, Heads*64] GM -> sm::VFp16
// in 512B-burst (k_chunk=64, plane=8) blocks; overlapped with K norm/RoPE/pack/transpose (signals 160..163).
TK_DEVICE_INLINE void startLoadValues64(Context &ctx, uint64_t vHeadBase, unsigned kvStart, unsigned n) {
    constexpr uint64_t extent = tiiny::cmd::gmExtent(64, 8, 64);
    const unsigned t          = ctx.tileId;
    for (unsigned c = 0; c < 4; ++c) {
        const unsigned kStart    = kvStart + (c * 4u + t) * 64u;
        const unsigned chunkRows = (n > kStart) ? ((n - kStart < 64u) ? (n - kStart) : 64u) : 0u;
        if (chunkRows > 0u) {
            const uint64_t sm  = ValueChunk::with_width<64>(chunkRows);
            const uint64_t gm  = tiiny::cmd::gm_rows(chunkRows, RowFp16Bytes);
            const uint64_t src = vHeadBase + uint64_t(kStart) * RowFp16Bytes;
            tiiny::dma::loadLocal(ctx, src, sm::VFp16 + c * 2048ULL, sm, gm, 160ULL + c, extent);
        }
    }
}

// Wait V loads, pad any partial/empty chunks with token 0, local-transpose 32x32 in SM, and scatter -> sm::VFp16.
TK_DEVICE_INLINE void finishLoadAndTransposeValues64(Context &ctx, uint64_t vHeadBase, unsigned kvStart, unsigned n) {
    const unsigned t = ctx.tileId;
    for (unsigned c = 0; c < 4; ++c) {
        const unsigned kStart    = kvStart + (c * 4u + t) * 64u;
        const unsigned chunkRows = (n > kStart) ? ((n - kStart < 64u) ? (n - kStart) : 64u) : 0u;
        if (chunkRows > 0u) {
            wait(160u + c);
        }
    }

    if (kvStart == 0u) {
        constexpr uint64_t smOne     = ValueChunk::bits;
        constexpr uint64_t extentOne = tiiny::cmd::gmExtent(64, 8, 64);
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned kStart    = kvStart + (c * 4u + t) * 64u;
            const unsigned chunkRows = (n > kStart) ? ((n - kStart < 64u) ? (n - kStart) : 64u) : 0u;
            if (chunkRows < 64u) {
                for (unsigned r = chunkRows; r < 64u; ++r) {
                    tiiny::dma::loadLocal(ctx, vHeadBase, sm::VFp16 + c * 2048ULL + uint64_t(r) * 4ULL, smOne, 0ULL, 160ULL,
                                          extentOne);
                    wait(160);
                }
            }
        }
    }

    // Local FP16 32x32 transpose per chunk (two H=8 blocks of 128 units: 2048 units per chunk): sm::VFp16 -> sm::Scratch.
    {
        using Trans = tiiny::cmd::Fp16Transpose32x32<8>;
        using Cmd   = tiiny::cmd::SmDmaCmd;
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned c = 0; c < 4; ++c) {
                const uint64_t off = c * 2048ULL + half * 1024ULL;
                const uint64_t src = sm::VFp16 + off;
                const uint64_t dst = sm::Scratch + off;
                tiiny::dma::issueTranspose(Trans::op, Cmd::addresses(src, dst) | Trans::control | (220ULL + c),
                                           Trans::trans, Trans::native, 0, 0, 0, Cmd::buffers(src, dst));
            }
            wait(220);
            wait(221);
            wait(222);
            wait(223);
        }
    }

    // Scatter (32 d, 32 k) blocks from sm::Scratch -> sm::VFp16 ((4 heads x 64 d) x 32 units).
    {
        using Cmd                   = tiiny::cmd::SmDmaCmd;
        const auto targetLocal      = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{0}, t, ctx.corePhyId);
        const uint64_t routeLocal   = Cmd::route(targetLocal, 1ULL << ctx.chipId);
        constexpr uint64_t inShape  = TensorLayout<2, 32, 4, 4, 128>::bits;
        constexpr uint64_t outShape = TensorLayout<2, 32, 4, 32, 4>::bits;
        for (unsigned h = 0; h < 4; ++h) {
            for (unsigned c = 0; c < 4; ++c) {
                for (unsigned bd = 0; bd < 2; ++bd) {
                    const uint64_t src = sm::Scratch + c * 2048ULL + (h * 2ULL + bd) * 256ULL;
                    const uint64_t dst = sm::VFp16 + (h * 64ULL + bd * 32ULL) * 32ULL + c * 8ULL;
                    tiiny::dma::issueCopy(routeLocal, Cmd::addresses(src, dst) | Cmd::Local | (210ULL + c * 2u + bd),
                                          outShape, inShape, Cmd::buffers(src, dst));
                }
            }
            tiiny::sync::waitAll<210, 8>();
        }
    }
}

// Pack V (256 rows @ sm::VFp16) along k -> sm::VPacked (VP0 & VP2 only).
TK_DEVICE_INLINE void packValues64() {
    using tiiny::cmd::VectorCmd;
    constexpr uint64_t inShape  = TensorLayout<1, 128, 32, 32>::bits;
    constexpr uint64_t outShape = TensorLayout<1, 128, 16, 16>::bits;
    {
        constexpr uint64_t src = sm::VFp16;
        constexpr uint64_t dst = sm::VPacked;
        tiiny::vector::issueSplit<0>(VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | 210,
                                     outShape, inShape, VectorCmd::buffers(src, dst));
    }
    {
        constexpr uint64_t src = sm::VFp16 + 4096ULL;
        constexpr uint64_t dst = sm::VPacked + 2048ULL;
        tiiny::vector::issueSplit<2>(VectorCmd::Pack, VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(src, dst) | 211,
                                     outShape, inShape, VectorCmd::buffers(src, dst));
    }
    wait(210);
    wait(211);
}

// Transpose + gather 4 heads of HMFP8 V into DstVTrans (4 * 4096 units) on Tile 0.
template<unsigned Tile, uint64_t DstVTrans = sm::VTrans>
TK_DEVICE_INLINE void transposeAndGatherValues64(Context &ctx) {
    static_assert(Tile < 4);
    using Cmd                 = tiiny::cmd::SmDmaCmd;
    const auto target0        = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{0}, 0, ctx.corePhyId);
    const uint64_t routeLocal = Cmd::route(target0, 1ULL << ctx.chipId);

    for (unsigned h = 0; h < 4; ++h) {
        const uint64_t src       = sm::VPacked + h * 1024ULL;
        constexpr uint64_t dst   = sm::Scratch + Tile * 1024ULL;
        constexpr uint64_t route = Tile == 0 ? Cmd::Local : Cmd::Remote;
        const uint64_t control   = Cmd::addresses(src, dst) | route | (210 + Tile);
        const uint64_t buffers   = Cmd::buffers(src, dst);
        tiiny::dma::issueTranspose(Tile == 0 ? Cmd::Transpose : Cmd::RemoteTranspose, control, TensorLayout<4, 64, 4, 4, 256>::bits,
                                   TensorLayout<4, 64, 4, 16, 4>::bits, 0, 0, 0, buffers);
        if constexpr (Tile == 0) {
            tiiny::sync::waitAll<210, 4>();
            for (unsigned lane = 0; lane < 4; ++lane) {
                const uint64_t gSrc = sm::Scratch + lane * 1024ULL;
                const uint64_t gDst = DstVTrans + h * 4096ULL + lane * 256ULL;
                tiiny::dma::issueCopy(routeLocal, Cmd::addresses(gSrc, gDst) | Cmd::Local | 218ULL,
                                      TensorLayout<4, 64, 4, 4, 1024>::bits, TensorLayout<4, 64, 4, 4, 256>::bits, Cmd::buffers(gSrc, gDst));
                wait(218);
            }
        }
        // The next head reuses tile 0's gather scratch.
        tiiny::sync::command_barrier_4t(ctx);
    }
}

// The tail mask is immutable across every query window.
TK_DEVICE_INLINE void load_tail_mask(Context &ctx, uint64_t mask_base) {
    constexpr uint64_t BLOCK_BYTES = KV_ROWS * sizeof(uint16_t);
    constexpr uint64_t OFFSET      = (KV_BLOCKS - 1) * BLOCK_BYTES;
    if (ctx.tileId == 0) {
        tiiny::dma::load_distributed<64>(ctx, tiiny::cmd::Bytes{mask_base + OFFSET}, tiiny::cmd::SmWord{sm::MaskRes},
                                         TensorLayout<1, 8, 16, 4>::bits, 0, tiiny::cmd::gmExtent(BLOCK_BYTES), 226);
    }
    wait(226);
}

// Step B per-head (1 VP per head) in transposed 32x32 space: RMSNorm(eps=1e-5, scale=(0.125 or 1.0)).
template<unsigned VP, unsigned Groups, bool ScaleQ>
TK_DEVICE_INLINE void qkNormHeadVP(uint64_t loT, uint64_t hiT, uint64_t sqLo, uint64_t sqHi, uint64_t inv) {
    using tiiny::cmd::VectorCmd;
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t HeadUnits    = Groups * 128ULL;
    constexpr uint64_t InvHeadUnits = Groups * 4ULL;
    constexpr uint64_t flatShape    = VectorLayout<1, 1, HeadUnits>::bits;
    constexpr uint64_t invShape     = VectorLayout<1, 1, InvHeadUnits>::bits;
    constexpr uint64_t sumInShape   = VectorLayout<1, 32, 4, 4>::bits;
    constexpr uint64_t sumOutShape  = VectorLayout<1, 1, 4>::bits;
    constexpr uint64_t matLayout    = VectorLayout<Groups, 32, 4, 4, 128>::bits;
    constexpr uint64_t vecLayout    = VectorLayout<Groups, 32, 4, 0, 4>::bits;

    VectorCmd::square<VP>(loT, sqLo, flatShape);
    VectorCmd::square<VP>(hiT, sqHi, flatShape);
    VectorCmd::binary<VP>(VectorCmd::Add, sqLo, sqHi, sqLo, flatShape, flatShape);
    for (unsigned b = 0; b < Groups; ++b) {
        VectorCmd::sumMean64<VP>(sqLo + b * 128ULL, inv + b * 4ULL, sumInShape, sumOutShape);
    }
    VectorCmd::shiftScalar<VP>(inv, inv, 0x00a8u, invShape);
    VectorCmd::rsqrt<VP>(inv, inv, invShape);
    if constexpr (ScaleQ) {
        VectorCmd::scaleScalar<VP>(inv, inv, 0x3000u, invShape);
    }
    VectorCmd::binary<VP>(VectorCmd::Mul, loT, inv, loT, matLayout, vecLayout);
    VectorCmd::binary<VP>(VectorCmd::Mul, hiT, inv, hiT, matLayout, vecLayout, VectorCmd::FP16,
                          VectorCmd::Sync | (220ULL + VP));
}

// Step D per-head (1 VP per head) in row-major space: split-half RoPE + scatter directly into dst.
template<unsigned VP, unsigned Groups, uint64_t DstOutShape, uint64_t SrcRopeShape>
TK_DEVICE_INLINE void ropeHeadVP(uint64_t lo, uint64_t hi, uint64_t cLo, uint64_t cHi, uint64_t sLo, uint64_t sHi,
                                 uint64_t tmp0, uint64_t tmp1, uint64_t dst, uint64_t dstHiOff) {
    using tiiny::cmd::VectorCmd;
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t HeadUnits = Groups * 128ULL;
    constexpr uint64_t flatShape = VectorLayout<1, 1, HeadUnits>::bits;

    VectorCmd::binary<VP>(VectorCmd::Mul, lo, cLo, tmp0, flatShape, flatShape);
    VectorCmd::binary<VP>(VectorCmd::Mul, hi, sLo, tmp1, flatShape, flatShape);
    VectorCmd::binary_strided<VP>(VectorCmd::Sub, tmp0, tmp1, dst, DstOutShape, SrcRopeShape, SrcRopeShape);

    VectorCmd::binary<VP>(VectorCmd::Mul, hi, cHi, tmp0, flatShape, flatShape);
    VectorCmd::binary<VP>(VectorCmd::Mul, lo, sHi, tmp1, flatShape, flatShape);
    VectorCmd::binary_strided<VP>(VectorCmd::Add, tmp0, tmp1, dst + dstHiOff, DstOutShape, SrcRopeShape, SrcRopeShape, VectorCmd::FP16,
                                  VectorCmd::Sync | (220ULL + VP));
}

template<unsigned Groups, bool ScaleQ, uint64_t DstOutShape, uint64_t SrcRopeShape>
TK_DEVICE_INLINE void qkNormRopeVP(uint64_t loBase, uint64_t hiBase, uint64_t loTBase, uint64_t hiTBase,
                                   uint64_t sqLoBase, uint64_t sqHiBase, uint64_t invBase, uint64_t cLo, uint64_t cHi,
                                   uint64_t sLo, uint64_t sHi, uint64_t tmp0Base, uint64_t tmp1Base, uint64_t dstBase,
                                   uint64_t dstHeadStride, uint64_t dstHiOff) {
    using Trans                     = tiiny::cmd::Fp16Transpose32x32<Groups>;
    using Cmd                       = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t HeadUnits    = Groups * 128ULL;
    constexpr uint64_t InvHeadUnits = Groups * 4ULL;

    // Step A: local 32x32 transpose lo -> loT, then hi -> hiT.
    for (unsigned h = 0; h < 4u; ++h) {
        const uint64_t s = loBase + h * HeadUnits;
        const uint64_t d = loTBase + h * HeadUnits;
        tiiny::dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (220ULL + h), Trans::trans, Trans::native, 0, 0,
                                   0, Cmd::buffers(s, d));
    }
    tiiny::sync::waitAll<220, 4>();
    for (unsigned h = 0; h < 4u; ++h) {
        const uint64_t s = hiBase + h * HeadUnits;
        const uint64_t d = hiTBase + h * HeadUnits;
        tiiny::dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (220ULL + h), Trans::trans, Trans::native, 0, 0,
                                   0, Cmd::buffers(s, d));
    }
    tiiny::sync::waitAll<220, 4>();

    // Step B: 4-head parallel RMSNorm on VP0..VP3.
    qkNormHeadVP<0, Groups, ScaleQ>(loTBase + 0ULL * HeadUnits, hiTBase + 0ULL * HeadUnits,
                                    sqLoBase + 0ULL * HeadUnits, sqHiBase + 0ULL * HeadUnits, invBase + 0ULL * InvHeadUnits);
    qkNormHeadVP<1, Groups, ScaleQ>(loTBase + 1ULL * HeadUnits, hiTBase + 1ULL * HeadUnits,
                                    sqLoBase + 1ULL * HeadUnits, sqHiBase + 1ULL * HeadUnits, invBase + 1ULL * InvHeadUnits);
    qkNormHeadVP<2, Groups, ScaleQ>(loTBase + 2ULL * HeadUnits, hiTBase + 2ULL * HeadUnits,
                                    sqLoBase + 2ULL * HeadUnits, sqHiBase + 2ULL * HeadUnits, invBase + 2ULL * InvHeadUnits);
    qkNormHeadVP<3, Groups, ScaleQ>(loTBase + 3ULL * HeadUnits, hiTBase + 3ULL * HeadUnits,
                                    sqLoBase + 3ULL * HeadUnits, sqHiBase + 3ULL * HeadUnits, invBase + 3ULL * InvHeadUnits);
    tiiny::sync::waitAll<220, 4>();

    // Step C: local 32x32 transpose back loT -> lo, hiT -> hi.
    for (unsigned h = 0; h < 4u; ++h) {
        const uint64_t s = loTBase + h * HeadUnits;
        const uint64_t d = loBase + h * HeadUnits;
        tiiny::dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (220ULL + h), Trans::native, Trans::trans, 0, 0,
                                   0, Cmd::buffers(s, d));
    }
    tiiny::sync::waitAll<220, 4>();
    for (unsigned h = 0; h < 4u; ++h) {
        const uint64_t s = hiTBase + h * HeadUnits;
        const uint64_t d = hiBase + h * HeadUnits;
        tiiny::dma::issueTranspose(Trans::op, Cmd::addresses(s, d) | Trans::control | (220ULL + h), Trans::native, Trans::trans, 0, 0,
                                   0, Cmd::buffers(s, d));
    }
    tiiny::sync::waitAll<220, 4>();

    // Step D: 4-head parallel RoPE + direct scatter into destination FP16 buffer.
    ropeHeadVP<0, Groups, DstOutShape, SrcRopeShape>(
        loBase + 0ULL * HeadUnits, hiBase + 0ULL * HeadUnits, cLo, cHi, sLo, sHi, tmp0Base + 0ULL * HeadUnits,
        tmp1Base + 0ULL * HeadUnits, dstBase + 0ULL * dstHeadStride, dstHiOff);
    ropeHeadVP<1, Groups, DstOutShape, SrcRopeShape>(
        loBase + 1ULL * HeadUnits, hiBase + 1ULL * HeadUnits, cLo, cHi, sLo, sHi, tmp0Base + 1ULL * HeadUnits,
        tmp1Base + 1ULL * HeadUnits, dstBase + 1ULL * dstHeadStride, dstHiOff);
    ropeHeadVP<2, Groups, DstOutShape, SrcRopeShape>(
        loBase + 2ULL * HeadUnits, hiBase + 2ULL * HeadUnits, cLo, cHi, sLo, sHi, tmp0Base + 2ULL * HeadUnits,
        tmp1Base + 2ULL * HeadUnits, dstBase + 2ULL * dstHeadStride, dstHiOff);
    ropeHeadVP<3, Groups, DstOutShape, SrcRopeShape>(
        loBase + 3ULL * HeadUnits, hiBase + 3ULL * HeadUnits, cLo, cHi, sLo, sHi, tmp0Base + 3ULL * HeadUnits,
        tmp1Base + 3ULL * HeadUnits, dstBase + 3ULL * dstHeadStride, dstHiOff);
    tiiny::sync::waitAll<220, 4>();
}

// Load 4 heads x KV K split-halves + tile-local packed [cos, sin] RoPE slices directly into sm::fuse scratch.
TK_DEVICE_INLINE void loadKeysAndRopeFused64(Context &ctx, uint64_t kHeadBase, uint64_t ropeGmAddr, unsigned kvStart,
                                             unsigned n) {
    using KeyChunk           = Layout<{
        .h            = 4,
        .w            = 1,
        .c            = 4,
        .first        = 4,
        .second       = 1024,
        .axis         = Consecutive::Channels,
        .channel_bits = 12,
    }>;
    using Rope               = Layout<{
        .h            = 1,
        .w            = 1,
        .c            = 4,
        .first        = 4,
        .axis         = Consecutive::Channels,
        .channel_bits = 12,
    }>;
    const unsigned kvValid   = (n > kvStart) ? ((n - kvStart < 1024u) ? (n - kvStart) : 1024u) : 0u;
    const unsigned t         = ctx.tileId;
    const unsigned localRows = (kvValid > t) ? ((kvValid - 1u - t) / 4u + 1u) : 0u;

    if (localRows > 0u) {
        const uint64_t smK         = KeyChunk::with_width<256>(localRows);
        const uint64_t gmK         = tiiny::cmd::gm_rows(localRows, 4 * RowFp16Bytes);
        constexpr uint64_t extentK = tiiny::cmd::gmExtent(64, 4, 128);
        for (unsigned ch = 0; ch < 2u; ++ch) {
            const uint64_t src = kHeadBase + uint64_t(kvStart + t) * RowFp16Bytes + uint64_t(ch) * 64ULL;
            const uint64_t dst = (ch == 0u) ? sm::fuse::KLo : sm::fuse::KHi;
            tiiny::dma::loadLocal(ctx, src, dst, smK, gmK, 210ULL + ch, extentK);
        }

        const uint64_t smRope         = Rope::with_width<256>(localRows);
        const uint64_t gmRope         = tiiny::cmd::gm_rows(localRows, 1024);
        constexpr uint64_t extentRope = tiiny::cmd::gmExtent(64);
        const uint64_t tokOff         = uint64_t(kvStart + t) * 256ULL;
        for (unsigned ch = 0; ch < 2u; ++ch) {
            const uint64_t cOff = uint64_t(ch) * 64ULL;
            tiiny::dma::loadLocal(ctx, ropeGmAddr + tokOff + cOff, (ch == 0u) ? sm::fuse::KC_lo : sm::fuse::KC_hi, smRope,
                                  gmRope, 212ULL + ch, extentRope);
            tiiny::dma::loadLocal(ctx, ropeGmAddr + tokOff + 128ULL + cOff,
                                  (ch == 0u) ? sm::fuse::KS_lo : sm::fuse::KS_hi, smRope, gmRope, 214ULL + ch, extentRope);
        }
        tiiny::sync::waitAll<210, 6>();
    }

    // Fill unused tail rows (< 256). For kvStart == 0 (when seq_len < 1024), fill from token 0 via DMA so
    // uninitialized SM cannot seed NaN * 0; for kvStart > 0 (all rows finite), zero via VP in ~1 us.
    if (kvStart == 0u && localRows < 256u) {
        constexpr uint64_t smOneK        = KeyChunk::bits;
        constexpr uint64_t extentOneK    = tiiny::cmd::gmExtent(64, 4, 128);
        constexpr uint64_t smOneRope     = Rope::bits;
        constexpr uint64_t extentOneRope = tiiny::cmd::gmExtent(64);
        for (unsigned r = localRows; r < 256u; ++r) {
            const uint64_t dstOff = uint64_t(r) * 4ULL;
            for (unsigned ch = 0; ch < 2u; ++ch) {
                const uint64_t cOff = uint64_t(ch) * 64ULL;
                tiiny::dma::loadLocal(ctx, kHeadBase + cOff, ((ch == 0u) ? sm::fuse::KLo : sm::fuse::KHi) + dstOff, smOneK,
                                      0ULL, 210ULL + ch, extentOneK);
                tiiny::dma::loadLocal(ctx, ropeGmAddr + cOff, ((ch == 0u) ? sm::fuse::KC_lo : sm::fuse::KC_hi) + dstOff,
                                      smOneRope, 0ULL, 212ULL + ch, extentOneRope);
                tiiny::dma::loadLocal(ctx, ropeGmAddr + 128ULL + cOff,
                                      ((ch == 0u) ? sm::fuse::KS_lo : sm::fuse::KS_hi) + dstOff, smOneRope, 0ULL,
                                      214ULL + ch, extentOneRope);
            }
            tiiny::sync::waitAll<210, 6>();
        }
    } else if (localRows < 256u) {
        using tiiny::cmd::VectorCmd;
        using tiiny::cmd::VectorLayout;
        const uint64_t tailOff    = uint64_t(localRows) * 4ULL;
        const unsigned tailUnits  = (256u - localRows) * 4u;
        const uint64_t tailSingle = VectorLayout<1, 1, 1>::bits | uint64_t(tailUnits - 1u);
        const uint64_t kTailMulti = VectorLayout<4, 1, 1, 0, 1024>::bits | uint64_t(tailUnits - 1u);
        VectorCmd::scaleScalar<0>(sm::fuse::KLo + tailOff, sm::fuse::KLo + tailOff, 0u, kTailMulti, VectorCmd::Sync | 220ULL);
        VectorCmd::scaleScalar<1>(sm::fuse::KHi + tailOff, sm::fuse::KHi + tailOff, 0u, kTailMulti, VectorCmd::Sync | 221ULL);
        VectorCmd::scaleScalar<2>(sm::fuse::KC_lo + tailOff, sm::fuse::KC_lo + tailOff, 0u, tailSingle);
        VectorCmd::scaleScalar<2>(sm::fuse::KC_hi + tailOff, sm::fuse::KC_hi + tailOff, 0u, tailSingle, VectorCmd::Sync | 222ULL);
        VectorCmd::scaleScalar<3>(sm::fuse::KS_lo + tailOff, sm::fuse::KS_lo + tailOff, 0u, tailSingle);
        VectorCmd::scaleScalar<3>(sm::fuse::KS_hi + tailOff, sm::fuse::KS_hi + tailOff, 0u, tailSingle, VectorCmd::Sync | 223ULL);
        tiiny::sync::waitAll<220, 4>();
    }
}

TK_DEVICE_INLINE void qkNormRopeK64VP() {
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t dstOut = VectorLayout<1, 256, 4, 8>::bits;
    constexpr uint64_t srcIn  = VectorLayout<1, 256, 4, 4>::bits;
    qkNormRopeVP<8, false, dstOut, srcIn>(
        sm::fuse::KLo, sm::fuse::KHi, sm::fuse::KLoT, sm::fuse::KHiT, sm::fuse::KSqLo, sm::fuse::KSqHi,
        sm::fuse::KInvRms, sm::fuse::KC_lo, sm::fuse::KC_hi, sm::fuse::KS_lo, sm::fuse::KS_hi, sm::fuse::KTmp0,
        sm::fuse::KTmp1, sm::KFp16, 2048ULL, 4ULL);
}

TK_DEVICE_INLINE void loadQueriesAndRopeFused64(Context &ctx, uint64_t qWindowHeadBase, uint64_t ropeGmAddr,
                                                unsigned winStart, unsigned validRows, bool drain) {
    if (ctx.hartId % 4) {
        return;
    }
    alignCore(ctx);
    using Query               = Layout<{
        .h            = 4,
        .w            = 1,
        .c            = 4,
        .first        = 16,
        .second       = 4,
        .axis         = Consecutive::Channels,
        .channel_bits = 12,
    }>;
    const unsigned fullGroups = validRows / 16u;
    const unsigned rem        = validRows % 16u;

    if (fullGroups > 0u) {
        const uint64_t smShape     = Query::with_width<24>(fullGroups);
        const uint64_t gmQ         = tiiny::cmd::gm_rows(fullGroups, 16 * RowFp16Bytes);
        constexpr uint64_t extentQ = tiiny::cmd::gmExtent(64, 4, RowFp16Bytes);
        for (unsigned ch = 0; ch < 2u; ++ch) {
            for (unsigned h = 0; h < 4u; ++h) {
                const uint64_t src = qWindowHeadBase + uint64_t(ctx.tileId) * 4ULL * RowFp16Bytes + uint64_t(h) * 128ULL +
                                     uint64_t(ch) * 64ULL;
                const uint64_t dst = (ch == 0u ? sm::fuse::QLo : sm::fuse::QHi) + uint64_t(h) * 384ULL;
                tiiny::dma::loadLocal(ctx, src, dst, smShape, gmQ, 210ULL + ch * 4ULL + h, extentQ);
            }
        }

        const uint64_t gmRope         = tiiny::cmd::gm_rows(fullGroups, 16 * 256);
        constexpr uint64_t extentRope = tiiny::cmd::gmExtent(64, 4, 256);
        const uint64_t tokBase        = uint64_t(winStart + ctx.tileId * 4u) * 256ULL;
        for (unsigned ch = 0; ch < 2u; ++ch) {
            const uint64_t cOff = uint64_t(ch) * 64ULL;
            tiiny::dma::loadLocal(ctx, ropeGmAddr + tokBase + cOff, (ch == 0u) ? sm::fuse::QC_lo : sm::fuse::QC_hi,
                                  smShape, gmRope, 218ULL + ch, extentRope);
            tiiny::dma::loadLocal(ctx, ropeGmAddr + tokBase + 128ULL + cOff,
                                  (ch == 0u) ? sm::fuse::QS_lo : sm::fuse::QS_hi, smShape, gmRope, 220ULL + ch, extentRope);
        }
        tiiny::sync::waitAll<210, 12>();
    }

    unsigned tileValidRows = fullGroups * 4u;
    if (rem > 0u && rem > ctx.tileId * 4u) {
        const unsigned tileRem    = rem - ctx.tileId * 4u;
        const unsigned tilePlanes = tileRem < 4u ? tileRem : 4u;
        tileValidRows += tilePlanes;
        const uint64_t smTail      = tiiny::cmd::tensor_shape(tilePlanes, 1, 4, 12) | Query::strides;
        const uint64_t extentQTail = tiiny::cmd::gmExtent(64, tilePlanes, tilePlanes > 1 ? RowFp16Bytes : 0);
        for (unsigned ch = 0; ch < 2u; ++ch) {
            for (unsigned h = 0; h < 4u; ++h) {
                const uint64_t src = qWindowHeadBase + uint64_t(fullGroups * 16u + ctx.tileId * 4u) * RowFp16Bytes +
                                     uint64_t(h) * 128ULL + uint64_t(ch) * 64ULL;
                const uint64_t dst =
                    (ch == 0u ? sm::fuse::QLo : sm::fuse::QHi) + uint64_t(h) * 384ULL + uint64_t(fullGroups) * 16ULL;
                tiiny::dma::loadLocal(ctx, src, dst, smTail, 0ULL, 210ULL + ch * 4ULL + h, extentQTail);
            }
        }

        const uint64_t extentRopeTail = tiiny::cmd::gmExtent(64, tilePlanes, tilePlanes > 1 ? 256 : 0);
        const uint64_t tokBase        = uint64_t(winStart + fullGroups * 16u + ctx.tileId * 4u) * 256ULL;
        const uint64_t dstOff         = uint64_t(fullGroups) * 16ULL;
        for (unsigned ch = 0; ch < 2u; ++ch) {
            const uint64_t cOff = uint64_t(ch) * 64ULL;
            tiiny::dma::loadLocal(ctx, ropeGmAddr + tokBase + cOff,
                                  ((ch == 0u) ? sm::fuse::QC_lo : sm::fuse::QC_hi) + dstOff, smTail, 0ULL, 218ULL + ch,
                                  extentRopeTail);
            tiiny::dma::loadLocal(ctx, ropeGmAddr + tokBase + 128ULL + cOff,
                                  ((ch == 0u) ? sm::fuse::QS_lo : sm::fuse::QS_hi) + dstOff, smTail, 0ULL, 220ULL + ch,
                                  extentRopeTail);
        }
        tiiny::sync::waitAll<210, 12>();
    }

    if (tileValidRows < 96u) {
        using tiiny::cmd::VectorCmd;
        using tiiny::cmd::VectorLayout;
        const uint64_t tailOff    = uint64_t(tileValidRows) * 4ULL;
        const unsigned tailUnits  = (96u - tileValidRows) * 4u;
        const uint64_t tailSingle = VectorLayout<1, 1, 1>::bits | uint64_t(tailUnits - 1u);
        const uint64_t qTailMulti = VectorLayout<4, 1, 1, 0, 384>::bits | uint64_t(tailUnits - 1u);
        VectorCmd::scaleScalar<0>(sm::fuse::QLo + tailOff, sm::fuse::QLo + tailOff, 0u, qTailMulti, VectorCmd::Sync | 220ULL);
        VectorCmd::scaleScalar<1>(sm::fuse::QHi + tailOff, sm::fuse::QHi + tailOff, 0u, qTailMulti, VectorCmd::Sync | 221ULL);
        VectorCmd::scaleScalar<2>(sm::fuse::QC_lo + tailOff, sm::fuse::QC_lo + tailOff, 0u, tailSingle);
        VectorCmd::scaleScalar<2>(sm::fuse::QC_hi + tailOff, sm::fuse::QC_hi + tailOff, 0u, tailSingle, VectorCmd::Sync | 222ULL);
        VectorCmd::scaleScalar<3>(sm::fuse::QS_lo + tailOff, sm::fuse::QS_lo + tailOff, 0u, tailSingle);
        VectorCmd::scaleScalar<3>(sm::fuse::QS_hi + tailOff, sm::fuse::QS_hi + tailOff, 0u, tailSingle, VectorCmd::Sync | 223ULL);
        tiiny::sync::waitAll<220, 4>();
    }

    if (drain && ctx.tileId < 2) {
        tiiny::sync::waitAll<226, 4>();
    }
    if (drain) {
        alignCore(ctx);
    }
}

TK_DEVICE_INLINE void qkNormRopeQ64VP() {
    using tiiny::cmd::VectorLayout;
    constexpr uint64_t dstOut = VectorLayout<1, 24, 16, 32>::bits;
    constexpr uint64_t srcIn  = VectorLayout<1, 24, 16, 16>::bits;
    qkNormRopeVP<3, true, dstOut, srcIn>(
        sm::fuse::QLo, sm::fuse::QHi, sm::fuse::QLoT, sm::fuse::QHiT, sm::fuse::QSqLo, sm::fuse::QSqHi,
        sm::fuse::QInvRms, sm::fuse::QC_lo, sm::fuse::QC_hi, sm::fuse::QS_lo, sm::fuse::QS_hi, sm::fuse::QTmp0,
        sm::fuse::QTmp1, sm::QFp16, 768ULL, 16ULL);
}

} // namespace d64
