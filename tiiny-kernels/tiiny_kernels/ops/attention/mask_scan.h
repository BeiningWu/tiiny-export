#pragma once

// Fast chunked LinearDma + RVV mask scanner for K1024 FP16 mask blocks.
// Detects all-zero (0x0000) blocks and optionally all-hidden (-65504 / -inf: 0xFBFF..0xFC00) blocks.

#include "block_mask.h"

#ifdef HDPL_CC
#include <hmipu_vector.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/isa/local_dma.h>
#endif

namespace tiiny_attn {

HDPL_KEYWORD_DEVICE inline bool isHiddenFp16(uint16_t bits) {
    // IEEE-754 FP16: -65504 is 0xFBFF, -inf is 0xFC00.
    return bits >= 0xFBFFu && bits <= 0xFC00u;
}

HDPL_KEYWORD_DEVICE inline bool isHiddenWord(uint64_t w) {
    return isHiddenFp16(static_cast<uint16_t>(w)) && isHiddenFp16(static_cast<uint16_t>(w >> 16)) &&
           isHiddenFp16(static_cast<uint16_t>(w >> 32)) && isHiddenFp16(static_cast<uint16_t>(w >> 48));
}

#ifdef HDPL_CC
HDPL_KEYWORD_DEVICE inline uint16_t maskLaneU16(vuint16m1_t v, size_t index) {
    uint32_t bits;
    const size_t vl = __riscv_vsetvl_e16m1(32);
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(v), "r"(index), "r"(vl));
    return static_cast<uint16_t>(bits);
}
#endif

HDPL_KEYWORD_DEVICE inline void scanMaskRange(Context &ctx, unsigned spaceId, uint64_t byteOffset, unsigned blocks,
                                              unsigned bitOffset, BlockMask &zeros, BlockMask *hidden) {
    if (blocks == 0u) {
        return;
    }
#ifdef HDPL_CC
    if (ctx.hartId % 4u != 0u) {
        return;
    }

    struct Chunk {
        unsigned start;
        unsigned count;
    };

    // At most 128 blocks: 8 x 16 + 3 x 4 + 3 x 1 = 14 chunks max.
    Chunk chunks[16];
    unsigned numChunks = 0u;
    unsigned pos       = 0u;
    device::barrier::alignCmdInThisCore(ctx);
    while (pos < blocks) {
        const unsigned rem  = blocks - pos;
        const uint64_t gm   = ctx.getMemSpaceBuffer(spaceId, byteOffset + uint64_t(pos) * 2048ULL);
        const uint64_t sm16 = (uint64_t(pos) * 2048ULL) / 16ULL;
        const unsigned sig  = 210u + numChunks;
        unsigned step       = 1u;
        if (rem >= 16u) {
            tiiny::cmd::LoadCmd<tiiny::cmd::LinearDma<32768>>::issue(ctx, gm, sm16, sig);
            step = 16u;
        } else if (rem >= 4u) {
            tiiny::cmd::LoadCmd<tiiny::cmd::LinearDma<8192>>::issue(ctx, gm, sm16, sig);
            step = 4u;
        } else {
            tiiny::cmd::LoadCmd<tiiny::cmd::LinearDma<2048>>::issue(ctx, gm, sm16, sig);
        }
        chunks[numChunks++] = {pos, step};
        pos += step;
    }
    const vuint16m1_t zeroInit = __riscv_vmv_v_x_u16m1(0u, 32);
    const vuint16m1_t maxInit  = __riscv_vmv_v_x_u16m1(0xFFFFu, 32);
    for (unsigned c = 0u; c < numChunks; ++c) {
        tiiny::sync::wait(210u + c);
        device::barrier::rvWaitForSyncCmdDone(ctx);
        for (unsigned b = 0u; b < chunks[c].count; ++b) {
            const unsigned blockIdx = chunks[c].start + b;
            const auto *ptr         = reinterpret_cast<const uint16_t *>(uint64_t(blockIdx) * 2048ULL);
            const vuint16m8_t v0    = __riscv_vle16_v_u16m8(ptr + 0, 256);
            const vuint16m8_t v1    = __riscv_vle16_v_u16m8(ptr + 256, 256);
            const vuint16m8_t v2    = __riscv_vle16_v_u16m8(ptr + 512, 256);
            const vuint16m8_t v3    = __riscv_vle16_v_u16m8(ptr + 768, 256);
            const vuint16m8_t hi01  = __riscv_vmaxu_vv_u16m8(v0, v1, 256);
            const vuint16m8_t hi23  = __riscv_vmaxu_vv_u16m8(v2, v3, 256);
            const vuint16m8_t hiAll = __riscv_vmaxu_vv_u16m8(hi01, hi23, 256);
            const vuint16m1_t maxV  = __riscv_vredmaxu_vs_u16m8_u16m1(hiAll, zeroInit, 256);
            const uint16_t maxBits  = maskLaneU16(maxV, 0);
            if (maxBits == 0u) {
                zeros.set(bitOffset + blockIdx);
            } else if (hidden != nullptr && maxBits >= 0xFBFFu && maxBits <= 0xFC00u) {
                const vuint16m8_t lo01  = __riscv_vminu_vv_u16m8(v0, v1, 256);
                const vuint16m8_t lo23  = __riscv_vminu_vv_u16m8(v2, v3, 256);
                const vuint16m8_t loAll = __riscv_vminu_vv_u16m8(lo01, lo23, 256);
                const vuint16m1_t minV  = __riscv_vredminu_vs_u16m8_u16m1(loAll, maxInit, 256);
                const uint16_t minBits  = maskLaneU16(minV, 0);
                if (minBits >= 0xFBFFu) {
                    hidden->set(bitOffset + blockIdx);
                }
            }
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
#else
    constexpr unsigned words = 1024u * 2u / sizeof(uint64_t);
    const unsigned wordBase  = static_cast<unsigned>(byteOffset / sizeof(uint64_t));
    device::invalidateDCache(ctx, ctx.getMemSpaceBuffer(spaceId, byteOffset), uint64_t(blocks) * 2048ULL);
    device::barrier::alignRvInThisCore(ctx, false);
    for (unsigned block = 0u; block < blocks; ++block) {
        uint64_t orBits = 0;
        bool allHidden  = hidden != nullptr;
        for (unsigned j = 0u; j < words; ++j) {
            const uint64_t w = readScalarInGm(ctx, spaceId, 8, wordBase + block * words + j, false);
            orBits |= w;
            if (allHidden && !isHiddenWord(w)) {
                allHidden = false;
            }
        }
        if (!orBits) {
            zeros.set(bitOffset + block);
        }
        if (allHidden) {
            hidden->set(bitOffset + block);
        }
    }
#endif
}

} // namespace tiiny_attn
