#pragma once
#include <hmipu_vector.h>

// Pipelined LocalDma64 tail-zeroing of unaligned 1024-token HMFP8 KV cache segments.
namespace tiled {
template<unsigned Capacity, uint64_t HeadBytes>
HDPL_KEYWORD_DEVICE void zeroKvSegmentTail(Context &ctx, int len, unsigned blocks, unsigned pK, unsigned pV) {
    if (len <= 0 || blocks == 0u) {
        return;
    }
    const unsigned start64 = ((static_cast<unsigned>(len) + 63u) / 64u) * 64u;
    const unsigned end     = blocks * 1024u;
    if (start64 >= end) {
        return;
    }
    if (ctx.hartId % 4u == 0u) {
        auto zeroVec = __riscv_vmv_v_x_u8m1(0u, 64);
        for (unsigned r = 0u; r < 128u; ++r) {
            __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(WindowConfig::Sm::ZeroTail + uint64_t(r) * 64ULL), zeroVec, 64);
        }
        device::barrier::rvWaitForRvvDone(ctx);
        using TailStore           = tiiny::cmd::StoreCmd<tiiny::cmd::LocalDma64<128, Capacity, 64>>;
        const unsigned globalTile = ctx.coreId * 4u + ctx.tileId;
        for (unsigned h = globalTile; h < WindowConfig::KvHeads; h += 8u) {
            const unsigned ports[2] = {pK, pV};
            for (unsigned idx = 0u; idx < 2u; ++idx) {
                const uint64_t base = ctx.variableMemSpaces[ports[idx]] + uint64_t(h) * HeadBytes;
                unsigned nIssued    = 0u;
                for (unsigned col = start64; col < end; col += 64u) {
                    TailStore::issue(ctx, WindowConfig::Sm::ZeroTail / 16, base + uint64_t(col), 210ULL + nIssued);
                    ++nIssued;
                }
                for (unsigned s = 0u; s < nIssued; ++s) {
                    tiiny::sync::wait(210ULL + s);
                }
            }
        }
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
}
} // namespace tiled
