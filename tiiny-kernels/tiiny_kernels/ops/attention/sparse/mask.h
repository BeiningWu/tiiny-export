#pragma once
// 128-bit KV block mask supporting up to 131072 tokens (128 x K1024 blocks).
// Scans attn_key_mask once per kernel invocation to detect:
//   - zeros: all 1024 FP16 mask entries are 0x0000 (enables zero-mask score fast path)
//   - hidden: all 1024 FP16 mask entries are <= -65504 (fully masked block, skipped by router)

#include "../block_mask.h"
#include "../mask_scan.h"

namespace sparse {

using tiiny_attn::BlockMask;
using tiiny_attn::isHiddenFp16;
using tiiny_attn::isHiddenWord;

HDPL_KEYWORD_DEVICE inline void scanMaskBlocks(Context &ctx, unsigned maskSpace, unsigned blocks, BlockMask &zeros, BlockMask &hidden) {
    zeros  = {};
    hidden = {};
    tiiny_attn::scanMaskRange(ctx, maskSpace, 0ULL, blocks, 0u, zeros, &hidden);
}

#if SPLIT_KV
HDPL_KEYWORD_DEVICE inline void scanSplitMaskBlocks(
    Context &ctx, unsigned pBlocks, unsigned cBlocks, BlockMask &zeros, BlockMask &hidden) {
    zeros  = {};
    hidden = {};
    if (pBlocks > 0u) {
        tiiny_attn::scanMaskRange(ctx, tiled::Spaces::Mask, 0ULL, pBlocks, 0u, zeros, &hidden);
    }
    if (cBlocks > 0u) {
        tiiny_attn::scanMaskRange(
            ctx, tiled::Spaces::Mask, uint64_t(tiled::PrefixCapacity) * 2ULL, cBlocks, pBlocks, zeros, &hidden);
    }
}
#endif

} // namespace sparse
