#ifndef RECTANGULAR
#define RECTANGULAR 0
#endif
#ifndef TRIM_MASK_TAIL
#define TRIM_MASK_TAIL 0
#endif

static_assert(tiled::WindowConfig::Sm::MaskScan == 0);

#if SPLIT_KV
#include "../mask_scan.h"
#include "tail_zero.h"

HDPL_KEYWORD_DEVICE tiiny_attn::BlockMask scanSplitZeroMaskBlocks(Context &ctx, unsigned pBlocks, unsigned cBlocks) {
    tiiny_attn::BlockMask flags{};
    if (pBlocks > 0u) {
        tiiny_attn::scanMaskRange(ctx, tiled::Spaces::Mask, 0ULL, pBlocks, 0u, flags, nullptr);
    }
    if (cBlocks > 0u) {
        tiiny_attn::scanMaskRange(
            ctx, tiled::Spaces::Mask, uint64_t(tiled::PrefixCapacity) * 2ULL, cBlocks, pBlocks, flags, nullptr);
    }
    return flags;
}
#elif WIDE_MASK
#include "../mask_scan.h"

HDPL_KEYWORD_DEVICE tiiny_attn::BlockMask scanZeroMaskBlocks128(Context &ctx, int32_t length) {
    tiiny_attn::BlockMask flags{};
    if (length <= 0 || length > static_cast<int32_t>(tiled::Capacity)) {
        return flags;
    }
    const unsigned blocks = (static_cast<unsigned>(length) + 1023u) / 1024u;
    tiiny_attn::scanMaskRange(ctx, tiled::Spaces::Mask, 0ULL, blocks, 0u, flags, nullptr);
    return flags;
}
#endif

TK_KERNEL() {
    using namespace tiled;
#if SPLIT_KV
    const int qLen    = static_cast<int>(readScalarInGm(ctx, Spaces::QueryLength, 4, 0, true, 4, QCapacity));
    const int pastLen = static_cast<int>(readScalarInGm(ctx, Spaces::PastLength, 4, 0, true, 4, PrefixCapacity));
    const int curLen  = static_cast<int>(readScalarInGm(ctx, Spaces::CurLength, 4, 0, true, 4, CurCapacity));
    if (qLen > 0 && qLen <= static_cast<int>(QCapacity) && pastLen >= 0 && pastLen <= static_cast<int>(PrefixCapacity) &&
        curLen >= 0 && curLen <= static_cast<int>(CurCapacity) && (pastLen > 0 || curLen > 0)) {
        const unsigned pBlocks = pastLen > 0 ? static_cast<unsigned>(pastLen + 1023) / 1024u : 0u;
        const unsigned cBlocks = curLen > 0 ? static_cast<unsigned>(curLen + 1023) / 1024u : 0u;
        const unsigned blocks  = pBlocks + cBlocks;
        if constexpr (!WindowConfig::SkipPrefixTailZero) {
            zeroKvSegmentTail<PrefixCapacity, PrefixHeadBytes>(ctx, pastLen, pBlocks, Ports::PrefixKey, Ports::PrefixValue);
        }
        zeroKvSegmentTail<CurCapacity, CurHeadBytes>(ctx, curLen, cBlocks, Ports::CurKey, Ports::CurValue);
        if (ctx.hartId % 4 == 0) {
            const auto saved = ctx.numOfInput;
            const auto zeros = scanSplitZeroMaskBlocks(ctx, pBlocks, cBlocks);
#ifdef HDPL_CC
            tiiny::nl::loadTable(ctx);
            tiiny::sync::wait(tiiny::signals::kNlTableDone);
#endif
            ctx.numOfInput = BlockSlots::SplitInputs;
            unsigned row   = 0;
            if (blocks > 1) {
                for (; row + 768 <= static_cast<unsigned>(qLen); row += 768) {
                    pairedWindows(ctx, ctx.variableMemSpaces, row, blocks, zeros, pBlocks);
                }
            }
            for (; row < static_cast<unsigned>(qLen); row += 384) {
                if (row + 384 > QCapacity || (WindowConfig::ShortTail && row + 128 >= static_cast<unsigned>(qLen))) {
                    window<128>(ctx, ctx.variableMemSpaces, row, blocks, zeros, pBlocks);
                    if constexpr (QCapacity % 384 == 256) {
                        if (row + 128 < static_cast<unsigned>(qLen)) {
                            window<128>(ctx, ctx.variableMemSpaces, row + 128, blocks, zeros, pBlocks);
                        }
                    }
                } else {
                    window<384>(ctx, ctx.variableMemSpaces, row, blocks, zeros, pBlocks);
                }
            }
            ctx.numOfInput = saved;
        }
    }
#else
#if RECTANGULAR
    const int qLen  = static_cast<int>(readScalarInGm(ctx, Spaces::QueryLength, 4, 0, true, 4, QCapacity));
    const int kvLen = static_cast<int>(readScalarInGm(ctx, Spaces::KvLength, 4, 0, false, 4, Capacity));
    if (qLen <= 0 || qLen > static_cast<int>(QCapacity) || kvLen <= 0 || kvLen > static_cast<int>(Capacity)) {
        return;
    }
#else
    int n = static_cast<int>(readScalarInGm(ctx, Spaces::QueryLength, 4, 0, true, 4, Capacity));
    if (n <= 0 || n > static_cast<int>(Capacity)) {
        return;
    }
#endif
    if (ctx.hartId % 4 == 0) {
#if !RECTANGULAR
#if TRIM_MASK_TAIL
        device::invalidateDCache(ctx, ctx.getMemSpaceBuffer(Spaces::Mask, 0), ((uint64_t(n) * 2ULL) + 63ULL) & ~63ULL);
        device::barrier::alignRvInThisCore(ctx, true);
        const auto *mask = reinterpret_cast<const uint16_t *>(ctx.getMemSpaceBuffer(Spaces::Mask, 0));
        auto isMasked    = [](uint16_t bits) -> bool {
            return (bits & 0x8000u) != 0u && (bits & 0x7c00u) >= (29u << 10);
        };
        int trimmed = n;
        while (trimmed > 0 && (trimmed & 3) != 0 && isMasked(mask[trimmed - 1])) {
            --trimmed;
        }
        if (trimmed > 0 && (trimmed & 3) == 0) {
            const auto *mask64 = reinterpret_cast<const uint64_t *>(mask);
            while (trimmed >= 4 && mask64[(trimmed >> 2) - 1] == 0xfbfffbfffbfffbffULL) {
                trimmed -= 4;
            }
            while (trimmed > 0 && isMasked(mask[trimmed - 1])) {
                --trimmed;
            }
        }
        n = trimmed;
#endif
        const int qLen  = n;
        const int kvLen = n;
        if (n > 0) {
#endif
            const auto saved = ctx.numOfInput;
#if WIDE_MASK
            const auto zeros = scanZeroMaskBlocks128(ctx, kvLen);
#else
        static_assert(Spaces::Mask == tiiny_attn::ZeroMaskSpace);
        const tiiny_attn::BlockMask zeros(zeroMaskBlocks(ctx, kvLen));
#endif
#ifdef HDPL_CC
            tiiny::nl::loadTable(ctx);
            tiiny::sync::wait(tiiny::signals::kNlTableDone);
#endif
            ctx.numOfInput        = BlockSlots::Inputs;
            const unsigned blocks = (kvLen + 1023) / 1024;
            unsigned row          = 0;
            if (blocks > 1) {
                for (; row + 768 <= static_cast<unsigned>(qLen); row += 768) {
                    pairedWindows(ctx, ctx.variableMemSpaces, row, blocks, zeros);
                }
            }
            for (; row < static_cast<unsigned>(qLen); row += 384) {
                if (row + 384 > QCapacity || (WindowConfig::ShortTail && row + 128 >= static_cast<unsigned>(qLen))) {
                    window<128>(ctx, ctx.variableMemSpaces, row, blocks, zeros);
                    // A capacity with two 128-row fragments cannot fit a final Q384.
                    if constexpr (QCapacity % 384 == 256) {
                        if (row + 128 < static_cast<unsigned>(qLen)) {
                            window<128>(ctx, ctx.variableMemSpaces, row + 128, blocks, zeros);
                        }
                    }
                } else {
                    window<384>(ctx, ctx.variableMemSpaces, row, blocks, zeros);
                }
            }
            ctx.numOfInput = saved;
#if !RECTANGULAR
        }
#endif
    }
#endif
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
