// Device entry for Q768 x K1024 (head_group = 4) sparse paired-deferred attention.
#include "window_config_gen.h"
#include <tiiny/entry.h>
#include "device/DCacheUtil.h"

#include "blocks.h"
#include "layout.h"

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/isa/local_dma.h>

#if SPLIT_KV
#include "tail_zero.h"
#endif
#include "output_layout.h"
#include "transfer.h"
#include "paired.h"

#include "mask.h"
#include "router.h"
#include "schedule.h"

namespace sparse {
static_assert(tiled::HeadsPerCore % 4 == 0);
static_assert(tiled::WindowConfig::Sm::MaskScan == 0);

TK_DEVICE_INLINE float requestedP(Context &ctx) {
    constexpr unsigned space = tiled::Spaces::RequestedP;
    float p;
    if constexpr (tiled::WindowConfig::RequestedPFp16) {
        const auto bits = readScalarInGm(ctx, space, 4, 0, false, 4, 0x3c00u);
        p               = fp16ToF32(static_cast<uint16_t>(bits & 0xffffu));
    } else {
        union {
            uint32_t bits;
            float value;
        } control;

        control.bits = static_cast<uint32_t>(readScalarInGm(ctx, space, 4, 0, false, 4, 0x3f800000u));
        p            = control.value;
    }
    if (!(p <= 1.0f)) {
        p = 1.0f;
    } else if (p < 0.0f) {
        p = 0.0f;
    }
    return p;
}
} // namespace sparse

TK_KERNEL() {
    using namespace tiled;
    using namespace sparse;
#if SPLIT_KV
    const int qLen    = static_cast<int>(readScalarInGm(ctx, Spaces::QueryLength, 4, 0, true, 4, QCapacity));
    const int pastLen = static_cast<int>(readScalarInGm(ctx, Spaces::PastLength, 4, 0, true, 4, PrefixCapacity));
    const int curLen  = static_cast<int>(readScalarInGm(ctx, Spaces::CurLength, 4, 0, true, 4, CurCapacity));
    if (qLen <= 0 || qLen > static_cast<int>(QCapacity) || pastLen < 0 || pastLen > static_cast<int>(PrefixCapacity) ||
        curLen <= 0 || curLen > static_cast<int>(CurCapacity)) {
        return;
    }
    const float p = requestedP(ctx);

    const unsigned pBlocks = pastLen > 0 ? static_cast<unsigned>(pastLen + 1023) / 1024u : 0u;
    const unsigned cBlocks = static_cast<unsigned>(curLen + 1023) / 1024u;
    if constexpr (!WindowConfig::SkipPrefixTailZero) {
        zeroKvSegmentTail<PrefixCapacity, PrefixHeadBytes>(ctx, pastLen, pBlocks, Ports::PrefixKey, Ports::PrefixValue);
    }
    zeroKvSegmentTail<CurCapacity, CurHeadBytes>(ctx, curLen, cBlocks, Ports::CurKey, Ports::CurValue);

    if (ctx.hartId % 4 == 0) {
        BlockMask zeros{}, hidden{};
        scanSplitMaskBlocks(ctx, pBlocks, cBlocks, zeros, hidden);
#ifdef HDPL_CC
        tiiny::nl::loadTable(ctx);
        tiiny::sync::wait(tiiny::signals::kNlTableDone);
#endif

        constexpr unsigned QPairs          = (QCapacity + 767u) / 768u;
        constexpr unsigned PrefixMaxBlocks = PrefixCapacity / 1024u;
        constexpr unsigned ScoreCols       = 128u;
        constexpr unsigned GroupsPerCore   = HeadsPerCore / 4u;
        constexpr float ScoreScale         = WindowConfig::ScoreScale;

        const uint64_t scoresBase      = ctx.getMemSpaceBuffer(Spaces::Scores, 0);
        const uint64_t coreScoreOffset = uint64_t(ctx.coreId) * GroupsPerCore * QPairs * ScoreCols * sizeof(uint16_t);
        const uint64_t coreScoreBytes  = uint64_t(GroupsPerCore) * QPairs * ScoreCols * sizeof(uint16_t);
        device::barrier::alignCmdInThisCore(ctx);
        device::barrier::rvWaitForSyncCmdDone(ctx);
        device::invalidateDCache(ctx, scoresBase + coreScoreOffset, coreScoreBytes);
        device::barrier::alignRvInThisCore(ctx, true);

        const auto *ports = ctx.variableMemSpaces;
        const auto saved  = ctx.numOfInput;
        ctx.numOfInput    = BlockSlots::SplitInputs;

        uint8_t selected[128];
        const auto *scoresPtr = reinterpret_cast<const uint16_t *>(scoresBase);
        unsigned row          = 0;
        for (; row + 768u <= static_cast<unsigned>(qLen); row += 768u) {
            const unsigned pairIdx = row / 768u;
            bool pendingPaired     = false;
            for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                const unsigned count =
                    selectSplitSparseBlocks(scoresRow, pBlocks, cBlocks, PrefixMaxBlocks, row, 768u,
                                            static_cast<unsigned>(curLen), p, ScoreScale, hidden, selected);
                pendingPaired = pairedGroup(ctx, ports, row, head, selected, count, zeros, pendingPaired,
                                            head + 4u >= HeadsPerCore, pBlocks);
            }
            if (pendingPaired) {
                drainPairedOutputs(ctx);
            }
            barrier::alignCmdInThisCore(ctx);
            barrier::rvWaitForAllCmd(ctx);
        }

        for (; row < static_cast<unsigned>(qLen); row += 384u) {
            const unsigned pairIdx = row / 768u;
            const bool useShort    = (row + 384u > QCapacity) || (WindowConfig::ShortTail && row + 128u >= static_cast<unsigned>(qLen));
            if (useShort) {
                for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                    const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                    const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                    const unsigned count =
                        selectSplitSparseBlocks(scoresRow, pBlocks, cBlocks, PrefixMaxBlocks, row, 128u,
                                                static_cast<unsigned>(curLen), p, ScoreScale, hidden, selected);
                    windowGroup<128>(ctx, ports, row, head, selected, count, zeros, head != 0,
                                     head + 4u == HeadsPerCore, pBlocks);
                }
                barrier::alignCmdInThisCore(ctx);
                barrier::rvWaitForAllCmd(ctx);
                if constexpr (QCapacity % 384u == 256u) {
                    if (row + 128u < static_cast<unsigned>(qLen)) {
                        for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                            const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                            const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                            const unsigned count      = selectSplitSparseBlocks(
                                scoresRow, pBlocks, cBlocks, PrefixMaxBlocks, row + 128u, 128u,
                                static_cast<unsigned>(curLen), p, ScoreScale, hidden, selected);
                            windowGroup<128>(ctx, ports, row + 128u, head, selected, count, zeros, head != 0,
                                             head + 4u == HeadsPerCore, pBlocks);
                        }
                        barrier::alignCmdInThisCore(ctx);
                        barrier::rvWaitForAllCmd(ctx);
                    }
                }
            } else {
                for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                    const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                    const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                    const unsigned count =
                        selectSplitSparseBlocks(scoresRow, pBlocks, cBlocks, PrefixMaxBlocks, row, 384u,
                                                static_cast<unsigned>(curLen), p, ScoreScale, hidden, selected);
                    windowGroup<384>(ctx, ports, row, head, selected, count, zeros, head != 0,
                                     head + 4u == HeadsPerCore, pBlocks);
                }
                barrier::alignCmdInThisCore(ctx);
                barrier::rvWaitForAllCmd(ctx);
            }
        }
        ctx.numOfInput = saved;
    }
#else
    const int n = static_cast<int>(readScalarInGm(ctx, Spaces::QueryLength, 4, 0, true, 4, Capacity));
    if (n <= 0 || n > static_cast<int>(Capacity)) {
        return;
    }

    const float p = requestedP(ctx);

    if (ctx.hartId % 4 == 0) {
        const unsigned blocks = (static_cast<unsigned>(n) + 1023u) / 1024u;
        BlockMask zeros{}, hidden{};
        scanMaskBlocks(ctx, Spaces::Mask, blocks, zeros, hidden);
#ifdef HDPL_CC
        tiiny::nl::loadTable(ctx);
        tiiny::sync::wait(tiiny::signals::kNlTableDone);
#endif

        constexpr unsigned QPairs        = (Capacity + 767u) / 768u;
        constexpr unsigned ScoreCols     = 128u;
        constexpr unsigned GroupsPerCore = HeadsPerCore / 4u;
        constexpr float ScoreScale       = WindowConfig::ScoreScale;

        const uint64_t scoresBase      = ctx.getMemSpaceBuffer(Spaces::Scores, 0);
        const uint64_t coreScoreOffset = uint64_t(ctx.coreId) * GroupsPerCore * QPairs * ScoreCols * sizeof(uint16_t);
        const uint64_t coreScoreBytes  = uint64_t(GroupsPerCore) * QPairs * ScoreCols * sizeof(uint16_t);
        device::barrier::alignCmdInThisCore(ctx);
        device::barrier::rvWaitForSyncCmdDone(ctx);
        device::invalidateDCache(ctx, scoresBase + coreScoreOffset, coreScoreBytes);
        device::barrier::alignRvInThisCore(ctx, true);

        const auto *ports = ctx.variableMemSpaces;
        const auto saved  = ctx.numOfInput;
        ctx.numOfInput    = BlockSlots::Inputs;

        uint8_t selected[128];
        const auto *scoresPtr = reinterpret_cast<const uint16_t *>(scoresBase);
        unsigned row          = 0;
        for (; row + 768u <= static_cast<unsigned>(n); row += 768u) {
            const unsigned pairIdx = row / 768u;
            bool pendingPaired     = false;
            for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                const unsigned count      = selectSparseBlocks(scoresRow, blocks, row, 768u, static_cast<unsigned>(n),
                                                               p, ScoreScale, hidden, selected);
                pendingPaired             = pairedGroup(ctx, ports, row, head, selected, count, zeros, pendingPaired,
                                                        head + 4u >= HeadsPerCore);
            }
            if (pendingPaired) {
                drainPairedOutputs(ctx);
            }
            barrier::alignCmdInThisCore(ctx);
            barrier::rvWaitForAllCmd(ctx);
        }

        for (; row < static_cast<unsigned>(n); row += 384u) {
            const unsigned pairIdx = row / 768u;
            const bool useShort    = (row + 384u > Capacity) || (WindowConfig::ShortTail && row + 128u >= static_cast<unsigned>(n));
            if (useShort) {
                for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                    const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                    const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                    const unsigned count      = selectSparseBlocks(scoresRow, blocks, row, 128u,
                                                                   static_cast<unsigned>(n), p, ScoreScale, hidden, selected);
                    windowGroup<128>(ctx, ports, row, head, selected, count, zeros, head != 0,
                                     head + 4u == HeadsPerCore);
                }
                barrier::alignCmdInThisCore(ctx);
                barrier::rvWaitForAllCmd(ctx);
                if constexpr (Capacity % 384u == 256u) {
                    if (row + 128u < static_cast<unsigned>(n)) {
                        for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                            const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                            const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                            const unsigned count      = selectSparseBlocks(scoresRow, blocks, row + 128u, 128u,
                                                                           static_cast<unsigned>(n), p, ScoreScale, hidden, selected);
                            windowGroup<128>(ctx, ports, row + 128u, head, selected, count, zeros, head != 0,
                                             head + 4u == HeadsPerCore);
                        }
                        barrier::alignCmdInThisCore(ctx);
                        barrier::rvWaitForAllCmd(ctx);
                    }
                }
            } else {
                for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
                    const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
                    const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
                    const unsigned count      = selectSparseBlocks(scoresRow, blocks, row, 384u,
                                                                   static_cast<unsigned>(n), p, ScoreScale, hidden, selected);
                    windowGroup<384>(ctx, ports, row, head, selected, count, zeros, head != 0,
                                     head + 4u == HeadsPerCore);
                }
                barrier::alignCmdInThisCore(ctx);
                barrier::rvWaitForAllCmd(ctx);
            }
        }
        ctx.numOfInput = saved;
    }
#endif

    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}

#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose.h>

#include "softmax.h"
#include "probability.h"
