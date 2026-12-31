// Unified device entry for D=256 Q768xK1024 (head_group = 4) top-p sparse paired deferred-norm attention.
#include <tiiny/entry.h>
#include "device/DCacheUtil.h"

#include "d256_config_gen.h"
#include "layout.h"
#include "transfer.h"

#include "../../sparse/mask.h"
#include "../../sparse/router.h"

#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose.h>

#include "../../tiled/probability.h"

#define D256_DECL(role)                                  \
    TK_DEVICE void d256_##role##_first(Context &);       \
    TK_DEVICE void d256_##role##_full_ping(Context &);   \
    TK_DEVICE void d256_##role##_full_pong(Context &);   \
    TK_DEVICE void d256_##role##_stream_ping(Context &); \
    TK_DEVICE void d256_##role##_stream_pong(Context &)

D256_DECL(solo);
D256_DECL(left);
D256_DECL(right);
#undef D256_DECL

namespace d256 {

TK_DEVICE void sparsePairedGroup(Context &ctx, const uint64_t *ports, unsigned row, unsigned head,
                                 const uint8_t *selected, unsigned count,
                                 const sparse::BlockMask &zeros) {
    if (count == 0) {
        return;
    }
    uint64_t slots[BlockSlots::Count] = {};
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;
    ctx.variableMemSpaces                                          = slots;
    constexpr uint64_t delta                                       = 384ULL * 512ULL;
    const unsigned index                                           = ctx.coreId * HeadsPerCore + head;
    const uint64_t kvOffset                                        = index * HeadBytes;
    const uint64_t qBase                                           = index * QueryPitch + uint64_t(row) * 512ULL;

    for (unsigned t = 0; t < count; ++t) {
        const unsigned cur         = selected[t];
        const bool more            = t + 1 < count;
        const unsigned nxt         = more ? selected[t + 1] : cur;
        slots[BlockSlots::Key]     = ports[Ports::Key] + kvOffset + uint64_t(cur) * 1024ULL;
        slots[BlockSlots::Value]   = ports[Ports::Value] + kvOffset + uint64_t(cur) * 1024ULL;
        slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(cur) * 2048ULL;
        slots[BlockSlots::NextKey] = ports[Ports::Key] + kvOffset + uint64_t(nxt) * 1024ULL;
        if (t == 0) {
            loadQueries256(ctx, ports[Ports::Query] + qBase, false);
            slots[BlockSlots::Flags] = 0;
            d256_left_first(ctx);
            loadQueries256(ctx, ports[Ports::Query] + qBase + delta, false);
            slots[BlockSlots::Flags] = more ? 16ULL : 0ULL;
            d256_right_first(ctx);
        } else {
            const uint64_t transFlags = (uint64_t(t == 1) << 2) | (uint64_t(!more) << 3);
            const bool isZero         = more && zeros.test(cur);
            // Left: uses preloaded K on t > 1, always preloads K_t step 0 for right, never prefetches K_{t+1}.
            slots[BlockSlots::Flags] = uint64_t(t > 1) | 2ULL | transFlags;
            if (isZero) {
                (t & 1) ? d256_left_stream_pong(ctx) : d256_left_stream_ping(ctx);
            } else {
                (t & 1) ? d256_left_full_pong(ctx) : d256_left_full_ping(ctx);
            }
            // Right: always uses left's preloaded K_t, prefetches & preloads K_{t+1} when more.
            slots[BlockSlots::Flags] = 1ULL | (uint64_t(more) << 1) | transFlags | (uint64_t(more) << 4);
            if (isZero) {
                (t & 1) ? d256_right_stream_pong(ctx) : d256_right_stream_ping(ctx);
            } else {
                (t & 1) ? d256_right_full_pong(ctx) : d256_right_full_ping(ctx);
            }
        }
    }
    storeOutputs256<sm::OLeft>(ctx, ports[Ports::Output] + qBase, true);
    storeOutputs256<sm::ORight>(ctx, ports[Ports::Output] + qBase + delta, true);
    ctx.variableMemSpaces = ports;
}

TK_DEVICE void sparseSoloGroup(Context &ctx, const uint64_t *ports, unsigned row, unsigned head,
                               const uint8_t *selected, unsigned count,
                               const sparse::BlockMask &zeros) {
    if (count == 0) {
        return;
    }
    uint64_t slots[BlockSlots::Count] = {};
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;
    ctx.variableMemSpaces                                          = slots;
    const unsigned index                                           = ctx.coreId * HeadsPerCore + head;
    const uint64_t kvOffset                                        = index * HeadBytes;
    const uint64_t qBase                                           = index * QueryPitch + uint64_t(row) * 512ULL;

    loadQueries256(ctx, ports[Ports::Query] + qBase, false);
    for (unsigned t = 0; t < count; ++t) {
        const unsigned cur         = selected[t];
        const bool more            = t + 1 < count;
        const unsigned nxt         = more ? selected[t + 1] : cur;
        slots[BlockSlots::Key]     = ports[Ports::Key] + kvOffset + uint64_t(cur) * 1024ULL;
        slots[BlockSlots::Value]   = ports[Ports::Value] + kvOffset + uint64_t(cur) * 1024ULL;
        slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(cur) * 2048ULL;
        slots[BlockSlots::NextKey] = ports[Ports::Key] + kvOffset + uint64_t(nxt) * 1024ULL;
        if (t == 0) {
            slots[BlockSlots::Flags] = more ? 16ULL : 0ULL;
            d256_solo_first(ctx);
        } else {
            const uint64_t transFlags = (uint64_t(t == 1) << 2) | (uint64_t(!more) << 3);
            const bool isZero         = more && zeros.test(cur);
            slots[BlockSlots::Flags]  = uint64_t(t > 1) | (uint64_t(more) << 1) | transFlags | (uint64_t(more) << 4);
            if (isZero) {
                (t & 1) ? d256_solo_stream_pong(ctx) : d256_solo_stream_ping(ctx);
            } else {
                (t & 1) ? d256_solo_full_pong(ctx) : d256_solo_full_ping(ctx);
            }
        }
    }
    storeOutputs256<sm::OLeft>(ctx, ports[Ports::Output] + qBase, true);
    ctx.variableMemSpaces = ports;
}

} // namespace d256

TK_KERNEL() {
    using namespace d256;
    static_assert(Config::Heads % 8 == 0);
    using namespace sparse;
    const int n = static_cast<int>(readScalarInGm(ctx, Spaces::ActiveTokens, 4, 0, true, 4, Capacity));
    if (n <= 0 || n > static_cast<int>(Capacity)) {
        return;
    }

    float p;
    if constexpr (Config::RequestedPFp16) {
        const auto bits = readScalarInGm(ctx, Spaces::RequestedP, 4, 0, false, 4, 0x3c00u);
        p               = fp16ToF32(static_cast<uint16_t>(bits));
    } else {
        union {
            uint32_t bits;
            float value;
        } pCtl;

        pCtl.bits = static_cast<uint32_t>(readScalarInGm(ctx, Spaces::RequestedP, 4, 0, false, 4, 0x3f800000u));
        p         = pCtl.value;
    }
    if (!(p <= 1.0f)) {
        p = 1.0f;
    } else if (p < 0.0f) {
        p = 0.0f;
    }

    const unsigned blocks = (static_cast<unsigned>(n) + 1023u) / 1024u;
    BlockMask zeros{}, hidden{};
    scanMaskBlocks(ctx, Spaces::Mask, blocks, zeros, hidden);

    constexpr unsigned QPairs        = Config::QPairs;
    constexpr unsigned ScoreCols     = Config::ScoreCols;
    constexpr unsigned GroupsPerCore = HeadsPerCore / 4u;
    constexpr float ScoreScale       = Config::ScoreScale;
    static_assert(QPairs == (Capacity + 767u) / 768u && ScoreCols == 128);

    const uint64_t scoresBase      = ctx.getMemSpaceBuffer(Spaces::Scores, 0);
    const uint64_t coreScoreOffset = uint64_t(ctx.coreId) * GroupsPerCore * QPairs * ScoreCols * sizeof(uint16_t);
    const uint64_t coreScoreBytes  = uint64_t(GroupsPerCore) * QPairs * ScoreCols * sizeof(uint16_t);
    device::barrier::alignCmdInThisCore(ctx);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    device::invalidateDCache(ctx, scoresBase + coreScoreOffset, coreScoreBytes);
    device::barrier::alignRvInThisCore(ctx, false);

    const auto *ports = ctx.variableMemSpaces;
    const auto saved  = ctx.numOfInput;
    ctx.numOfInput    = BlockSlots::Inputs;

    uint8_t selected[ScoreCols];
    const auto *scoresPtr = reinterpret_cast<const uint16_t *>(scoresBase);
    unsigned row          = 0;
    for (; row + 384u < static_cast<unsigned>(n) && row + 768u <= Capacity; row += 768u) {
        const unsigned pairIdx = row / 768u;
        for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
            const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
            const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
            const unsigned count =
                selectSparseBlocks(scoresRow, blocks, row, 768u, static_cast<unsigned>(n), p, ScoreScale, hidden, selected);
            sparsePairedGroup(ctx, ports, row, head, selected, count, zeros);
        }
        device::barrier::alignCmdInThisCore(ctx);
        device::barrier::rvWaitForAllCmd(ctx);
    }

    for (; row < static_cast<unsigned>(n); row += 384u) {
        const unsigned pairIdx = row / 768u;
        for (unsigned head = 0; head < HeadsPerCore; head += 4u) {
            const unsigned group      = ctx.coreId * GroupsPerCore + head / 4u;
            const uint16_t *scoresRow = scoresPtr + (uint64_t(group) * QPairs + pairIdx) * ScoreCols;
            const unsigned count =
                selectSparseBlocks(scoresRow, blocks, row, 384u, static_cast<unsigned>(n), p, ScoreScale, hidden, selected);
            sparseSoloGroup(ctx, ports, row, head, selected, count, zeros);
        }
        device::barrier::alignCmdInThisCore(ctx);
        device::barrier::rvWaitForAllCmd(ctx);
    }

    ctx.numOfInput = saved;
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
