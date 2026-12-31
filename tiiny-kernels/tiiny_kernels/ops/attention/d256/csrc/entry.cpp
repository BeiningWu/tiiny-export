// Unified device entry for D=256 Q384xKV1024 paired deferred-norm attention.
#include <tiiny/entry.h>
#include "device/DCacheUtil.h"

#include "d256_config_gen.h"
#include "layout.h"
#include "transfer.h"

#include "../../block_mask.h"
#include "../../zero_mask.h"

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
static_assert(Spaces::Mask == tiiny_attn::ZeroMaskSpace);
static_assert(Config::ScanCapacity == (Capacity <= 63488 ? Capacity : 0u));

TK_DEVICE void pairedWindows(Context &ctx, const uint64_t *ports, unsigned row, unsigned blocks,
                             tiiny_attn::BlockMask zeros) {
    uint64_t slots[BlockSlots::Count] = {};
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;
    ctx.variableMemSpaces                                          = slots;
    constexpr uint64_t delta                                       = 384ULL * 512ULL; // 384 rows x 256 FP16 x 2B
    for (unsigned head = 0; head < HeadsPerCore; head += 4) {
        const unsigned group    = (head + 4 <= HeadsPerCore) ? head : (HeadsPerCore - 4);
        const unsigned index    = ctx.coreId * HeadsPerCore + group;
        const uint64_t kvOffset = index * HeadBytes;
        const uint64_t qBase    = index * QueryPitch + uint64_t(row) * 512ULL;
        for (unsigned i = 0; i < blocks; ++i) {
            const bool more            = i + 1 < blocks;
            slots[BlockSlots::Key]     = ports[Ports::Key] + kvOffset + uint64_t(i) * 1024ULL;
            slots[BlockSlots::Value]   = ports[Ports::Value] + kvOffset + uint64_t(i) * 1024ULL;
            slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(i) * 2048ULL;
            slots[BlockSlots::NextKey] = slots[BlockSlots::Key] + (more ? 1024ULL : 0ULL);
            if (i == 0) {
                loadQueries256(ctx, ports[Ports::Query] + qBase, false);
                slots[BlockSlots::Flags] = 0;
                d256_left_first(ctx);
                loadQueries256(ctx, ports[Ports::Query] + qBase + delta, false);
                slots[BlockSlots::Flags] = more ? 16ULL : 0ULL;
                d256_right_first(ctx);
            } else {
                const uint64_t transFlags = (uint64_t(i == 1) << 2) | (uint64_t(!more) << 3);
                const bool isZero         = more && zeros.test(i);
                // Left: uses preloaded K on i > 1, always preloads K_i step 0 for right, never prefetches K_{i+1}.
                slots[BlockSlots::Flags] = uint64_t(i > 1) | 2ULL | transFlags;
                if (isZero) {
                    (i & 1) ? d256_left_stream_pong(ctx) : d256_left_stream_ping(ctx);
                } else {
                    (i & 1) ? d256_left_full_pong(ctx) : d256_left_full_ping(ctx);
                }
                // Right: always uses left's preloaded K_i, prefetches & preloads K_{i+1} when more.
                slots[BlockSlots::Flags] = 1ULL | (uint64_t(more) << 1) | transFlags | (uint64_t(more) << 4);
                if (isZero) {
                    (i & 1) ? d256_right_stream_pong(ctx) : d256_right_stream_ping(ctx);
                } else {
                    (i & 1) ? d256_right_full_pong(ctx) : d256_right_full_ping(ctx);
                }
            }
        }
        storeOutputs256<sm::OLeft>(ctx, ports[Ports::Output] + qBase, true);
        storeOutputs256<sm::ORight>(ctx, ports[Ports::Output] + qBase + delta, true);
    }
    device::barrier::alignCmdInThisCore(ctx);
    device::barrier::rvWaitForAllCmd(ctx);
    ctx.variableMemSpaces = ports;
}

TK_DEVICE void soloWindow(Context &ctx, const uint64_t *ports, unsigned row, unsigned blocks,
                          tiiny_attn::BlockMask zeros) {
    uint64_t slots[BlockSlots::Count] = {};
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;
    ctx.variableMemSpaces                                          = slots;
    for (unsigned head = 0; head < HeadsPerCore; head += 4) {
        const unsigned group    = (head + 4 <= HeadsPerCore) ? head : (HeadsPerCore - 4);
        const unsigned index    = ctx.coreId * HeadsPerCore + group;
        const uint64_t kvOffset = index * HeadBytes;
        const uint64_t qBase    = index * QueryPitch + uint64_t(row) * 512ULL;
        loadQueries256(ctx, ports[Ports::Query] + qBase, head != 0);
        for (unsigned i = 0; i < blocks; ++i) {
            const bool more            = i + 1 < blocks;
            slots[BlockSlots::Key]     = ports[Ports::Key] + kvOffset + uint64_t(i) * 1024ULL;
            slots[BlockSlots::Value]   = ports[Ports::Value] + kvOffset + uint64_t(i) * 1024ULL;
            slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(i) * 2048ULL;
            slots[BlockSlots::NextKey] = slots[BlockSlots::Key] + (more ? 1024ULL : 0ULL);
            if (i == 0) {
                slots[BlockSlots::Flags] = more ? 16ULL : 0ULL;
                d256_solo_first(ctx);
            } else {
                const uint64_t transFlags = (uint64_t(i == 1) << 2) | (uint64_t(!more) << 3);
                const bool isZero         = more && zeros.test(i);
                slots[BlockSlots::Flags]  = uint64_t(i > 1) | (uint64_t(more) << 1) | transFlags | (uint64_t(more) << 4);
                if (isZero) {
                    (i & 1) ? d256_solo_stream_pong(ctx) : d256_solo_stream_ping(ctx);
                } else {
                    (i & 1) ? d256_solo_full_pong(ctx) : d256_solo_full_ping(ctx);
                }
            }
        }
        storeOutputs256<sm::OLeft>(ctx, ports[Ports::Output] + qBase, head + 4 >= HeadsPerCore);
    }
    device::barrier::alignCmdInThisCore(ctx);
    device::barrier::rvWaitForAllCmd(ctx);
    ctx.variableMemSpaces = ports;
}

TK_DEVICE tiiny_attn::BlockMask scanZeroMaskBlocks128(Context &ctx, int32_t length) {
    tiiny_attn::BlockMask flags{};
    if (length <= 2048 || length > static_cast<int32_t>(Capacity)) {
        return flags;
    }
    const unsigned last      = static_cast<unsigned>(length - 1) / 1024u;
    constexpr unsigned words = 1024u * 2u / sizeof(uint64_t);
    device::invalidateDCache(ctx, ctx.getMemSpaceBuffer(Spaces::Mask, 2048), (last - 1u) * 2048u);
    device::barrier::alignRvInThisCore(ctx, false);
    for (unsigned block = 1u; block < last; ++block) {
        uint64_t bits = 0;
        for (unsigned j = 0; j < words; ++j) {
            bits |= readScalarInGm(ctx, Spaces::Mask, 8, block * words + j, false);
        }
        if (!bits) {
            flags.set(block);
        }
    }
    return flags;
}

} // namespace d256

TK_KERNEL() {
    using namespace d256;
    const int n = static_cast<int>(readScalarInGm(ctx, Spaces::ActiveTokens, 4, 0, true, 4, Capacity));
    if (n <= 0 || n > static_cast<int>(Capacity)) {
        return;
    }
    const auto saved = ctx.numOfInput;
    tiiny_attn::BlockMask zeros{};
    if constexpr (Config::ScanCapacity == 0) {
        zeros = scanZeroMaskBlocks128(ctx, n);
    } else {
        zeros = tiiny_attn::BlockMask(zeroMaskBlocks(ctx, n));
    }
    ctx.numOfInput        = BlockSlots::Inputs;
    const unsigned blocks = (static_cast<unsigned>(n) + 1023u) / 1024u;
    unsigned row          = 0;
    if (blocks > 1) {
        for (; row + 384u < static_cast<unsigned>(n) && row + 768u <= Capacity; row += 768u) {
            pairedWindows(ctx, ctx.variableMemSpaces, row, blocks, zeros);
        }
    }
    for (; row < static_cast<unsigned>(n); row += 384u) {
        soloWindow(ctx, ctx.variableMemSpaces, row, blocks, zeros);
    }
    ctx.numOfInput = saved;
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
