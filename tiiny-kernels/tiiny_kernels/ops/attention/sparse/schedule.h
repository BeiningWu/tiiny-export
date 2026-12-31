#pragma once
// Sparse Q768 (paired Q384) and trailing Q384/Q128 schedulers reusing the unified q384/q128 block library.
// Walks arbitrary sorted KV block lists `selected[0..count-1]` with next-block K prefetch via slots[BlockSlots::NextKey].

#include "mask.h"

namespace sparse {

template<unsigned Rows>
HDPL_KEYWORD_DEVICE inline void windowGroup(Context &ctx, const uint64_t *ports, unsigned row, unsigned head,
                                            const uint8_t *selected, unsigned count, const BlockMask &zeros,
                                            bool pendingStore, bool lastStore
#if SPLIT_KV
                                            ,
                                            unsigned pBlocks = 0
#endif
) {
    using namespace tiled;
    if (count == 0) {
        return;
    }
#if SPLIT_KV
    uint64_t slots[BlockSlots::SplitCount] = {};
#else
    uint64_t slots[BlockSlots::Count] = {};
#endif
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;

    ctx.variableMemSpaces = slots;
    const unsigned index  = ctx.coreId * HeadsPerCore + head;
#if !SPLIT_KV
    const uint64_t offset = index * HeadBytes;
#endif
    const uint64_t query = index * QueryPitch + uint64_t(row) * 256;
    loadQueries<Rows>(ctx, ports[Ports::Query] + query, pendingStore);
    for (unsigned t = 0; t < count; ++t) {
        const unsigned cur = selected[t];
        const bool more    = t + 1 < count;
        const unsigned nxt = more ? selected[t + 1] : cur;
#if SPLIT_KV
        setSplitKvSlotsPair(slots, ports, index, cur, nxt, pBlocks);
#else
        slots[BlockSlots::Key]     = ports[Ports::Key] + offset + uint64_t(cur) * 1024;
        slots[BlockSlots::Value]   = ports[Ports::Value] + offset + uint64_t(cur) * 1024;
        slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(cur) * 2048;
        slots[BlockSlots::NextKey] = ports[Ports::Key] + offset + uint64_t(nxt) * 1024;
#endif
        if (Rows == 384) {
            slots[BlockSlots::ZeroMask] = zeros.test(cur);
            if (!t) {
                slots[BlockSlots::Flags] = 32ULL;
            } else {
                slots[BlockSlots::Flags] = uint64_t(t > 1) | (uint64_t(more) << 1) | (uint64_t(t == 1) << 2) | (uint64_t(!more) << 3) |
                                           (uint64_t(more) << 4);
                if (slots[BlockSlots::ZeroMask]) {
                    (t & 1) ? stream_pong(ctx) : stream_ping(ctx);
                } else {
                    (t & 1) ? full_pong(ctx) : full_ping(ctx);
                }
                continue;
            }
        }
        compute<Rows>(ctx, t, more);
    }
    storeOutputs<Rows>(ctx, ports[OutputPort] + query, lastStore);
    ctx.variableMemSpaces = ports;
}

HDPL_KEYWORD_DEVICE inline bool pairedGroup(Context &ctx, const uint64_t *ports, unsigned row, unsigned head,
                                            const uint8_t *selected, unsigned count, const BlockMask &zeros,
                                            bool pendingStore, bool lastStore
#if SPLIT_KV
                                            ,
                                            unsigned pBlocks = 0
#endif
) {
    using namespace tiled;
    if (count == 0) {
        if (pendingStore) {
            drainPairedOutputs(ctx);
        }
        return false;
    }
    if (count == 1) {
        if (pendingStore) {
            drainPairedOutputs(ctx);
        }
#if SPLIT_KV
        windowGroup<384>(ctx, ports, row, head, selected, 1, zeros, false, true, pBlocks);
        windowGroup<384>(ctx, ports, row + 384, head, selected, 1, zeros, false, true, pBlocks);
#else
        windowGroup<384>(ctx, ports, row, head, selected, 1, zeros, false, true);
        windowGroup<384>(ctx, ports, row + 384, head, selected, 1, zeros, false, true);
#endif
        return false;
    }
#if SPLIT_KV
    uint64_t slots[BlockSlots::SplitCount] = {};
#else
    uint64_t slots[BlockSlots::Count] = {};
#endif
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;

    ctx.variableMemSpaces    = slots;
    constexpr uint64_t delta = 384 * 256;
    const unsigned index     = ctx.coreId * HeadsPerCore + head;
#if !SPLIT_KV
    const uint64_t offset = index * HeadBytes;
#endif
    const uint64_t query = index * QueryPitch + uint64_t(row) * 256;
    for (unsigned t = 0; t < count; ++t) {
        const unsigned cur = selected[t];
        const bool more    = t + 1 < count;
        const unsigned nxt = more ? selected[t + 1] : cur;
#if SPLIT_KV
        setSplitKvSlotsPair(slots, ports, index, cur, nxt, pBlocks);
#else
        slots[BlockSlots::Key]     = ports[Ports::Key] + offset + uint64_t(cur) * 1024;
        slots[BlockSlots::Value]   = ports[Ports::Value] + offset + uint64_t(cur) * 1024;
        slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(cur) * 2048;
        slots[BlockSlots::NextKey] = ports[Ports::Key] + offset + uint64_t(nxt) * 1024;
#endif
        slots[BlockSlots::ZeroMask] = zeros.test(cur);
        if (!t) {
            slots[BlockSlots::Flags] = 0ULL;
            loadQueries<384>(ctx, ports[Ports::Query] + query, pendingStore, pendingStore);
            slots[BlockSlots::ZeroMask] ? left_first_stream(ctx) : left_first_full(ctx);
            loadQueries<384>(ctx, ports[Ports::Query] + query + delta, false);
            slots[BlockSlots::ZeroMask] ? right_first_stream(ctx) : right_first_full(ctx);
        } else {
            const uint64_t transFlags = uint64_t(!more) << 3;
            slots[BlockSlots::Flags]  = 1ULL | 2ULL | transFlags;
            if (slots[BlockSlots::ZeroMask]) {
                (t & 1) ? left_stream_pong(ctx) : left_stream_ping(ctx);
            } else {
                (t & 1) ? left_full_pong(ctx) : left_full_ping(ctx);
            }
            slots[BlockSlots::Flags] = 1ULL | (uint64_t(more) << 1) | transFlags | (uint64_t(more) << 4);
            if (slots[BlockSlots::ZeroMask]) {
                (t & 1) ? right_stream_pong(ctx) : right_stream_ping(ctx);
            } else {
                (t & 1) ? right_full_pong(ctx) : right_full_ping(ctx);
            }
        }
    }
    storeOutputs<384, Output, OutputDone, true>(ctx, ports[OutputPort] + query, false);
    storeOutputs<384, tiled_output::Second * 16, OutputDone2, false>(ctx, ports[OutputPort] + query + delta, false);
    ctx.variableMemSpaces = ports;
    if (lastStore) {
        drainPairedOutputs(ctx);
        return false;
    }
    return true;
}

} // namespace sparse
