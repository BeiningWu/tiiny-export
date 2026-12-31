#define DUAL_DECLARE(name) HDPL_KEYWORD_DEVICE void name(Context &)
DUAL_DECLARE(left_first_stream);
DUAL_DECLARE(left_first_full);
DUAL_DECLARE(right_first_stream);
DUAL_DECLARE(right_first_full);
DUAL_DECLARE(left_full_ping);
DUAL_DECLARE(left_full_pong);
DUAL_DECLARE(left_stream_ping);
DUAL_DECLARE(left_stream_pong);
DUAL_DECLARE(right_full_ping);
DUAL_DECLARE(right_full_pong);
DUAL_DECLARE(right_stream_ping);
DUAL_DECLARE(right_stream_pong);
#undef DUAL_DECLARE

#include "../block_mask.h"

namespace tiled {
HDPL_KEYWORD_DEVICE void pairedWindows(Context &ctx, const uint64_t *ports, unsigned row, unsigned blocks,
                                       tiiny_attn::BlockMask zeros
#if SPLIT_KV
                                       ,
                                       unsigned pBlocks = 0
#endif
) {
#if SPLIT_KV
    uint64_t slots[BlockSlots::SplitCount] = {};
#else
    uint64_t slots[BlockSlots::Count] = {};
#endif
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;

    ctx.variableMemSpaces    = slots;
    constexpr uint64_t delta = 384 * 256;
    for (unsigned head = 0; head < HeadsPerCore; head += 4) {
        const unsigned group = (head + 4 <= HeadsPerCore) ? head : (HeadsPerCore - 4);
        const unsigned index = ctx.coreId * HeadsPerCore + group;
#if !SPLIT_KV
        const uint64_t offset = index * HeadBytes;
#endif
        const uint64_t query = index * QueryPitch + uint64_t(row) * 256;
        for (unsigned i = 0; i < blocks; ++i) {
            const bool more = i + 1 < blocks;
#if SPLIT_KV
            setSplitKvSlots(slots, ports, index, i, pBlocks, blocks);
#else
            slots[BlockSlots::Key]     = ports[Ports::Key] + offset + uint64_t(i) * 1024;
            slots[BlockSlots::Value]   = ports[Ports::Value] + offset + uint64_t(i) * 1024;
            slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(i) * 2048;
            slots[BlockSlots::NextKey] = slots[BlockSlots::Key] + (more ? 1024 : 0);
#endif
            slots[BlockSlots::ZeroMask] = zeros.test(i);
            if (!i) {
                slots[BlockSlots::Flags] = 0ULL;
                loadQueries<384>(ctx, ports[Ports::Query] + query, head != 0, head != 0);
                slots[BlockSlots::ZeroMask] ? left_first_stream(ctx) : left_first_full(ctx);
                loadQueries<384>(ctx, ports[Ports::Query] + query + delta, false);
                slots[BlockSlots::ZeroMask] ? right_first_stream(ctx) : right_first_full(ctx);
            } else {
                // Output is already in Distributed layout after first_paired (bit 2 = 0); bit 3 exits on the last
                // block. right_first preloads WB Bank 0 for i == 1 left, so bit 0 is always 1.
                // Bit 4 enables next-block K GM prefetch on right.
                const uint64_t transFlags = uint64_t(!more) << 3;
                slots[BlockSlots::Flags]  = 1ULL | 2ULL | transFlags;
                if (slots[BlockSlots::ZeroMask]) {
                    (i & 1) ? left_stream_pong(ctx) : left_stream_ping(ctx);
                } else {
                    (i & 1) ? left_full_pong(ctx) : left_full_ping(ctx);
                }
                slots[BlockSlots::Flags] = 1ULL | (uint64_t(more) << 1) | transFlags | (uint64_t(more) << 4);
                if (slots[BlockSlots::ZeroMask]) {
                    (i & 1) ? right_stream_pong(ctx) : right_stream_ping(ctx);
                } else {
                    (i & 1) ? right_full_pong(ctx) : right_full_ping(ctx);
                }
            }
        }
        storeOutputs<384, Output, OutputDone, true>(ctx, ports[OutputPort] + query, false);
        storeOutputs<384, tiled_output::Second * 16, OutputDone2, false>(ctx, ports[OutputPort] + query + delta, false);
        if (head + 4 >= HeadsPerCore) {
            drainPairedOutputs(ctx);
        }
    }
    barrier::alignCmdInThisCore(ctx);
    barrier::rvWaitForAllCmd(ctx);
    ctx.variableMemSpaces = ports;
}
} // namespace tiled
