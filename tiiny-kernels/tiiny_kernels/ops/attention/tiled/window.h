#include "../block_mask.h"

namespace tiled {
template<unsigned Rows>
HDPL_KEYWORD_DEVICE void window(Context &ctx, const uint64_t *ports, unsigned row, unsigned blocks,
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
    // Mode 3 enables the pipelined score transfer and direct exponent lookup.
    slots[BlockSlots::StreamMode] = slots[BlockSlots::SoftmaxMode] = 3;

    ctx.variableMemSpaces = slots;
    for (unsigned head = 0; head < HeadsPerCore; head += 4) {
        const unsigned group = (head + 4 <= HeadsPerCore) ? head : (HeadsPerCore - 4);
        const unsigned index = ctx.coreId * HeadsPerCore + group;
#if !SPLIT_KV
        const uint64_t offset = index * HeadBytes;
#endif
        const uint64_t query = index * QueryPitch + uint64_t(row) * 256;
        loadQueries<Rows>(ctx, ports[Ports::Query] + query, head != 0);
        for (unsigned i = 0; i < blocks; ++i) {
            bool more = i + 1 < blocks;
#if SPLIT_KV
            setSplitKvSlots(slots, ports, index, i, pBlocks, blocks);
#else
            slots[BlockSlots::Key]     = ports[Ports::Key] + offset + uint64_t(i) * 1024;
            slots[BlockSlots::Value]   = ports[Ports::Value] + offset + uint64_t(i) * 1024;
            slots[BlockSlots::Mask]    = ports[Ports::Mask] + uint64_t(i) * 2048;
            slots[BlockSlots::NextKey] = slots[BlockSlots::Key] + (more ? 1024 : 0);
#endif
            if (Rows == 384) {
                slots[BlockSlots::ZeroMask] = zeros.test(i);
                if (!i) {
                    slots[BlockSlots::Flags] = SINGLE_WINDOW ? 0ULL : 32ULL;
                } else {
                    // Private slot. Bits 0..1 manage K prefix preload; bits 2..3 enter/exit transposed Output;
                    // bit 4 enables next-block K GM prefetch.
                    slots[BlockSlots::Flags] = uint64_t(i > 1) | (uint64_t(more) << 1) | (uint64_t(i == 1) << 2) |
                                               (uint64_t(!more) << 3) | (uint64_t(more) << 4);
                    if (slots[BlockSlots::ZeroMask]) {
                        (i & 1) ? stream_pong(ctx) : stream_ping(ctx);
                    } else {
                        (i & 1) ? full_pong(ctx) : full_ping(ctx);
                    }
                    continue;
                }
            }
            compute<Rows>(ctx, i, more);
        }
        storeOutputs<Rows>(ctx, ports[OutputPort] + query, head + 4 >= HeadsPerCore);
    }
    barrier::alignCmdInThisCore(ctx);
    barrier::rvWaitForAllCmd(ctx);
    ctx.variableMemSpaces = ports;
}
} // namespace tiled
