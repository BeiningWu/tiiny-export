
#include "mask_scan.h"

// Scan all KV tiles (one bit per 1024 FP16 values) once per invocation before
// changing ctx.variableMemSpaces to the query kernel ABI.
HDPL_KEYWORD_DEVICE uint64_t zeroMaskBlocks(Context &ctx, int32_t length) {
    if (length <= 0 || length > 63488) {
        return 0;
    }
    const unsigned blocks = (static_cast<unsigned>(length) + 1023u) / 1024u;
    tiiny_attn::BlockMask zeros{};
    tiiny_attn::scanMaskRange(ctx, tiiny_attn::ZeroMaskSpace, 0ULL, blocks, 0u, zeros, nullptr);
    return zeros.lo;
}
