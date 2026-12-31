// Device entry for pure-hardware unpadded D=64 Q384xKV1024 attention with fused QK-Norm and RoPE.
#include <tiiny/entry.h>
#include <tiiny/xh2/core/barrier.h>

#include "d64_config_gen.h"
#include "layout.h"
#include "transfer.h"

TK_DEVICE void d64_init_core(Context &ctx, uint64_t mask_base);
TK_DEVICE void d64_prepare_kv(Context &ctx, uint64_t kHeadBase, uint64_t vHeadBase, uint64_t ropeGmAddr,
                              unsigned kvIdx, unsigned n);
TK_DEVICE void d64_run_kv_block(Context &ctx, unsigned kvIdx, bool tail9);

TK_KERNEL() {
    using namespace d64;
    if (ctx.hartId % 4 == 0) {
        constexpr unsigned seqLen = SeqLen;
        const uint64_t *ports     = ctx.variableMemSpaces;
        constexpr unsigned nWin   = (seqLen + 383u) / 384u;
        bool pendingStore         = false;

        d64_init_core(ctx, ports[Ports::Mask]);

        for (unsigned head = 0; head < HeadsPerCore; head += 4) {
            const unsigned headIdx     = ctx.coreId * HeadsPerCore + head;
            const uint64_t headByteOff = uint64_t(headIdx) * 128ULL;
            const uint64_t kHeadBase   = ports[Ports::Key] + headByteOff;
            const uint64_t vHeadBase   = ports[Ports::Value] + headByteOff;
            const uint64_t qHeadBase   = ports[Ports::Query] + headByteOff;
            const uint64_t oHeadBase   = ports[Ports::Output] + headByteOff;

            for (unsigned kv = 0; kv < KV_BLOCKS; ++kv) {
                d64_prepare_kv(ctx, kHeadBase, vHeadBase, ports[Ports::Rope], kv, seqLen);
            }

            for (unsigned w = 0; w < nWin; ++w) {
                const uint64_t winRowBytes = uint64_t(w) * 384ULL * RowFp16Bytes;
                const unsigned remRows     = seqLen - w * 384u;
                const unsigned validRows   = remRows < 384u ? remRows : 384u;
                const bool tail9           = (validRows <= 288u);
                const bool isLast          = (head + 4u >= HeadsPerCore) && (w + 1u >= nWin);

                loadQueriesAndRopeFused64(ctx, qHeadBase + winRowBytes, ports[Ports::Rope], w * 384u, validRows, pendingStore);
                qkNormRopeQ64VP();
                packQueries64();
                for (unsigned kv = 0; kv < KV_BLOCKS; ++kv) {
                    d64_run_kv_block(ctx, kv, tail9);
                }
                storeOutputs64<sm::OResult>(ctx, oHeadBase + winRowBytes, validRows, isLast);
                pendingStore = !isLast;
            }
        }
        device::barrier::alignCmdInThisCore(ctx);
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
