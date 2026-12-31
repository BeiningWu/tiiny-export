// Unified device entry for resident-KV D=128 Q384xKV1024 cross-attention.
// Head-outer, Q384-inner loop: each 4-head group loads & stages K_txt/V_txt ONCE into SM,
// then streams all active Q384 windows with zero KV DDR traffic and overlapped Q-load/O-store.
#include <tiiny/entry.h>
#include "device/DCacheUtil.h"

#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/notify.h>
#include <tiiny/xh2/isa/local_dma.h>

#include "cross128_config_gen.h"
#include "layout.h"

TK_DEVICE void cross128_init(Context &ctx, uint64_t maskGmAddr, bool allZeroMask);
TK_DEVICE void cross128_prepare_kv(Context &ctx, uint64_t kGmAddr, uint64_t vGmAddr);
TK_DEVICE void cross128_window_masked(Context &ctx, bool preloadNextK);
TK_DEVICE void cross128_window_stream(Context &ctx, bool preloadNextK);

namespace cross128 {

constexpr uint64_t QueryDone  = 210;
constexpr uint64_t OutputDone = QueryDone + 16;

TK_DEVICE bool isAllZeroMask(Context &ctx) {
    constexpr int words = KVLength * 2 / sizeof(uint64_t);
    device::invalidateDCache(ctx, ctx.getMemSpaceBuffer(Spaces::Mask, 0), KVLength * 2);
    device::barrier::alignRvInThisCore(ctx, false);
    uint64_t bits = 0;
    for (int j = 0; j < words; ++j) {
        bits |= readScalarInGm(ctx, Spaces::Mask, 8, j, false);
    }
    return bits == 0;
}

TK_DEVICE void loadQueries128(Context &ctx, uint64_t base, bool pendingStore) {
    if (ctx.hartId % 4) {
        return;
    }
    if (!pendingStore) {
        device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
    }
    // 16W32C: each tile owns 4 rows out of every 16.
    using QueryLayout = tiiny::cmd::LocalDma64<QueryRows / 16, 16 * 256, 4 * 256, 4, 256>;
    using Load        = tiiny::cmd::LoadCmd<QueryLayout>;
    for (unsigned head = 0; head < 4; ++head) {
        for (unsigned lane = 0; lane < 4; ++lane) {
            const uint64_t src = base + head * QueryPitch + ctx.tileId * 1024ULL + lane * 256ULL;
            const uint64_t dst = sm::QFp16 + head * sm::HeadOutputUnits + lane * 4ULL;
            Load::issue(ctx, src, dst, QueryDone + head * 4 + lane);
        }
    }
    tiiny::sync::waitAll<QueryDone, 16>();
    if (pendingStore) {
        tiiny::sync::waitAll<OutputDone, 4>();
    }
}

TK_DEVICE void storeOutputs128(Context &ctx, uint64_t base, bool drain) {
    if (ctx.hartId % 4) {
        return;
    }
    device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
    // 128C: each tile writes 32 channels (64B) per row.
    using OutputLayout = tiiny::cmd::LocalDma64<QueryRows, 256, 64>;
    using Store        = tiiny::cmd::StoreCmd<OutputLayout>;
    for (unsigned head = 0; head < 4; ++head) {
        const uint64_t src = sm::O + head * sm::HeadOutputUnits;
        const uint64_t dst = base + head * QueryPitch + ctx.tileId * 64ULL;
        Store::issue(ctx, src, dst, OutputDone + head);
    }
    if (drain) {
        tiiny::sync::waitAll<OutputDone, 4>();
    }
}

} // namespace cross128

TK_KERNEL() {
    using namespace cross128;
    const int n = static_cast<int>(readScalarInGm(ctx, Spaces::ActiveTokens, 4, 0, true, 4, QCapacity));
    if (n > 0 && n <= static_cast<int>(QCapacity)) {
        const uint64_t *ports  = ctx.variableMemSpaces;
        const bool allZeroMask = isAllZeroMask(ctx);
        cross128_init(ctx, ports[Ports::Mask], allZeroMask);

        const unsigned nWin = (static_cast<unsigned>(n) + QueryRows - 1u) / QueryRows;
        for (unsigned head = 0; head < HeadsPerCore; head += 4) {
            const unsigned index     = ctx.coreId * HeadsPerCore + head;
            const uint64_t kvOffset  = uint64_t(index) * HeadKVBytes;
            const uint64_t headQBase = ports[Ports::Query] + uint64_t(index) * QueryPitch;
            const uint64_t headOBase = ports[Ports::Output] + uint64_t(index) * QueryPitch;

            cross128_prepare_kv(ctx, ports[Ports::Key] + kvOffset, ports[Ports::Value] + kvOffset);

            for (unsigned w = 0; w < nWin; ++w) {
                const uint64_t rowOffset = uint64_t(w) * QueryRows * 256ULL;
                const bool more          = (w + 1u) < nWin;
                loadQueries128(ctx, headQBase + rowOffset, w != 0);
                if (allZeroMask) {
                    cross128_window_stream(ctx, more);
                } else {
                    cross128_window_masked(ctx, more);
                }
                storeOutputs128(ctx, headOBase + rowOffset, !more);
            }
        }
        device::barrier::alignCmdInThisCore(ctx);
        device::barrier::rvWaitForAllCmd(ctx);
    }
    device::barrierForTilesInAllCores(ctx);
    device::epilogAfterKernelExecution(ctx);
}
