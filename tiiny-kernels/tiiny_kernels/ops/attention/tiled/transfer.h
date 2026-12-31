namespace tiled {
// Byte offsets in tile-local SM. Both windows occupy 32 FP16 lanes per row.
constexpr unsigned Output = tiled_output::First * 16, Query = WindowConfig::Sm::Query;
static_assert(Output + 4 * 384 * 64 == Query);
// IDs 210..225 belong to Q reads, 226..229 to First output, 230..233 to Second output.
constexpr uint64_t QueryDone = 210, OutputDone = QueryDone + 16, OutputDone2 = OutputDone + 4;

template<unsigned Rows>
HDPL_KEYWORD_DEVICE void loadQueries(Context &ctx, uint64_t base, bool pendingStore, bool pendingSecond = false) {
    if (ctx.hartId % 4) {
        return;
    }
    if (!pendingStore) {
        barrier::alignCmdInThisCore(ctx);
    }
    // 16W32C. Each tile owns four rows out of every sixteen.
    using QueryLayout = tiiny::cmd::LocalDma64<Rows / 16, 16 * 256, 4 * 256, 4, 256>;
    using Load        = tiiny::cmd::LoadCmd<QueryLayout>;
    for (unsigned head = 0; head < 4; ++head) {
        for (unsigned lane = 0; lane < 4; ++lane) {
            const auto src = base + head * QueryPitch + ctx.tileId * 1024 + lane * 256;
            const auto dst = Query / 16 + head * Rows * 4 + lane * 4;
            Load::issue(ctx, src, dst, QueryDone + head * 4 + lane);
        }
    }
    tiiny::sync::waitAll<QueryDone, 16>();
    if (pendingStore) {
        tiiny::sync::waitAll<OutputDone, 4>();
    }
    if (pendingSecond) {
        tiiny::sync::waitAll<OutputDone2, 4>();
    }
}

template<unsigned Rows, unsigned Address = Output, uint64_t Done = OutputDone, bool Align = true>
HDPL_KEYWORD_DEVICE void storeOutputs(Context &ctx, uint64_t base, bool last) {
    if (ctx.hartId % 4) {
        return;
    }
    if constexpr (Align) {
        barrier::alignCmdInThisCore(ctx);
    }
    // 128C. Each tile writes the same 32 channels for every output row.
    using OutputLayout = tiiny::cmd::LocalDma64<Rows, 256, 64>;
    using Store        = tiiny::cmd::StoreCmd<OutputLayout>;
    for (unsigned head = 0; head < 4; ++head) {
        const auto src = Address / 16 + head * Rows * 4;
        const auto dst = base + head * QueryPitch + ctx.tileId * 64;
        Store::issue(ctx, src, dst, Done + head);
    }
    // The next group reads Q into a separate SM region and drains these stores.
    // The last group must drain here because the next window starts with no pending stores.
    if (last) {
        tiiny::sync::waitAll<Done, 4>();
    }
}

HDPL_KEYWORD_DEVICE void drainPairedOutputs(Context &ctx) {
    if (ctx.hartId % 4) {
        return;
    }
    tiiny::sync::waitAll<OutputDone, 4>();
    tiiny::sync::waitAll<OutputDone2, 4>();
}
} // namespace tiled
