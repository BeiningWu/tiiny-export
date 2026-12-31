#pragma once
// Transfers between one GM port and the issuing tile. All offsets
// and lengths are bytes. Only RV0 issues commands, as selected by the caller.
#include <cstddef>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/isa/local_dma.h>

namespace tiiny::dma {
// One descriptor covers 1..16384 GM lines. The schedule owns alignment,
// bounds, and each completion indicator until its matching sync::wait.
TK_DEVICE_INLINE void load(Context &ctx, unsigned slot, size_t gm_offset, size_t sm_dst, size_t bytes, unsigned done) {
    const auto dst = cmd::SmWord::from_bytes({sm_dst});
    loadLocal(ctx, ctx.variableMemSpaces[slot] + gm_offset, dst.value, cmd::linearLayout(bytes / cmd::SmWord::UNIT),
              0, done, cmd::gmExtent(bytes));
}

TK_DEVICE_INLINE void store(Context &ctx, unsigned slot, size_t gm_offset, size_t sm_src, size_t bytes, unsigned done) {
    const auto src = cmd::SmWord::from_bytes({sm_src});
    storeLocal(ctx, src.value, ctx.variableMemSpaces[slot] + gm_offset, cmd::linearLayout(bytes / cmd::SmWord::UNIT),
               0, done, cmd::gmExtent(bytes));
}

// Fixed layouts also cover strided rows. Keep the public SM offsets in bytes.
template<cmd::DmaLayout Layout>
TK_DEVICE_INLINE void load(Context &ctx, unsigned slot, size_t gm_offset, size_t sm_dst, unsigned done) {
    cmd::LoadCmd<Layout>::issue(ctx, cmd::Bytes{ctx.variableMemSpaces[slot] + gm_offset},
                                cmd::SmWord::from_bytes({sm_dst}), done);
}

template<cmd::DmaLayout Layout>
TK_DEVICE_INLINE void store(Context &ctx, unsigned slot, size_t gm_offset, size_t sm_src, unsigned done) {
    cmd::StoreCmd<Layout>::issue(ctx, cmd::SmWord::from_bytes({sm_src}),
                                 cmd::Bytes{ctx.variableMemSpaces[slot] + gm_offset}, done);
}

// The issuing RV can overwrite its source immediately after this returns.
TK_DEVICE_INLINE void store_blocking(Context &ctx, unsigned slot, size_t gm_offset, size_t sm_src, size_t bytes, unsigned done) {
    device::barrier::rvWaitForRvvDone(ctx);
    store(ctx, slot, gm_offset, sm_src, bytes, done);
    sync::wait(done);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace tiiny::dma
