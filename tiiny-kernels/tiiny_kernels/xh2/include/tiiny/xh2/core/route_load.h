#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/isa/gm_dma.h>

namespace tiiny::dma {
template<bool Split = false, uint64_t Mode = cmd::GmDmaCmd::Raw>
TK_DEVICE_INLINE void routeLoad(Context &ctx, cmd::Bytes gm, cmd::SmWord sm, cmd::TileMask mask, uint64_t control,
                                uint64_t shape, uint64_t src, uint64_t chip) {
    using Cmd = tiiny::cmd::GmDmaCmd;
    static_assert(Mode == Cmd::Raw || Mode == Cmd::W4);
    uint64_t route  = Mode;
    uint64_t buffer = 0;
    Cmd::chipMask(1ULL << ctx.chipId, route);
    Cmd::sourceChip(ctx.chipId, chip);
    Cmd::sourceTile(ctx.tileId, route);
    Cmd::targets(cmd::physical_mask(mask, ctx.tileId, ctx.corePhyId).value, route);
    Cmd::gmLine(cmd::GmLine::from_bytes(gm).value, src);
    Cmd::loadDestination(sm.value, control);
    Cmd::buffer(sm.value, buffer);
    if constexpr (Split) {
        Cmd::issue_split(chip, buffer, shape, src, route, control);
    } else {
        Cmd::issue(chip, buffer, shape, src, route, control);
    }
}

HDPL_KEYWORD_DEVICE inline void routeLoad(Context &ctx, uint64_t gm, uint64_t sm, unsigned mask, uint64_t control,
                                          uint64_t shape, uint64_t src, uint64_t chip) {
    routeLoad(ctx, cmd::Bytes{gm}, cmd::SmWord{sm}, cmd::TileMask{mask}, control, shape, src, chip);
}

template<unsigned BytesPerTile>
TK_DEVICE_INLINE void load_distributed(
    Context &ctx, cmd::Bytes base, cmd::SmWord dst, uint64_t shape, uint64_t stride, uint64_t extent, unsigned signal) {
    static_assert(BytesPerTile == 64 || BytesPerTile == 128);
    using Cmd           = cmd::GmDmaCmd;
    constexpr auto mode = Cmd::DestinationSync | Cmd::distribute(BytesPerTile / cmd::GmLine::UNIT);
    const cmd::Bytes src{base.value + ctx.tileId * BytesPerTile};
    routeLoad<true>(ctx, src, dst, cmd::TileMask{0xf}, mode | cmd::SyncCmd::Indicator::pack(signal), shape, stride, extent);
}
} // namespace tiiny::dma
