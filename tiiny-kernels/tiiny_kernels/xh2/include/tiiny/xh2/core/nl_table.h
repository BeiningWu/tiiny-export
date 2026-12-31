#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/nonlinear_cmd.h>
#include <tiiny/xh2/isa/route.h>

namespace tiiny::nl {
constexpr uint64_t kLutRoute    = cmd::NonlinearCmd<>::LOAD_ROUTE;
constexpr uint64_t kLutExtent   = cmd::NonlinearCmd<>::LOAD_EXTENT;
constexpr uint64_t kLutBuffer   = cmd::NonlinearCmd<>::LOAD_BUFFER;
constexpr unsigned kLutUnits    = cmd::NonlinearCmd<>::TABLE_WORDS;
constexpr unsigned kLutMemSpace = 200000;

// The LUT uses the NL parameter destination, with a local source on every tile.
template<cmd::LutSlot Slot = cmd::LutSlot::LUT0>
TK_DEVICE_INLINE void loadTable(Context &ctx, uint64_t source_bytes) {
    const uint64_t chip_id = ctx.chipId, source_tile = ctx.tileId;
    const auto address     = cmd::GmLine::from_bytes(cmd::Bytes{source_bytes});
    const auto destination = cmd::physical_mask(cmd::TileMask{0}, ctx.tileId, ctx.corePhyId);
    uint64_t route = cmd::NonlinearCmd<Slot>::LOAD_ROUTE, gm = 0, chip = kLutExtent;
    using Cmd = cmd::GmDmaCmd;
    Cmd::chipMask(1ULL << chip_id, route);
    Cmd::sourceChip(chip_id, chip);
    Cmd::sourceTile(source_tile, route);
    Cmd::gmLine(address.value, gm);
    Cmd::targets(destination.value, route);
    asm volatile("xh2_load_2 %0, %1\n" ::"r"(chip), "r"(kLutBuffer) : "memory");
    asm volatile("xh2_load_1 %0, %1\n" ::"r"(cmd::linearLayout(kLutUnits)), "r"(gm) : "memory");
    asm volatile("xh2_load_0 %0, %1\n" ::"r"(route), "r"(Cmd::DestinationSync | signals::kNlTableDone) : "memory");
}

template<cmd::LutSlot Slot = cmd::LutSlot::LUT0>
TK_DEVICE_INLINE void loadTable(Context &ctx) {
    loadTable<Slot>(ctx, ctx.getMemSpaceBuffer(kLutMemSpace, 0));
}
} // namespace tiiny::nl
