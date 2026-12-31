#pragma once
// Raw XH2 DMA. Callers own shape/stride encoding, address alignment and completion IDs.
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/route_load.h>
#include <tiiny/xh2/isa/gm_dma.h>

namespace tiiny::dma {
// GM addresses are bytes, SM addresses are in 16-byte units. Route to this tile.
TK_DEVICE_INLINE void loadLocal(
    Context &ctx, uint64_t src, uint64_t dst16, uint64_t shape, uint64_t stride, uint64_t done,
    uint64_t gmShape = tiiny::cmd::GmDmaCmd::DefaultLoadExtent) {
    const auto control = cmd::GmDmaCmd::DestinationSync | cmd::SyncCmd::Indicator::pack(done);
    routeLoad(ctx, cmd::Bytes{src}, cmd::SmWord{dst16}, cmd::TileMask{0}, control, shape, stride, gmShape);
}

TK_DEVICE_INLINE void storeLocal(
    Context &ctx, uint64_t src16, uint64_t dst, uint64_t shape, uint64_t stride, uint64_t done,
    uint64_t gmShape = tiiny::cmd::GmDmaCmd::DefaultStoreExtent) {
    using Cmd        = tiiny::cmd::GmDmaCmd;
    uint64_t control = Cmd::StoreFp16 | cmd::SyncCmd::Indicator::pack(done), gm = stride, buf = 0;
    Cmd::gmLine(cmd::GmLine::from_bytes(cmd::Bytes{dst}).value, gm);
    Cmd::buffer(src16, buf);
    Cmd::storeSource(src16, control);
    asm volatile("xh2_store_2 %0, %1\nxh2_store_1 %2, %3\nxh2_store_0 %4, %5" ::"r"(gmShape), "r"(buf), "r"(shape), "r"(gm), "r"(Cmd::StoreRoute), "r"(control)
                 : "memory");
}
} // namespace tiiny::dma
