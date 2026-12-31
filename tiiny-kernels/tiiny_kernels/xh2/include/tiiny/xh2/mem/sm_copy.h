#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/isa/sm_dma.h>

namespace tiiny::dma {
// Separate writes allow scalar instructions between the SM2SM register pairs.
TK_DEVICE_INLINE void issueCopy(
    uint64_t route, uint64_t control, uint64_t output, uint64_t input, uint64_t buffers) {
    asm volatile("xh2_sm2sm_2 %0, zero\n" ::"r"(buffers) : "memory");
    asm volatile("xh2_sm2sm_1 %0, %1\n" ::"r"(output), "r"(input) : "memory");
    asm volatile("xh2_sm2sm_0 %0, %1\n" ::"r"(route), "r"(control) : "memory");
}

// Keep the three writes together in the unrolled projection transfers.
TK_DEVICE_INLINE void issueRowCopy(
    uint64_t route, uint64_t control, uint64_t output, uint64_t input, uint64_t buffers) {
    asm volatile("xh2_sm2sm_2 %0, zero\nxh2_sm2sm_1 %1, %2\nxh2_sm2sm_0 %3, %4"
                 :
                 : "r"(buffers), "r"(output), "r"(input), "r"(route), "r"(control)
                 : "memory");
}

// SM addresses count 16-byte words. A local copy signals this tile, a remote
// copy signals its receiver. Callers own the source lifetime until the next fence.
TK_DEVICE inline void copyRows(
    Context &ctx, unsigned tile, unsigned signal, uint64_t from, uint64_t to,
    uint64_t output, uint64_t input, uint64_t ctrl = 0, uint64_t ring = 0) {
    using Cmd         = cmd::SmDmaCmd;
    const auto target = 1ULL << (2 * tile + ctx.corePhyId);
    const auto route  = Cmd::route(target, 1ULL << ctx.chipId);
    const auto mode   = tile == ctx.tileId ? Cmd::Local : Cmd::Remote;
    issueRowCopy(route, Cmd::addresses(from, to) | mode | signal | ctrl, output, input, Cmd::row_buffers(from, to) | ring);
}

template<unsigned Rows, unsigned Mask, unsigned Done>
TK_DEVICE_INLINE void gatherStripes(Context &ctx, uint64_t src, uint64_t dst) {
    using Cmd    = tiiny::cmd::SmDmaCmd;
    using Layout = tiiny::cmd::StripeCopy<Rows>;
    static_assert(Mask < 16 && Done < 512);
    const auto target    = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{Mask}, ctx.tileId, ctx.corePhyId);
    const uint64_t route = Cmd::route(target, 1ULL << ctx.chipId);
    // Local copies signal the source tile, remote copies the destination.
    const uint64_t control = Cmd::addresses(src, dst) | (Mask ? Cmd::Remote : Cmd::Local) | Done;
    issueCopy(route, control, Layout::output, Layout::input, Cmd::buffers(src, dst));
}
} // namespace tiiny::dma
