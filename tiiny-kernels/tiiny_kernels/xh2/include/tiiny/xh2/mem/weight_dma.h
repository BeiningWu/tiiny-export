#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#include <tiiny/xh2/mem/sm_copy.h>
#endif
#include <tiiny/xh2/isa/sm_dma.h>

namespace tiiny::dma {
struct StageWeightConfig {
    bool set_source      = false;
    bool set_destination = false;
    int64_t inner_stride = 0;
    int64_t outer_stride = 0;
};

// Local SM layout conversion. Keep the two routing inputs live before setting either field.
template<StageWeightConfig Config = {}>
TK_DEVICE_INLINE void stageWeight(
    Context &ctx, uint64_t control, uint64_t output, uint64_t input, uint64_t buffers,
    uint64_t src = 0, uint64_t dst = 0, int64_t inner = 0, int64_t outer = 0) {
    using Cmd           = tiiny::cmd::SmDmaCmd;
    const auto target   = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{0}, ctx.tileId, ctx.corePhyId);
    const uint64_t chip = 1ULL << ctx.chipId;
    // Resolve the affine source after the route reads, before inserting the route fields.
    src                  = inner * Config.inner_stride + int64_t(src) + outer * Config.outer_stride;
    const uint64_t route = Cmd::route(target, chip);
    if constexpr (Config.set_destination) {
        Cmd::setDestination(dst, control, buffers);
    }
    if constexpr (Config.set_source) {
        Cmd::setSource(src, control, buffers);
    }
    issueCopy(route, control, output, input, buffers);
}

template<unsigned Mask>
TK_DEVICE_INLINE void loadWeight(
    Context &ctx, uint64_t route, uint64_t control, uint64_t shape, uint64_t buffer) {
    static_assert(Mask < 16);
    const auto target   = tiiny::cmd::physical_mask(tiiny::cmd::TileMask{Mask}, ctx.tileId, ctx.corePhyId);
    const uint64_t chip = 1ULL << ctx.chipId;
    // Insert the tile and chip separately to retain the FFN scalar schedule.
    route |= tiiny::cmd::SmDmaCmd::route(target, 0);
    route |= tiiny::cmd::SmDmaCmd::route(0, chip);
    asm volatile("xh2_sm2wb_1 %0, %1\n" ::"r"(shape), "r"(buffer) : "memory");
    asm volatile("xh2_sm2wb_0 %0, %1\n" ::"r"(route), "r"(control) : "memory");
}
} // namespace tiiny::dma
