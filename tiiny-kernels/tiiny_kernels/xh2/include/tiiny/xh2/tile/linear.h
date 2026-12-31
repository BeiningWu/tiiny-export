#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/te/projection_rows.h>
#include <tiiny/xh2/te/te_command.h>

namespace tiiny::tile {
template<unsigned Rows, unsigned TempSm>
HDPL_KEYWORD_DEVICE inline void transfer_block_256(Context &ctx, uint64_t out_addr) {
    te::transfer_row_output<Rows, 256, 2, TempSm>(ctx, 0, out_addr / 16);
}

template<typename Proj, unsigned Step>
TK_DEVICE_INLINE void issue_gemm_step(Context &ctx, uint64_t mantissa,
                                      unsigned block) {
    using Plan  = typename Proj::Plan;
    using Shape = typename Proj::Shape;
    barrier::alignCmdInThisCore(ctx);
    if constexpr (Step + 1 < Shape::Steps) {
        Proj::template Batch<Step + 1>::fetch(ctx, mantissa, block);
    } else if (block + 1 < Shape::Blocks) {
        Proj::template Batch<0>::fetch(ctx, mantissa, block + 1);
    }
    Proj::template Batch<Step>::stage(ctx, block);
    if (Step || block) {
        sync::wait(signals::kTensorDone);
    }
    constexpr tiiny::te::ProjectionConfig PROJECTION{
        .rows         = Shape::Rows,
        .groups       = Shape::Groups,
        .input        = Plan::Input,
        .temp         = Plan::Temp,
        .single_macro = Proj::SingleMacro,
    };
    tiiny::te::issueProjection<PROJECTION, Step>(block);
}
} // namespace tiiny::tile
