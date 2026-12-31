#include <tiiny/kernel.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include "hyper_config_gen.h"

namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Cfg                   = tiiny::hyper::gen::Config;
using Sm                    = Cfg::Sm;
using Slots                 = Cfg::PortSlots;
using Cmd                   = VectorCmd;
constexpr unsigned LINE     = Cfg::Width * 2;
constexpr unsigned DELTA    = Sm::Delta / 16;
constexpr unsigned RESIDUAL = Sm::Residual / 16;
constexpr auto ROW          = VectorLayout<1, 1, LINE / 16>::bits;
static_assert(TIINY_NCORE == 2 && Cfg::Rows == 1 && Cfg::Width == 2048);
} // namespace

TK_KERNEL() {
    // Each tile owns one contiguous stream. All four read the same delta and gate line.
    if (ctx.hartId % 4 || ctx.coreId) {
        return;
    }
    const unsigned offset = ctx.tileId * LINE;
    dma::load(ctx, Slots::Gates, 0, Sm::Gates, 64, signals::kReduceLoadDone);
    dma::load(ctx, Slots::Delta, 0, Sm::Delta, LINE, signals::kInputLoadDone);
    dma::load(ctx, Slots::Residual, offset, Sm::Residual, LINE, signals::kPipelineLoadBase);
    sync::wait(signals::kReduceLoadDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
    const uint16_t gate = vec::lane_bits(vec::read(Sm::Gates), ctx.tileId);
    device::barrier::rvWaitForRvvDone(ctx);

    // Match the two distinct FP16 saturation points in Craft's mul then add.
    sync::wait(signals::kInputLoadDone);
    Cmd::scaleScalar<0>(DELTA, DELTA, gate, ROW);
    Cmd::saturate<0>(DELTA, ROW, 0, false);
    sync::wait(signals::kPipelineLoadBase);
    Cmd::binary<0>(Cmd::Add, RESIDUAL, DELTA, RESIDUAL, ROW, ROW);
    Cmd::saturate<0>(RESIDUAL, ROW, signals::kVectorReduceBase);
    sync::wait(signals::kVectorReduceBase);
    dma::store(ctx, Slots::Output, offset, Sm::Residual, LINE, signals::kStoreDone);
    sync::wait(signals::kStoreDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
