#include <tiiny/kernel.h>
#include "hyper_config_gen.h"

namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Cfg                 = tiiny::hyper::gen::Config;
using Slots               = Cfg::PortSlots;
using Sm                  = Cfg::Sm;
constexpr unsigned ROWS   = Cfg::Rows;
constexpr unsigned STRIPE = Cfg::Stripe;
constexpr unsigned N      = ROWS / STRIPE;
constexpr unsigned LINE   = Cfg::Width * 2;
constexpr unsigned LOAD   = signals::kPipelineLoadBase;
constexpr unsigned WRITE  = signals::kGatherBase;
static_assert(TIINY_NCORE == 2 && STRIPE && ROWS % STRIPE == 0 && N <= 8);
} // namespace

TK_KERNEL() {
    using namespace tiiny;
    if (ctx.hartId % 4) {
        return;
    }
    const unsigned base = (ctx.coreId * 4 + ctx.tileId) * ROWS;
    for (unsigned p = 0; p < N; ++p) {
        const unsigned j = p * STRIPE;
        dma::load(ctx, Slots::Input, (base + j) * LINE, Sm::Input + j * LINE, STRIPE * LINE, LOAD + p);
    }
    // Repeat the same row four times before advancing the local input.
    for (unsigned p = 0; p < N; ++p) {
        const unsigned j = p * STRIPE;
        sync::wait(LOAD + p);
        constexpr auto REPEAT = TensorLayout<STRIPE, 4, LINE / 16, 0, LINE / 16>::bits;
        dma::storeLocal(ctx, (Sm::Input + j * LINE) / 16, ctx.variableMemSpaces[Slots::Output] + (base + j) * 4 * LINE,
                        REPEAT, 0, WRITE + p, cmd::gmExtent(STRIPE * LINE * 4));
    }
    sync::waitAll<WRITE, N>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
