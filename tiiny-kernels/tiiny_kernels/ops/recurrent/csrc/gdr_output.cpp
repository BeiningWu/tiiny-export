#include "gdr_norm.h"
#include <tiiny/xh2/core/bit.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include "gdr_output_config_gen.h"

// One tile owns 32 tokens. Each VP and its matching RV handle 256 of the 1024 head rows.
namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Config = tiiny::gdr::gen::Config;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;

constexpr unsigned WIDTH     = Config::Width;
constexpr unsigned ROWS      = Config::Rows;
constexpr unsigned ROW_BYTES = WIDTH * 2;
constexpr unsigned BYTES     = ROW_BYTES * ROWS;
constexpr unsigned CHUNK     = ROWS / 4;
constexpr unsigned DATA = Sm::data, GATE = Sm::gate, WEIGHT = Sm::weight;
constexpr unsigned SUM = Sm::sum, FACTOR = Sm::factor;
constexpr unsigned MAXIMUM       = Sm::maximum;
constexpr mem::SmRange REGIONS[] = {
    {DATA, BYTES},
    {GATE, BYTES},
    {WEIGHT, ROW_BYTES},
    {MAXIMUM, 64},
    {SUM, ROWS * 64},
    {FACTOR, ROWS * 64},
};
static_assert(TIINY_NCORE == 2 && mem::isValidLayout(REGIONS));
static_assert(WIDTH == 128 && CHUNK == 256);

using Norm = tiiny::gdr::HeadNorm<Sm, DATA, false>;
static_assert(Norm::ROWS == ROWS && Norm::WIDTH == WIDTH);

} // namespace

TK_KERNEL() {
    const unsigned rv   = ctx.hartId % 4;
    const unsigned tile = ctx.coreId * 4 + ctx.tileId;
    const auto *ports   = ctx.variableMemSpaces;
    if (rv == 0) {
        LoadCmd<LinearDma<BYTES>>::issue(ctx, ports[Slots::Core] + tile * BYTES, DATA / 16, signals::kInputLoadDone);
        LoadCmd<LinearDma<BYTES>>::issue(ctx, ports[Slots::Gate] + tile * BYTES, GATE / 16, signals::kReduceLoadDone);
        LoadCmd<LinearDma<ROW_BYTES>>::issue(ctx, ports[Slots::Weight], WEIGHT / 16, signals::kParamLoadDone);
        nl::loadTable(ctx);
        sync::wait(signals::kInputLoadDone);
        sync::wait(signals::kReduceLoadDone);
        sync::wait(signals::kNlTableDone);
        nl::applyInPlace(GATE / 16, BYTES / 64, signals::kNlActivateDone);
        Norm::sum_squares<Config::VpNorm>();
        sync::wait(signals::kParamLoadDone);
        sync::wait(signals::kNlActivateDone);
    }
    Norm::finish<Config::VpNorm>(ctx, rv);
    if (rv == 0) {
        Norm::apply_gate<GATE, WEIGHT>();
        StoreCmd<LinearDma<BYTES>>::issue(ctx, DATA / 16, ports[Slots::Output] + tile * BYTES, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
}
