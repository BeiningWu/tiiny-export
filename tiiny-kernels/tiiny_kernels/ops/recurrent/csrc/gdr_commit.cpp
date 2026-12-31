#include <tiiny/tile.h>
#include <tiiny/xh2/isa/local_dma.h>
#include "gdr_commit_config_gen.h"

namespace {
template<typename T>
TK_DEVICE_INLINE void commit(Context &ctx) {
    using namespace tiiny;
    using namespace tiiny::cmd;
    using Slots = typename T::PortSlots;
    using Sm    = typename T::Sm;
    static_assert(TIINY_NCORE == 2 && map_inputs == (T::Recurrent ? 4 : 2) && map_outputs == 1);
    if (ctx.hartId % 4 != 0) {
        return;
    }

    using History              = LinearDma<T::HistoryBytes>;
    using State                = LinearDma<T::StateBytes>;
    constexpr unsigned HISTORY = Sm::history / 16;
    constexpr unsigned LOAD    = signals::kPipelineLoadBase;
    constexpr unsigned STORE   = signals::kPipelineStoreBase;

    const auto *ports      = ctx.variableMemSpaces;
    const unsigned tile    = ctx.coreId * 4 + ctx.tileId;
    const unsigned history = tile * T::HistoryBytes;
    const unsigned state   = tile * T::StateBytes;
    LoadCmd<History>::issue(ctx, ports[Slots::NextHistory] + history, HISTORY, LOAD);
    if constexpr (T::Recurrent) {
        static_assert(Sm::history + T::HistoryBytes <= Sm::state && Sm::state + T::StateBytes <= mem::kSmLimitBytes);
        LoadCmd<State>::issue(ctx, ports[Slots::NextState] + state, Sm::state / 16, LOAD + 1);
    }
    sync::wait(LOAD);
    StoreCmd<History>::issue(ctx, HISTORY, ports[Slots::History] + history, STORE);
    if constexpr (T::Recurrent) {
        sync::wait(LOAD + 1);
        StoreCmd<State>::issue(ctx, Sm::state / 16, ports[Slots::State] + state, STORE + 1);
        sync::wait(STORE + 1);
    }
    sync::wait(STORE);
    if (tile == 0) {
        // The graph ABI needs a result even for side-effect-only cache commits.
        StoreCmd<LinearDma<128 * 2>>::issue(ctx, HISTORY, ports[Slots::Output], signals::kStoreDone);
        sync::wait(signals::kStoreDone);
    }
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace

TK_KERNEL() {
    commit<tiiny::gdr::gen::Config>(ctx);
}
