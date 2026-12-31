#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/sync.h>

namespace tiiny::sync {
static_assert(cmd::SyncCmd::Indicator::MAX + 1 == signals::kIndicatorCount);

// Raw command-stream waits. SDK-managed operations additionally update Context.
TK_DEVICE_INLINE void wait(uint64_t id) {
    asm volatile("xh2_sync %0" ::"r"(id) : "memory");
}

template<unsigned First, unsigned Count>
HDPL_KEYWORD_DEVICE void waitAll() {
    static_assert(First <= signals::kIndicatorCount && Count <= signals::kIndicatorCount - First);
    for (uint64_t i = 0; i < Count; ++i) {
        wait(First + i);
    }
}

TK_DEVICE_INLINE void waitUnit(Context &ctx, uint64_t id) {
    ctx.processSync(id);
    wait(id);
}

// One RV0 per participating tile. Both commands drain earlier macro commands
// without consuming indicators or blocking RV execution. The SDK's
// alignCmdInThisCore is an indicator handshake and has weaker drain semantics.
// Keep RV waits and 4RV alignment in device::barrier, including its dispatch fence.
template<typename T_context>
TK_DEVICE_INLINE void command_barrier_4t(T_context &ctx) {
    constexpr auto TYPE = static_cast<uint64_t>(cmd::CommandBarrier::FourTiles);
    asm volatile("xh2_barrier %0" : : "r"(TYPE) : "memory");
    ctx.haveBarrierTilesInCurrentOp = true;
}

template<typename T_context>
TK_DEVICE_INLINE void command_barrier_all(T_context &ctx) {
    constexpr auto TYPE = static_cast<uint64_t>(cmd::CommandBarrier::AllCores);
    asm volatile("xh2_barrier %0" : : "r"(TYPE) : "memory");
    ctx.haveBarrierTilesInCurrentOp = true;
}
} // namespace tiiny::sync
