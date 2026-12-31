#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/isa/sync.h>

namespace tiiny::sync {
// Keep these insertions separate to preserve scalar scheduling in the attention loops.
static constexpr HDPL_KEYWORD_DEVICE void setChip(uint64_t chip, uint64_t &word) {
    word |= cmd::NotifyCmd::Chip::pack(chip);
}

static constexpr HDPL_KEYWORD_DEVICE void setCore(uint64_t core, uint64_t &word) {
    word |= cmd::NotifyCmd::Core::pack(core);
}

template<unsigned Target, unsigned Signal>
TK_DEVICE_INLINE void notify(Context &ctx) {
    static_assert(cmd::NotifyCmd::Tile::fits(Target) && cmd::SyncCmd::Indicator::fits(Signal));
    const uint64_t chip = ctx.getChipId(ctx.deviceId);
    const uint64_t core = ctx.corePhyId;
    uint64_t command    = cmd::NotifyCmd::set(Target, Signal);
    setChip(chip, command);
    setCore(core, command);
    asm volatile("xh2_sync_ind_mod %0\n" ::"r"(command) : "memory");
}
} // namespace tiiny::sync
