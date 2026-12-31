#pragma once
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>
#include <tiiny/xh2/isa/nonlinear_cmd.h>

namespace tiiny::nl {
constexpr uint64_t kFp16InPlace = cmd::NonlinearCmd<>::FP16;
constexpr uint64_t kModeFp16    = cmd::NonlinearCmd<>::MODE;

TK_DEVICE_INLINE void lookup(
    uint64_t buffers, uint64_t control, uint64_t mode, uint64_t shape) {
    asm volatile("xh2_nl_1 %0, %1\n" ::"r"(mode), "r"(shape) : "memory");
    asm volatile("xh2_nl_0 %0, %1\n" ::"r"(buffers), "r"(control) : "memory");
}

template<cmd::LutSlot Slot = cmd::LutSlot::LUT0>
TK_DEVICE_INLINE void apply(
    uint64_t src16, uint64_t dst16, unsigned lines64, unsigned done) {
    const auto packet = cmd::NonlinearCmd<Slot>::encode(cmd::SmWord{src16}, cmd::SmWord{dst16}, lines64, done);
    lookup(packet.buffers, packet.control, packet.mode, packet.shape);
}

// Keep both halves adjacent in schedules that interleave NL with VP row reductions.
template<cmd::LutSlot Slot = cmd::LutSlot::LUT0>
TK_DEVICE_INLINE void apply_grouped(
    uint64_t src16, uint64_t dst16, unsigned lines64, unsigned done) {
    const auto packet = cmd::NonlinearCmd<Slot>::encode(cmd::SmWord{src16}, cmd::SmWord{dst16}, lines64, done);
    asm volatile("xh2_nl_1 %0, %1\nxh2_nl_0 %2, %3" ::"r"(packet.mode), "r"(packet.shape),
                 "r"(packet.buffers), "r"(packet.control) : "memory");
}

template<cmd::LutSlot Slot = cmd::LutSlot::LUT0>
TK_DEVICE_INLINE void applyInPlace(
    uint64_t sm16, unsigned lines64, unsigned done) {
    apply<Slot>(sm16, sm16, lines64, done);
}
} // namespace tiiny::nl
