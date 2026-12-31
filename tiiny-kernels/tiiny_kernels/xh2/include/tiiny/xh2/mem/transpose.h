#pragma once
#include <cstdint>
#include <tiiny/xh2/isa/sm_dma.h>

namespace tiiny::dma {
// FP16 64 x 1024 local transpose. Source and destination each span 128 KiB.
template<uint64_t Src, uint64_t Dst, unsigned Done>
TK_DEVICE_INLINE void transpose64x1024() {
    static_assert(Done < 512 && Src + 8192 <= (1u << 18) && Dst + 8192 <= (1u << 18));
    using Layout               = tiiny::cmd::Fp16Transpose1024<64>;
    using Cmd                  = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t control = Layout::control | Cmd::addresses(Src, Dst) | Done;
    constexpr uint64_t buffers = Cmd::buffers(Src, Dst);
    asm volatile(
        "xh2_transpose_3 zero, %0\nxh2_transpose_2 zero, zero\nxh2_transpose_1 %1, %2\nxh2_transpose_0 %3, %4" ::"r"(
            buffers),
        "r"(Layout::dst_layout), "r"(Layout::src_layout), "r"(Cmd::Transpose), "r"(control)
        : "memory");
}
} // namespace tiiny::dma
