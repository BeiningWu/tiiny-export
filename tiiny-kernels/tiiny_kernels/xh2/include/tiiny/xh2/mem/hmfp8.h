#pragma once
#include <cstdint>
#include <tiiny/xh2/isa/vector_cmd.h>

namespace tiiny::hmfp8 {
using tiiny::cmd::VectorCmd;

// Contiguous 32 x 1024 FP16 (32C) -> G32E8 (64C), RNE with saturation.
// Addresses are local SM offsets in units of 16 bytes. Both VP halves signal separately.
template<unsigned VP, uint64_t Src, uint64_t Dst, unsigned Done>
TK_DEVICE_INLINE void pack32x1024() {
    static_assert(Done < 512 && Src + 4096 <= (1u << 18) && Dst + 2048 <= (1u << 18));
    constexpr uint64_t control = VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(Src, Dst) | Done;
    VectorCmd::pack1024<VP, 32>(control, VectorCmd::buffers(Src, Dst));
}

// Contiguous 16 x 1024 FP16 (32C) -> G32E8 (64C), RNE with saturation (for 4-VP 64 x 1024 packing).
template<unsigned VP, uint64_t Src, uint64_t Dst, unsigned Done>
TK_DEVICE_INLINE void pack16x1024() {
    static_assert(Done < 512 && Src + 2048 <= (1u << 18) && Dst + 1024 <= (1u << 18));
    constexpr uint64_t control = VectorCmd::Packed | VectorCmd::Sync | VectorCmd::addresses(Src, Dst) | Done;
    VectorCmd::pack1024<VP, 16>(control, VectorCmd::buffers(Src, Dst));
}
} // namespace tiiny::hmfp8
