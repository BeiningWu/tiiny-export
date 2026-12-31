#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/mem/sm_copy.h>
#endif

namespace tiiny::dma {
// Gather 256 rows of 64 bytes at 256-byte pitch into a contiguous 16 KiB tile buffer.
// Src and Dst use 16-byte units. A zero mask routes to the issuing tile.
template<uint64_t Src, uint64_t Dst, unsigned Mask, unsigned Done>
TK_DEVICE_INLINE void copyStripes(Context &ctx) {
    static_assert(Mask < 16 && Done < 512);
    static_assert(Src + 255 * 16 + 4 <= (1u << 18) && Dst + 1024 <= (1u << 18));
    gatherStripes<256, Mask, Done>(ctx, Src, Dst);
}
} // namespace tiiny::dma
