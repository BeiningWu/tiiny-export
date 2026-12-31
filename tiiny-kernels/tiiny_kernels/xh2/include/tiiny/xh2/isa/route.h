#pragma once
#include <tiiny/xh2/isa/fields.h>

namespace tiiny::cmd {
template<unsigned Bits>
struct RouteMask {
    unsigned value;

    explicit constexpr RouteMask(unsigned mask) : value(mask) {
        tiiny::ct_assert(Field<0, Bits>::fits(mask));
    }
};

using TileMask     = RouteMask<4>;
using PhysicalMask = RouteMask<8>;

// Logical zero selects the issuer. Physical bit 2*t + c selects tile t on physical core c.
TK_ALWAYS_INLINE constexpr PhysicalMask physical_mask(TileMask tiles, unsigned tile, unsigned core_phy) {
    tiiny::ct_assert(tile < 4 && core_phy < 2);
    const uint16_t logical = tiles.value;
    if (!logical) {
        return PhysicalMask{static_cast<uint16_t>(1U << (2 * tile + core_phy))};
    }
    // Keep the expansion in 16 bits so HDPL can fold constant multicast masks at the load site.
    uint16_t even = 0;
    for (uint16_t i = 0; i < 4; ++i) {
        if ((logical >> i) & 1U) {
            even |= 1U << (2 * i);
        }
    }
    return PhysicalMask{static_cast<uint16_t>(even << core_phy)};
}
} // namespace tiiny::cmd
