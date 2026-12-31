#pragma once
// Compile-time SM (on-chip scratchpad) region alignment, bounds and disjointness validator.
#include <cstdint>

namespace tiiny::mem {
constexpr unsigned kSmLimitBytes = 4194304; // 4 MiB per tile
constexpr unsigned kSmAlignBytes = 64;

struct SmRange {
    unsigned base;
    unsigned size;
};

template<unsigned N>
constexpr bool isValidLayout(const SmRange (&ranges)[N], unsigned limit = kSmLimitBytes,
                             unsigned align = kSmAlignBytes) {
    for (unsigned i = 0; i < N; ++i) {
        if (ranges[i].base % align != 0 || ranges[i].base > limit || ranges[i].size > limit - ranges[i].base) {
            return false;
        }
        for (unsigned j = 0; j < i; ++j) {
            if (ranges[i].base < ranges[j].base + ranges[j].size && ranges[j].base < ranges[i].base + ranges[i].size) {
                return false;
            }
        }
    }
    return true;
}

template<unsigned N>
constexpr unsigned highWaterMark(const SmRange (&ranges)[N]) {
    unsigned end = 0;
    for (unsigned i = 0; i < N; ++i) {
        const unsigned e = ranges[i].base + ranges[i].size;
        if (e > end) {
            end = e;
        }
    }
    return end;
}
} // namespace tiiny::mem
