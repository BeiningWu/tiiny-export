#pragma once
#include <cstdint>
#include <tiiny/xh2/core/check.h>

namespace tiiny::cmd {
// Offsets are relative to one 64-bit command word, not to the whole packet.
template<unsigned Shift, unsigned Width>
struct Field {
    static_assert(Shift < 64 && Width > 0 && Width <= 64 - Shift);
    static constexpr uint64_t MAX  = ~uint64_t{0} >> (64 - Width);
    static constexpr uint64_t MASK = MAX << Shift;

    static constexpr bool fits(uint64_t value) {
        return value <= MAX;
    }

    static constexpr uint64_t get(uint64_t word) {
        return (word >> Shift) & MAX;
    }

    // Raw register insertions intentionally discard high bits of a wider value.
    static constexpr uint64_t masked(uint64_t value) {
        return (value & MAX) << Shift;
    }

    // Runtime bounds belong at the schedule or entry boundary, outside the issue loop.
    static constexpr uint64_t pack(uint64_t value) {
        tiiny::ct_assert(fits(value));
        return masked(value);
    }
};
} // namespace tiiny::cmd
