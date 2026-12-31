#pragma once
#include <tiiny/xh2/isa/fields.h>

namespace tiiny::cmd {
struct Bytes {
    uint64_t value;
};

enum class MemorySpace { GM,
                         SM,
                         WB };

// Preserve the unit at command boundaries. Runtime spans are checked by the plan.
template<MemorySpace Space>
struct Address {
    static constexpr unsigned UNIT = Space == MemorySpace::GM ? 64 : 16;
    using Index                    = Field<0, Space == MemorySpace::GM ? 32 : 18>;
    uint64_t value;

    explicit constexpr Address(uint64_t units) : value(units) {
        tiiny::ct_assert(Index::fits(units));
    }

    static constexpr bool fits_bytes(Bytes bytes) {
        return bytes.value % UNIT == 0 && Index::fits(bytes.value / UNIT);
    }

    static constexpr Address from_bytes(Bytes bytes) {
        tiiny::ct_assert(fits_bytes(bytes));
        return Address{bytes.value / UNIT};
    }
};

using GmLine = Address<MemorySpace::GM>;
using SmWord = Address<MemorySpace::SM>;
using WbWord = Address<MemorySpace::WB>;

// Per-macro WB regions. The offsets count 16-byte words within one bank.
struct WbLayout {
    static constexpr WbWord WEIGHT{0};
    static constexpr WbWord BIAS{288 * 4};
    static constexpr WbWord EXPONENT{292 * 4};
    static constexpr WbWord SCALE{297 * 4};
};
} // namespace tiiny::cmd
