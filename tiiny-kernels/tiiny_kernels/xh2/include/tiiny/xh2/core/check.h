#pragma once
#include <tiiny/xh2/core/hdpl.h>

namespace tiiny {
// Freestanding stand-in for std::is_constant_evaluated() (absent in hdpl_std).
TK_ALWAYS_INLINE constexpr bool is_constant_evaluated() noexcept {
    return __builtin_is_constant_evaluated();
}

// Fail constant evaluation when condition is false; no-op on runtime paths.
TK_ALWAYS_INLINE constexpr void ct_assert(bool condition) noexcept {
    if (__builtin_is_constant_evaluated() && !condition) {
        __builtin_trap();
    }
}
} // namespace tiiny
