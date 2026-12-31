#pragma once
#include <cstdint>
#include <limits>
#include <type_traits>
#include <tiiny/xh2/core/hdpl.h>

namespace tiiny {
// Freestanding C++20 <bit> subset for HDPL device compilation (-fhdpl-device-stdlib=hdpl).
template<typename To, typename From>
    requires(sizeof(To) == sizeof(From) && std::is_trivially_copyable_v<To> && std::is_trivially_copyable_v<From>)
TK_ALWAYS_INLINE constexpr To bit_cast(const From &src) noexcept {
    return __builtin_bit_cast(To, src);
}

template<typename T>
concept UnsignedInt = std::is_integral_v<T> && std::is_unsigned_v<T> && !std::is_same_v<std::remove_cv_t<T>, bool>;

template<UnsignedInt T>
TK_ALWAYS_INLINE constexpr bool has_single_bit(T x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

template<UnsignedInt T>
TK_ALWAYS_INLINE constexpr int countr_zero(T x) noexcept {
    constexpr int DIGITS = std::numeric_limits<T>::digits;
    if (x == 0) {
        return DIGITS;
    }
    if constexpr (sizeof(T) <= sizeof(unsigned int)) {
        return __builtin_ctz(static_cast<unsigned int>(x));
    } else if constexpr (sizeof(T) <= sizeof(unsigned long)) {
        return __builtin_ctzl(static_cast<unsigned long>(x));
    } else {
        return __builtin_ctzll(static_cast<unsigned long long>(x));
    }
}

template<UnsignedInt T>
TK_ALWAYS_INLINE constexpr int countl_zero(T x) noexcept {
    constexpr int DIGITS = std::numeric_limits<T>::digits;
    if (x == 0) {
        return DIGITS;
    }
    if constexpr (sizeof(T) <= sizeof(unsigned int)) {
        return __builtin_clz(static_cast<unsigned int>(x)) - (std::numeric_limits<unsigned int>::digits - DIGITS);
    } else if constexpr (sizeof(T) <= sizeof(unsigned long)) {
        return __builtin_clzl(static_cast<unsigned long>(x)) - (std::numeric_limits<unsigned long>::digits - DIGITS);
    } else {
        return __builtin_clzll(static_cast<unsigned long long>(x)) -
               (std::numeric_limits<unsigned long long>::digits - DIGITS);
    }
}

template<UnsignedInt T>
TK_ALWAYS_INLINE constexpr int bit_width(T x) noexcept {
    return std::numeric_limits<T>::digits - countl_zero(x);
}

template<UnsignedInt T>
TK_ALWAYS_INLINE constexpr T bit_ceil(T x) noexcept {
    return x <= 1 ? T{1} : static_cast<T>(T{1} << bit_width(static_cast<T>(x - 1)));
}

template<UnsignedInt T>
TK_ALWAYS_INLINE constexpr int popcount(T x) noexcept {
    if constexpr (sizeof(T) <= sizeof(unsigned int)) {
        return __builtin_popcount(static_cast<unsigned int>(x));
    } else if constexpr (sizeof(T) <= sizeof(unsigned long)) {
        return __builtin_popcountl(static_cast<unsigned long>(x));
    } else {
        return __builtin_popcountll(static_cast<unsigned long long>(x));
    }
}
} // namespace tiiny
