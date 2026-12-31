#pragma once
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>

namespace tiiny::vector {
template<unsigned VP>
TK_DEVICE_INLINE void issueBinary(
    uint64_t op, uint64_t control, uint64_t output, uint64_t left, uint64_t right,
    uint64_t rightBuffer, uint64_t buffers, uint64_t extra) {
    static_assert(VP < 4);
#define BINARY_VP(i)                                                                                 \
    if constexpr (VP == i) {                                                                         \
        asm volatile("xh2_vector512_vp" #i "_3 %0, %1\n" ::"r"(buffers), "r"(extra) : "memory");     \
        asm volatile("xh2_vector512_vp" #i "_2 %0, %1\n" ::"r"(right), "r"(rightBuffer) : "memory"); \
        asm volatile("xh2_vector512_vp" #i "_1 %0, %1\n" ::"r"(output), "r"(left) : "memory");       \
        asm volatile("xh2_vector512_vp" #i "_0 %0, %1\n" ::"r"(op), "r"(control) : "memory");        \
    }
    BINARY_VP(0)
    BINARY_VP(1)
    BINARY_VP(2)
    BINARY_VP(3)
#undef BINARY_VP
}
} // namespace tiiny::vector
