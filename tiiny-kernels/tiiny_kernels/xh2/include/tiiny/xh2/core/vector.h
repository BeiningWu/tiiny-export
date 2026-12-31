#pragma once
// Launch one 320-bit XH2 VP command, high words first. Completion belongs to the caller.
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>

namespace tiiny::vector {
template<unsigned VP>
TK_DEVICE_INLINE void issueSplit(
    uint64_t op, uint64_t control, uint64_t output, uint64_t input, uint64_t buffers) {
    static_assert(VP < 4);
#define ISSUE_VP(i)                                                                             \
    if constexpr (VP == i) {                                                                    \
        asm volatile("xh2_vector320_vp" #i "_2 %0, zero\n" ::"r"(buffers) : "memory");          \
        asm volatile("xh2_vector320_vp" #i "_1 %0, %1\n" ::"r"(output), "r"(input) : "memory"); \
        asm volatile("xh2_vector320_vp" #i "_0 %0, %1\n" ::"r"(op), "r"(control) : "memory");   \
    }
    ISSUE_VP(0)
    ISSUE_VP(1)
    ISSUE_VP(2)
    ISSUE_VP(3)
#undef ISSUE_VP
}

// Keep all three writes together for reductions. The conversion path allows
// scalar setup between writes, matching the original SDK command stream.
template<unsigned VP>
TK_DEVICE_INLINE void issue(
    uint64_t op, uint64_t control, uint64_t output, uint64_t input, uint64_t buffers) {
    static_assert(VP < 4);
#define ISSUE_VP(i)                                                                                            \
    if constexpr (VP == i) {                                                                                   \
        asm volatile("xh2_vector320_vp" #i "_2 %0, zero\nxh2_vector320_vp" #i "_1 %1, %2\nxh2_vector320_vp" #i \
                     "_0 %3, %4" ::"r"(buffers),                                                               \
                     "r"(output), "r"(input), "r"(op), "r"(control) : "memory");                               \
    }
    ISSUE_VP(0)
    ISSUE_VP(1)
    ISSUE_VP(2)
    ISSUE_VP(3)
#undef ISSUE_VP
}
} // namespace tiiny::vector
