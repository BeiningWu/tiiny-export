#pragma once
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>

namespace tiiny::dma {
// rs2 describes the destination, rs3 the source. This order is the same for SM2SM.
// Keep the four writes separate so scalar setup may overlap the DMA issue.
TK_DEVICE_INLINE void issueTranspose(
    uint64_t op, uint64_t control, uint64_t output, uint64_t input,
    uint64_t rs4, uint64_t destination, uint64_t rs6, uint64_t buffers) {
    asm volatile("xh2_transpose_3 %0, %1\n" : : "r"(rs6), "r"(buffers) : "memory");
    asm volatile("xh2_transpose_2 %0, %1\n" : : "r"(rs4), "r"(destination) : "memory");
    asm volatile("xh2_transpose_1 %0, %1\n" : : "r"(output), "r"(input) : "memory");
    asm volatile("xh2_transpose_0 %0, %1\n" : : "r"(op), "r"(control) : "memory");
}
} // namespace tiiny::dma
