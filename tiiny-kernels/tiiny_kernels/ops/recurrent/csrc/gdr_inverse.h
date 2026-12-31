#pragma once
#include <tiiny/kernel.h>

namespace tiiny::gdr::prefill::tril {
using namespace tiiny;
using vec::Half;

constexpr unsigned ROW = 128;

TK_DEVICE_INLINE Half gather(Half values, unsigned lane) {
    return __riscv_vrgather_vx_f16m1(values, lane, 32);
}

TK_DEVICE_INLINE void accumulate(Half &x, Half t, Half y) {
    x = __riscv_vfmacc_vv_f16m1(x, t, y, 32);
}

// One 4-row panel at a time. Columns 32..63 remain zero in the first 32 rows.
// Each coefficient in the second half feeds both 32-column vectors of a bottom row.
template<bool Bottom>
TK_DEVICE_INLINE void solve(unsigned base, unsigned i) {
    const unsigned out = base + i * ROW;
    const auto c0      = vec::read(out);
    auto x0            = c0;
    const auto c1      = vec::read(out + ROW);
    auto x1            = c1;
    const auto c2      = vec::read(out + 2 * ROW);
    auto x2            = c2;
    const auto c3      = vec::read(out + 3 * ROW);
    auto x3            = c3;
#pragma unroll 1
    for (unsigned k = 1; k < (Bottom ? 32 : i); ++k) {
        const auto y = vec::read(base + k * ROW);
        auto t0      = gather(c0, k);
        auto t1      = gather(c1, k);
        auto t2      = gather(c2, k);
        auto t3      = gather(c3, k);
        // Keep all four independent gathers ahead of their dependent FMAs.
        asm volatile("" : "+vr"(t0), "+vr"(t1), "+vr"(t2), "+vr"(t3));
        accumulate(x0, t0, y);
        accumulate(x1, t1, y);
        accumulate(x2, t2, y);
        accumulate(x3, t3, y);
    }
    const auto a0 = Bottom ? vec::read(out + 64) : c0;
    auto z0       = a0;
    const auto a1 = Bottom ? vec::read(out + ROW + 64) : c1;
    auto z1       = a1;
    const auto a2 = Bottom ? vec::read(out + 2 * ROW + 64) : c2;
    auto z2       = a2;
    const auto a3 = Bottom ? vec::read(out + 3 * ROW + 64) : c3;
    auto z3       = a3;
    if constexpr (Bottom) {
#pragma unroll 1
        for (unsigned k = 32; k < i; ++k) {
            const auto low  = vec::read(base + k * ROW);
            const auto high = vec::read(base + k * ROW + 64);
            auto t0         = gather(a0, k - 32);
            auto t1         = gather(a1, k - 32);
            auto t2         = gather(a2, k - 32);
            auto t3         = gather(a3, k - 32);
            asm volatile("" : "+vr"(t0), "+vr"(t1), "+vr"(t2), "+vr"(t3));
            accumulate(x0, t0, low);
            accumulate(x1, t1, low);
            accumulate(x2, t2, low);
            accumulate(x3, t3, low);
            accumulate(z0, t0, high);
            accumulate(z1, t1, high);
            accumulate(z2, t2, high);
            accumulate(z3, t3, high);
        }
    }
    // Finish the local triangular solve using each row as soon as it is ready.
    const unsigned k = Bottom ? i - 32 : i;
    auto t10         = gather(a1, k);
    auto t20         = gather(a2, k);
    auto t30         = gather(a3, k);
    asm volatile("" : "+vr"(t10), "+vr"(t20), "+vr"(t30));
    accumulate(x1, t10, x0);
    accumulate(x2, t20, x0);
    accumulate(x3, t30, x0);
    if constexpr (Bottom) {
        accumulate(z1, t10, z0);
        accumulate(z2, t20, z0);
        accumulate(z3, t30, z0);
    }
    auto t21 = gather(a2, k + 1);
    auto t31 = gather(a3, k + 1);
    asm volatile("" : "+vr"(t21), "+vr"(t31));
    accumulate(x2, t21, x1);
    accumulate(x3, t31, x1);
    if constexpr (Bottom) {
        accumulate(z2, t21, z1);
        accumulate(z3, t31, z1);
    }
    auto t32 = gather(a3, k + 2);
    asm volatile("" : "+vr"(t32));
    accumulate(x3, t32, x2);
    if constexpr (Bottom) {
        accumulate(z3, t32, z2);
    }
    vec::write(out, x0);
    vec::write(out + ROW, x1);
    vec::write(out + 2 * ROW, x2);
    vec::write(out + 3 * ROW, x3);
    if constexpr (Bottom) {
        vec::write(out + 64, z0);
        vec::write(out + ROW + 64, z1);
        vec::write(out + 2 * ROW + 64, z2);
        vec::write(out + 3 * ROW + 64, z3);
    }
}

TK_DEVICE_INLINE void unit(unsigned base) {
    const auto ids = __riscv_vid_v_u16m1(32);
    for (unsigned k = 0; k < 32; ++k) {
        auto *dst       = reinterpret_cast<uint16_t *>(base + k * ROW);
        const auto y    = __riscv_vle16_v_u16m1(dst, 32);
        const auto mask = __riscv_vmseq(ids, k, 32);
        __riscv_vse16_v_u16m1(dst, __riscv_vmerge(y, uint16_t{0x3c00}, mask, 32), 32);
    }
}

// In-place FP16 inverse of I - A for one strictly lower triangular A.
// The caller owns one aligned, row-major 64x64 head in SM and the DMA/RVV fences.
// Solve B = A + A * B with no diagonal, then materialize I + B.
TK_DEVICE_INLINE void invert(unsigned base) {
    for (unsigned i = 0; i < 32; i += 4) {
        solve<false>(base, i);
    }
    for (unsigned i = 32; i < 64; i += 4) {
        solve<true>(base, i);
    }
    unit(base);
    unit(base + 32 * ROW + 64);
}
} // namespace tiiny::gdr::prefill::tril
