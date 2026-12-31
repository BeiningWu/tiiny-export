#pragma once
#include <tiiny/kernel.h>
#include "routing_layout.h"

namespace tiiny::moe::small {
// Preserve the selected expert order. Scaling by 2^12 keeps the clamped
// exponentials normal in FP16 and the sum <= 32768. exp(-18) rounds to zero after division.
TK_DEVICE inline vec::Half probabilities(vec::Half x) {
    constexpr auto N = RoutingLayout::TOP_K;
    static_assert(N == 8);
    const auto peak  = tiiny::bit_cast<float16_t>(vec::lane_bits(__riscv_vfredmax(x, x, N), 0));
    const auto delta = __riscv_vfmax(__riscv_vfsub(x, peak, N), -18.f, N);
    const auto z     = __riscv_vfmul(delta, 1.44269504f, N);
    const auto n     = __riscv_vfcvt_x(z, N);
    const auto f     = __riscv_vfsub(z, __riscv_vfcvt_f(n, N), N);
    auto p           = __riscv_vfmul(f, 0.055504f, N);
    p                = __riscv_vfadd(p, 0.240226f, N);
    p                = __riscv_vfmul(p, f, N);
    p                = __riscv_vfadd(p, 0.693147f, N);
    p                = __riscv_vfmul(p, f, N);
    p                = __riscv_vfadd(p, 1.0f, N);
    const auto scale = __riscv_vsll(__riscv_vadd(n, 15 + 12, N), 10, N);
    const auto exp   = __riscv_vfmul(p, __riscv_vreinterpret_v_i16m1_f16m1(scale), N);
    const auto total = __riscv_vfredusum(exp, __riscv_vfmv_v_f_f16m1(0, N), N);
    const auto denom = tiiny::bit_cast<float16_t>(vec::lane_bits(total, 0));
    return __riscv_vfdiv_vf_f16m1(exp, denom, N);
}
} // namespace tiiny::moe::small
