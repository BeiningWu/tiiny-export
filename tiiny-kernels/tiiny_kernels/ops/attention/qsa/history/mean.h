#pragma once
#include "history.h"

namespace tiiny::qsa_history {
// Widen each operand before addition. A sum of four finite FP16 keys may
// overflow in FP16 even though their arithmetic mean is representable.
HDPL_KEYWORD_DEVICE __attribute__((noinline)) static void mean_rows(unsigned first, unsigned second, unsigned third, unsigned fourth, unsigned dst) {
    for (unsigned off = 0; off < ROW_BYTES; off += 2 * vec::lanes) {
        const auto a = vec::read(first + off);
        const auto b = vec::read(second + off);
        const auto c = vec::read(third + off);
        const auto d = vec::read(fourth + off);
        auto result  = __riscv_vmv_v_x_u16m1(0, vec::lanes);
#pragma clang loop unroll(disable)
        for (unsigned lane = 0; lane < vec::lanes; ++lane) {
            const float sum  = vec::lane(a, lane) + vec::lane(b, lane) + vec::lane(c, lane) + vec::lane(d, lane);
            const auto value = static_cast<float16_t>(sum * 0.25f);
            result           = __riscv_vslide1down(result, tiiny::bit_cast<uint16_t>(value), vec::lanes);
        }
        vec::write(dst + off, __riscv_vreinterpret_v_u16m1_f16m1(result));
    }
}
} // namespace tiiny::qsa_history
