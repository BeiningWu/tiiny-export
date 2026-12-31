#include <tiiny/xh2/core/bit.h>

namespace streaming {
using Vec = vfloat32m4_t;

TK_DEVICE inline Vec fill(float x) {
    return __riscv_vfmv_v_f_f32m4(x, N);
}

TK_DEVICE inline Vec load(unsigned addr) {
    return __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(addr), N);
}

TK_DEVICE inline void save(unsigned addr, Vec x) {
    __riscv_vse32_v_f32m4(reinterpret_cast<float *>(addr), x, N);
}

TK_DEVICE inline Vec halfInput(unsigned addr) {
    auto x = __riscv_vle16_v_f16m2(reinterpret_cast<const _Float16 *>(addr), N);
    return __riscv_vfwcvt_f(x, N);
}

TK_DEVICE inline uint32_t lane(vfloat32m1_t x, int i) {
    uint32_t bits;
    const size_t vector_length = __riscv_vsetvl_e32m1(16);
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(x), "r"(i), "r"(vector_length));
    return bits;
}

TK_DEVICE inline float scalar(vfloat32m1_t x) {
    return tiiny::bit_cast<float>(lane(x, 0));
}

TK_DEVICE inline Vec exponential(Vec x) {
    // x <= 0. Split x = n log(2) + r, and evaluate exp(r) on [-0.35, 0.35].
    x          = __riscv_vfmax(x, -80.0f, N);
    auto n     = __riscv_vfcvt_x(__riscv_vfmul(x, 1.44269504f, N), __RISCV_FRM_RNE, N);
    auto r     = __riscv_vfsub(x, __riscv_vfmul(__riscv_vfcvt_f(n, N), 0.69314718f, N), N);
    auto scale = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll(__riscv_vadd(n, 127, N), 23, N));
    Vec p      = __riscv_vfadd(__riscv_vfmul(r, 1.f / 120, N), 1.f / 24, N);
    p          = __riscv_vfadd(__riscv_vfmul(p, r, N), 1.f / 6, N);
    p          = __riscv_vfadd(__riscv_vfmul(p, r, N), 0.5f, N);
    p          = __riscv_vfadd(__riscv_vfmul(p, r, N), 1.f, N);
    return __riscv_vfmul(__riscv_vfadd(__riscv_vfmul(p, r, N), 1.f, N), scale, N);
}
} // namespace streaming
