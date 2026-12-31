namespace streaming {
TK_DEVICE Vec scores(int row, int offset) {
    Vec dot = fill(0);
    for (int d = 0; d < D; d += 16) {
        auto q = __riscv_vfwcvt_f(
            __riscv_vle16_v_f16mf2(reinterpret_cast<_Float16 *>(Sm::Query + 2 * (row * D + d)), 16), 16);
        for (int j = 0; j < 16; ++j) {
            float factor = tiiny::bit_cast<float>(lane(q, j));
            dot          = __riscv_vfadd(dot, __riscv_vfmul(load(Sm::Key + (d + j) * N * 4), factor, N), N);
        }
    }
    auto mask = halfInput(Sm::Mask + offset * 2);
    return __riscv_vfmax(__riscv_vfadd(__riscv_vfadd(dot, mask, N), mask, N), -65504.f, N);
}

TK_DEVICE void accumulate(int row, Vec probs, float rescale, bool first) {
    for (int d = 0; d < D; d += 16) {
        auto chunk = __riscv_vfmv_v_f_f32m1(0, 16);
        for (int j = 0; j < 16; ++j) {
            Vec product                = __riscv_vfmul(probs, load(Sm::Value + (d + j) * N * 4), N);
            auto total                 = __riscv_vfredusum(product, __riscv_vfmv_v_f_f32m1(0, 16), N);
            auto bits                  = lane(total, 0);
            const size_t vector_length = __riscv_vsetvl_e32m1(16);
            asm volatile("vset.s.x %0, %1, %2" : "+vr"(chunk) : "r"(bits), "r"(j), "r"(vector_length));
        }
        auto addr = reinterpret_cast<float *>(Sm::Accumulator + 4 * (row * D + d));
        if (!first) {
            chunk = __riscv_vfadd(chunk, __riscv_vfmul(__riscv_vle32_v_f32m1(addr, 16), rescale, 16), 16);
        }
        __riscv_vse32_v_f32m1(addr, chunk, 16);
    }
}
} // namespace streaming
