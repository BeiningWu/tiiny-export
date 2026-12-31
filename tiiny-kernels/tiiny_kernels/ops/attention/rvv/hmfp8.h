namespace streaming {
TK_DEVICE inline vint8m1_t bytesAt(unsigned addr) {
    return __riscv_vle8_v_i8m1(reinterpret_cast<const int8_t *>(addr), N);
}

TK_DEVICE inline Vec unpack(vint8m1_t m, Vec scale) {
    auto w = __riscv_vsext_vf2_i16m2(m, N);
    return __riscv_vfmul(__riscv_vfwcvt_f_x_v_f32m4(w, N), scale, N);
}

TK_DEVICE void decode(int offset, int valid) {
    // XH2 G32E8 repeats the exponent in both halves of each 64-element block.
    // Read the first copy, then clear both copies before converting the mantissas.
    static_assert(N == 64 && D % 64 == 0);
    for (int d = 0; d < D; d += 64) {
        auto exponent = __riscv_vmv_v_x_i8m1(0, N);
        for (int bit = 0; bit < 8; ++bit) {
            auto m   = bytesAt(Sm::RawKey + (d + 16 + bit * 2) * Page + offset);
            exponent = __riscv_vor(exponent, __riscv_vsll(__riscv_vand(m, 1, N), bit, N), N);
        }
        auto scale =
            __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll(__riscv_vsext_vf4_i32m4(exponent, N), 23, N));
        for (int j = 0; j < 64; ++j) {
            auto m = bytesAt(Sm::RawKey + (d + j) * Page + offset);
            if (j % 32 >= 16 && !(j & 1)) {
                m = __riscv_vand(m, -2, N);
            }
            save(Sm::Key + (d + j) * N * 4, unpack(m, scale));
        }
    }
    // V packs across tokens. Only even lanes 16..30 and 48..62 carry exponent bits.
    auto lanes    = __riscv_vid_v_u8m1(N);
    auto reserved = __riscv_vmseq(__riscv_vand(lanes, 17, N), 16, N);
    auto keep     = __riscv_vmerge(__riscv_vmv_v_x_i8m1(-1, N), -2, reserved, N);
    for (int d = 0; d < D; ++d) {
        auto m                     = bytesAt(Sm::RawValue + d * Page + offset);
        uint32_t exponent          = 0;
        const size_t vector_length = __riscv_vsetvl_e8m1(N);
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t b;
            int i = 16 + bit * 2;
            asm volatile("vget.x.s %0, %1, %2" : "=r"(b) : "vr"(m), "r"(i), "r"(vector_length));
            exponent |= (b & 1) << (23 + bit);
        }
        auto values = unpack(__riscv_vand(m, keep, N), fill(tiiny::bit_cast<float>(exponent)));
        // A zero weight alone cannot mask a NaN in uninitialized padding.
        if (valid < N) {
            values = __riscv_vfadd_tu(fill(0), values, 0.f, valid);
        }
        save(Sm::Value + d * N * 4, values);
    }
}
} // namespace streaming
