#pragma once
#include "product.h"

namespace tiiny::qsa_select {
inline namespace TIINY_ENTRY {
constexpr unsigned STRIDE_BYTES = HEAD_WORDS * WORD;

// Signed integer max removes negative FP32 values without RVV float arithmetic.
TK_DEVICE inline vuint32m4_t relu(unsigned src, unsigned index) {
    const auto bits = __riscv_vreinterpret_v_u32m4_i32m4(read_scores(src, index));
    return __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmax(bits, 0, 64));
}

namespace bounds {
constexpr unsigned RADIUS    = HEADS;
constexpr unsigned LIMIT     = 32;
constexpr unsigned SATURATED = 65535;
static_assert(HEADS == 4 && BUDGET > LIMIT);

enum class Decision { Selected,
                      FullRow,
                      Tied };

TK_DEVICE_INLINE unsigned lane(vuint32m4_t words, unsigned index) {
    // Each FP32 word load uses e16. Keep a fresh e32 vsetvl at every extraction,
    // including each iteration of an unrolled head loop.
    unsigned lanes = 64;
    asm volatile("" : "+r"(lanes));
    const auto vl = __riscv_vsetvl_e32m4(lanes);
    unsigned bits;
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(words), "r"(index), "r"(vl));
    return bits;
}

// A representative exponent sets the bin width for a hart's rows. Any exponent
// works, including when a later row is much larger. Saturation is checked below.
TK_DEVICE __attribute__((noinline)) unsigned sample_exponent(unsigned src, unsigned groups) {
    auto high = __riscv_vmv_v_x_u32m4(0, 64);
    for (unsigned j = 0; j + 64 <= groups; j += 64) {
        for (unsigned h = 0; h < HEADS; ++h) {
            high = __riscv_vmaxu(high, relu(src + h * STRIDE_BYTES, j), 64);
        }
    }
    unsigned maximum = 16u << 23;
    for (unsigned j = 0; j < 64; ++j) {
        const unsigned word = lane(high, j);
        maximum             = word > maximum ? word : maximum;
    }
    return maximum >> 23;
}

// floor(x / unit) for positive binary32, with unit = 2^(exponent - 127 - 15).
// A negative shift already guarantees saturation. A shift >= 24 gives zero,
// including for zero and subnormals because the sampled exponent is >= 16.
TK_DEVICE_INLINE auto bin(vuint32m4_t x, vuint32m4_t bias) {
    const auto exponent = __riscv_vsrl(x, 23, 64);
    const auto delta    = __riscv_vsub(bias, __riscv_vminu(exponent, bias, 64), 64);
    const auto mantissa = __riscv_vsub(x, __riscv_vsll(__riscv_vadd(exponent, -1, 64), 23, 64), 64);
    return __riscv_vsrl(mantissa, __riscv_vminu(delta, 24, 64), 64);
}

TK_DEVICE __attribute__((noinline)) void lower_bounds(unsigned src, unsigned groups, uint16_t *bins, unsigned exponent) {
    auto bias = __riscv_vmv_v_x_u32m4(exponent + 8, 64);
    asm volatile("" : "+vr"(bias));
    for (unsigned j = 0; j < groups; j += 64) {
        auto sum = bin(relu(src, j), bias);
        for (unsigned h = 1; h < HEADS; ++h) {
            sum = __riscv_vadd(sum, bin(relu(src + h * STRIDE_BYTES, j), bias), 64);
        }
        __riscv_vse16_v_u16m2(bins + j, __riscv_vnsrl_wx_u16m2(__riscv_vminu(sum, SATURATED, 64), 0, 64), 64);
    }
}

TK_DEVICE_INLINE float score(unsigned src, unsigned id) {
    float sum = 0;
    for (unsigned h = 0; h < HEADS; ++h) {
        const unsigned word = lane(read_scores(src + h * STRIDE_BYTES, id & ~63u), id % 64);
        if (!(word >> 31)) {
            sum += __builtin_bit_cast(float, word);
        }
    }
    return sum;
}

TK_DEVICE inline Decision emit(const uint16_t *bins, unsigned length, unsigned flags, unsigned threshold) {
    const unsigned groups = length / GROUP;
    for (unsigned i = 0; i < GROUPS; i += 128) {
        const auto keys   = __riscv_vle16_v_u16m4(bins + i, 128);
        const auto ids    = __riscv_vadd(__riscv_vid_v_u16m4(128), i, 128);
        const auto active = __riscv_vmsltu(ids, groups, 128);
        auto take         = __riscv_vmand(__riscv_vmsgtu(keys, threshold, 128), active, 128);
        if (length % GROUP) {
            take = __riscv_vmor(take, __riscv_vmandn(__riscv_vmsltu(ids, groups + 1, 128), active, 128), 128);
        }
        const auto bits = __riscv_vmerge(__riscv_vmv_v_x_u8m2(0, 128), 1, take, 128);
        __riscv_vse8_v_u8m2(reinterpret_cast<uint8_t *>(flags) + i, bits, 128);
    }
    return Decision::Selected;
}

// The four floors lose < 4 bins in total. Rounding three nonnegative FP32
// additions costs < 0.02 bin for an unsaturated total. Thus a gap of five
// bins strictly orders two scores, even at the start of saturation. Retain
// every possible winner in the boundary interval and compare them in FP32.
TK_DEVICE __attribute__((noinline)) Decision select_row(unsigned row, unsigned length, unsigned upper, unsigned flags, unsigned &exponent) {
    const unsigned src    = sm::GATHERED * WORD + row * GROUPS * DOT_BYTES;
    const unsigned groups = length / GROUP;
    auto *bins            = reinterpret_cast<uint16_t *>(upper);
    if (!exponent) {
        exponent = sample_exponent(src, groups);
    }
    lower_bounds(src, groups, bins, exponent);
    unsigned kth = 0;
    for (unsigned bit = 1u << 15; bit; bit >>= 1) {
        const unsigned key  = kth | bit;
        const unsigned rank = above<true>(upper, groups, key - 1);
        if (rank == BUDGET && key > RADIUS && above<true>(upper, groups, key - RADIUS - 1) == BUDGET) {
            return emit(bins, length, flags, key - 1);
        }
        if (rank >= BUDGET) {
            kth = key;
        }
    }
    if (kth <= RADIUS || kth >= SATURATED - RADIUS) {
        exponent = 0;
        return Decision::FullRow;
    }
    const unsigned required = BUDGET - above<true>(upper, groups, kth + RADIUS);
    unsigned ids[LIMIT], count = 0;
    for (unsigned i = 0; i < groups; i += 256) {
        const auto keys     = __riscv_vle16_v_u16m8(bins + i, 256);
        const unsigned n    = groups - i < 256 ? groups - i : 256;
        auto near           = __riscv_vmandn(__riscv_vmsltu(keys, kth + RADIUS + 1, n), __riscv_vmsltu(keys, kth - RADIUS, n), n);
        const unsigned hits = __riscv_vcpop(near, n);
        if (count + hits > LIMIT) {
            return Decision::FullRow;
        }
        for (unsigned j = 0; j < hits; ++j) {
            const unsigned at = __riscv_vfirst(near, n);
            ids[count++]      = i + at;
            near              = __riscv_vmandn(near, __riscv_vmsltu(__riscv_vid_v_u16m8(n), at + 1, n), n);
        }
    }
    if (required == count) {
        return emit(bins, length, flags, kth - RADIUS - 1);
    }
    float best[LIMIT];
    for (unsigned i = 0; i < count; ++i) {
        const unsigned id = ids[i];
        const float value = score(src, id);
        unsigned pos      = i;
        while (pos && best[pos - 1] < value) {
            best[pos] = best[pos - 1];
            ids[pos]  = ids[pos - 1];
            --pos;
        }
        best[pos] = value;
        ids[pos]  = id;
    }
    // The kth bin itself is in the interval, so 0 < required < count here.
    if (best[required] == best[required - 1]) {
        return Decision::Tied;
    }
    // Mark exact winners in the reusable bound row using full vector stores.
    for (unsigned k = 0; k < required; ++k) {
        const unsigned i     = ids[k] & ~31u;
        const unsigned index = ids[k] - i;
        const auto values    = __riscv_vle16_v_u16m1(bins + i, 32);
        const auto pos       = __riscv_vid_v_u16m1(32);
        const auto hit       = __riscv_vmandn(__riscv_vmsltu(pos, index + 1, 32), __riscv_vmsltu(pos, index, 32), 32);
        __riscv_vse16_v_u16m1(bins + i, __riscv_vmerge(values, SATURATED, hit, 32), 32);
    }
    return emit(bins, length, flags, kth + RADIUS);
}
} // namespace bounds
} // namespace TIINY_ENTRY
} // namespace tiiny::qsa_select
