#pragma once
#include <tiiny/kernel.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>

#include "ties.h"

namespace tiiny::qsa_select {
constexpr unsigned GROUP     = 4;
constexpr unsigned WIDTH     = 128;
constexpr unsigned HEADS     = 4;
constexpr unsigned RVS       = 4;
constexpr unsigned LANES     = 16;
constexpr unsigned ROW_BYTES = WIDTH * sizeof(float16_t);
constexpr unsigned WORD      = 16;

TK_DEVICE inline vuint32m4_t read_scores(unsigned base, unsigned index) {
    const auto *src = reinterpret_cast<const uint16_t *>(base) + index * 2;
    return __riscv_vreinterpret_v_u16m4_u32m4(__riscv_vle16_v_u16m4(src, 128));
}

// Every score row reserves GROUPS entries, including the unused suffix.
// Load full LMUL8 vectors, then count only the valid lanes.
template<bool Half>
TK_DEVICE inline unsigned above(unsigned base, unsigned groups, unsigned value) {
    constexpr unsigned LANES = Half ? 256 : 128;
    static_assert(GROUPS % LANES == 0);
    const auto *p  = reinterpret_cast<const uint16_t *>(base);
    unsigned count = 0;
    for (unsigned i = 0; i < groups; i += LANES) {
        const unsigned n = groups - i < LANES ? groups - i : LANES;
        if constexpr (Half) {
            const auto keys = __riscv_vle16_v_u16m8(p + i, LANES);
            count += __riscv_vcpop(__riscv_vmsgtu(keys, value, n), n);
        } else {
            const auto keys = __riscv_vreinterpret_v_u16m8_u32m8(__riscv_vle16_v_u16m8(p + i * 2, LANES * 2));
            count += __riscv_vcpop(__riscv_vmsgtu(keys, value, n), n);
        }
    }
    return count;
}

template<bool Half>
TK_DEVICE_INLINE vuint32m4_t read_bits(unsigned base, unsigned i) {
    if constexpr (Half) {
        const auto keys = __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t *>(base) + i, 64);
        return __riscv_vwmulu_vx_u32m4(keys, uint16_t{1}, 64);
    } else {
        return read_scores(base, i);
    }
}

// Reproduce the CPU partition history, including the padded suffix.
template<bool Half>
TK_DEVICE __attribute__((noinline)) void resolve_ties(unsigned base, unsigned flags, unsigned length) {
    uint32_t scores[GROUPS];
    uint16_t ids[GROUPS];
    const unsigned groups = length / GROUP;
    for (unsigned i = 0; i < groups; i += 64) {
        const auto values = read_bits<Half>(base, i);
        const size_t vl   = __riscv_vsetvl_e32m4(64);
        for (unsigned j = 0; j < 64; ++j) {
            uint32_t bits;
            asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(values), "r"(j), "r"(vl));
            scores[i + j] = bits;
        }
    }
    break_ties(scores, groups, ids);

    // One integer lane carries four consecutive byte flags on little-endian XH2.
    constexpr unsigned WORDS = 64;
    constexpr unsigned FLAGS = WORDS * sizeof(uint32_t);
    static_assert(GROUPS % FLAGS == 0);
    const unsigned visible = (length + GROUP - 1) / GROUP;
    const unsigned words   = (visible + FLAGS - 1) / FLAGS * WORDS;
    for (unsigned i = 0; i < words; ++i) {
        scores[i] = 0;
    }
    auto *bitmap = reinterpret_cast<uint8_t *>(scores);
    for (unsigned i = 0; i < BUDGET; ++i) {
        bitmap[ids[i]] = 1;
    }
    if (length % GROUP) {
        bitmap[groups] = 1;
    }
    for (unsigned i = 0; i < GROUPS; i += FLAGS) {
        auto lanes = __riscv_vmv_v_x_u32m4(0, WORDS);
        if (i < visible) {
            for (unsigned j = 0; j < WORDS; ++j) {
                lanes = __riscv_vslide1down(lanes, scores[i / sizeof(uint32_t) + j], WORDS);
            }
        }
        __riscv_vse8_v_u8m4(reinterpret_cast<uint8_t *>(flags) + i, __riscv_vreinterpret_v_u32m4_u8m4(lanes), FLAGS);
    }
}

// Always take scores >= minimum, then the first 'slots' matches one
// step below. A zero minimum requests the CPU partition on a padded row.
struct Cutoff {
    unsigned minimum, slots;
};

template<bool Half, unsigned PrefillRows>
TK_DEVICE inline Cutoff threshold(unsigned base, unsigned groups, unsigned upper) {
    constexpr unsigned FIRST_BIT = 1u << (Half ? 14 : (PrefillRows ? 15 : 30));
    unsigned value               = 0;
    if constexpr (PrefillRows && !Half) {
        // A cut at a multiple of 65536 has the identical >= count when
        // comparing only the upper half of each nonnegative FP32 bit pattern.
        // In the first over-budget stripe the cutoff is often zero.
        // An exact positive count avoids all lower-bit scans in this case.
        if (groups <= BUDGET + PrefillRows / GROUP) {
            const unsigned ordered = above<false>(base, groups, 0);
            if (ordered <= BUDGET) {
                return {ordered == BUDGET ? 1U : 0U, 0};
            }
        }
        for (unsigned bit = 1U << 14; bit; bit >>= 1) {
            const unsigned attempt = value | bit;
            const unsigned count   = above<true>(upper, groups, attempt - 1);
            if (count == BUDGET) {
                return {attempt << 16, 0};
            }
            if (count > BUDGET) {
                value = attempt;
            }
        }
        value <<= 16;
    }
    unsigned at_least = groups, higher = 0;
    for (unsigned bit = FIRST_BIT; bit; bit >>= 1) {
        const unsigned attempt = value | bit;
        const unsigned count   = above<Half>(base, groups, attempt - 1);
        if (count == BUDGET) {
            return {attempt, 0};
        }
        if (count > BUDGET) {
            value    = attempt;
            at_least = count;
        } else {
            higher = count;
        }
    }
    if constexpr (Half) {
        // The final bounds count scores >= and > the tied value. Limit
        // ID-based truncation to eight possible swaps relative to the CPU
        // partition and preserve its order for zeros and broad ties.
        constexpr unsigned MAX_TIED_GROUPS = 16;
        if (value && at_least - higher <= MAX_TIED_GROUPS) {
            return {value + 1, BUDGET - higher};
        }
    }
    return {};
}

TK_DEVICE_INLINE vbool8_t take_half(unsigned base, unsigned i, vbool8_t valid, Cutoff &cut) {
    const auto keys = __riscv_vle16_v_u16m2(reinterpret_cast<const uint16_t *>(base) + i, 64);
    const auto wins = __riscv_vmsgeu(keys, cut.minimum, 64);
    if (!cut.slots) {
        return wins;
    }
    auto tied            = __riscv_vmand(valid, __riscv_vmseq(keys, cut.minimum - 1, 64), 64);
    const unsigned count = __riscv_vcpop(tied, 64);
    if (count > cut.slots) {
        const auto excess = vec::after_first(tied, __riscv_vid_v_u16m2(64), cut.slots, 64);
        tied              = __riscv_vmandn(tied, excess, 64);
        cut.slots         = 0;
    } else {
        cut.slots -= count;
    }
    return __riscv_vmor(wins, tied, 64);
}

template<bool Half = false, unsigned PrefillRows = 0>
TK_DEVICE __attribute__((noinline)) void select(unsigned base, unsigned flags, unsigned length, unsigned upper = 0) {
    const unsigned groups = length / GROUP;
    auto cutoff           = groups > BUDGET ? threshold<Half, PrefillRows>(base, groups, upper) : Cutoff{};
    if (groups > BUDGET && !cutoff.minimum) {
        resolve_ties<Half>(base, flags, length);
        return;
    }
    for (unsigned i = 0; i < GROUPS; i += 64) {
        const auto ids = __riscv_vadd(__riscv_vid_v_u16m2(64), i, 64);
        auto take      = __riscv_vmsltu(ids, (length + GROUP - 1) / GROUP, 64);
        if (cutoff.minimum && i < groups) {
            const auto valid = __riscv_vmsltu(ids, groups, 64);
            vbool8_t wins;
            if constexpr (Half) {
                wins = take_half(base, i, valid, cutoff);
            } else {
                wins = __riscv_vmsgeu(read_scores(base, i), cutoff.minimum, 64);
            }
            take = __riscv_vmor(__riscv_vmandn(take, valid, 64), __riscv_vmand(valid, wins, 64), 64);
        }
        const auto bits = __riscv_vmerge(__riscv_vmv_v_x_u8m1(0, 64), 1, take, 64);
        __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(flags) + i, bits, 64);
    }
}
} // namespace tiiny::qsa_select
