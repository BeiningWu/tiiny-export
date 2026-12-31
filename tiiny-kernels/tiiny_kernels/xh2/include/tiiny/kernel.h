#pragma once
#include <tiiny/entry.h>
#include "rv/RVVIntrinsic.h"
#include <tiiny/dma.h>
#include <tiiny/xh2/core/bit.h>

namespace tiiny {
namespace vec {
using Half             = vfloat16m1_t;
constexpr size_t lanes = 32;

HDPL_KEYWORD_DEVICE inline Half read(size_t address) {
    return __riscv_vle16_v_f16m1(reinterpret_cast<const float16_t *>(address), lanes);
}

HDPL_KEYWORD_DEVICE inline void write(size_t address, Half value) {
    __riscv_vse16_v_f16m1(reinterpret_cast<float16_t *>(address), value, lanes);
}

HDPL_KEYWORD_DEVICE inline Half splat(float value) {
    // Vector addresses point into tile SM. Do not let clang splat from a
    // constant pool in RV memory.
    uint16_t bits = tiiny::bit_cast<uint16_t>(static_cast<float16_t>(value));
    // Construct the vector inside the live tile. Hoisting a literal splat
    // across a DMA call causes a whole-register spill to the RV stack.
    asm volatile("" : "+r"(bits));
    return __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vmv_v_x_u16m1(bits, lanes));
}

HDPL_KEYWORD_DEVICE inline uint16_t lane_bits(Half x, size_t index) {
    uint32_t bits;
    const size_t vector_length = __riscv_vsetvl_e16m1(lanes);
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(x), "r"(index), "r"(vector_length));
    return static_cast<uint16_t>(bits);
}

HDPL_KEYWORD_DEVICE inline float lane(Half x, size_t index) {
    return tiiny::bit_cast<float16_t>(lane_bits(x, index));
}

// Given lane IDs 0..vl-1, remove the first 'count' matches in lane order.
// Top-K callers have already counted the mask. Keep it in registers while
// locating the last tied lane, avoiding unaligned suffix loads.
template<typename Mask, typename Ids>
TK_DEVICE_INLINE Mask after_first(Mask mask, Ids ids, unsigned count, size_t vl) {
    for (unsigned i = 0; i < count; ++i) {
        const auto first = __riscv_vfirst(mask, vl);
        mask             = __riscv_vmand(mask, __riscv_vmsgtu(ids, first, vl), vl);
    }
    return mask;
}

#define TK_BINARY(name, instruction)                       \
    HDPL_KEYWORD_DEVICE inline Half name(Half x, Half y) { \
        return instruction(x, y, lanes);                   \
    }
TK_BINARY(add, __riscv_vfadd)
TK_BINARY(sub, __riscv_vfsub)
TK_BINARY(mul, __riscv_vfmul)
TK_BINARY(div, __riscv_vfdiv)
TK_BINARY(maximum, __riscv_vfmax)
TK_BINARY(minimum, __riscv_vfmin)
#undef TK_BINARY

HDPL_KEYWORD_DEVICE inline Half abs(Half x) {
    return maximum(x, sub(splat(0), x));
}

HDPL_KEYWORD_DEVICE inline Half sqrt(Half x) {
    return __riscv_vfsqrt(x, lanes);
}

HDPL_KEYWORD_DEVICE inline Half rsqrt(Half x) {
    return div(splat(1), sqrt(x));
}

} // namespace vec

constexpr size_t bank_bytes = 65536;

namespace detail {
template<unsigned Inputs>
TK_DEVICE_INLINE void load_banks(Context &ctx, size_t gm_offset, size_t bytes) {
    constexpr unsigned BASE = signals::kPipelineLoadBase;
    static_assert(Inputs && BASE + Inputs <= signals::kNlActivateDone);
    for (unsigned slot = 0; slot < Inputs; ++slot) {
        dma::load(ctx, slot, gm_offset, slot * bank_bytes, bytes, BASE + slot);
    }
    sync::waitAll<BASE, Inputs>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
} // namespace detail

template<size_t Elements, size_t Chunk, class F, size_t Inputs = map_inputs>
HDPL_KEYWORD_DEVICE inline void map(Context &ctx, F apply) {
    static_assert(Elements > 0 && Elements % 32 == 0 && Chunk > 0 && Chunk <= 32768 && Chunk % 32 == 0);
    static_assert(TIINY_NCORE == 2 && Inputs >= 1 && Inputs <= 4 && Inputs <= map_inputs);
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const size_t tile   = ctx.coreId * 4 + ctx.tileId;
    const size_t offset = tile * (Chunk * 2);
    const auto run      = [&](size_t base_offset, size_t bytes) {
        detail::load_banks<Inputs>(ctx, base_offset, bytes);
        for (size_t offset_in_chunk = 0; offset_in_chunk < bytes; offset_in_chunk += 64) {
            if constexpr (Inputs == 1) {
                vec::write(offset_in_chunk, apply(vec::read(offset_in_chunk)));
            }
            if constexpr (Inputs == 2) {
                vec::write(offset_in_chunk, apply(vec::read(offset_in_chunk), vec::read(bank_bytes + offset_in_chunk)));
            }
            if constexpr (Inputs == 3) {
                vec::write(offset_in_chunk, apply(vec::read(offset_in_chunk), vec::read(bank_bytes + offset_in_chunk), vec::read(2 * bank_bytes + offset_in_chunk)));
            }
            if constexpr (Inputs == 4) {
                vec::write(offset_in_chunk, apply(vec::read(offset_in_chunk), vec::read(bank_bytes + offset_in_chunk), vec::read(2 * bank_bytes + offset_in_chunk), vec::read(3 * bank_bytes + offset_in_chunk)));
            }
        }
        dma::store_blocking(ctx, TIINY_OUTPUT_SLOT, base_offset, 0, bytes, signals::kStoreDone);
    };
    if constexpr (Elements == 8 * Chunk) {
        run(offset, Chunk * 2);
        return;
    }
    for (size_t begin = tile * Chunk; begin < Elements; begin += 8 * Chunk) {
        const size_t bytes = (Elements - begin < Chunk ? Elements - begin : Chunk) * 2;
        run(begin * 2, bytes);
    }
}
} // namespace tiiny
