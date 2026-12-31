#pragma once
// Parameterized dual-core FP32-accumulated RMSNorm over 128C-sharded FP16 [Rows, Width].
// Uses VP0..VP3 dotFP32 for partial sum-of-squares, SM2SM partial exchange, and 4-RV RVV scaling.
// Zero scalar loads/stores on Tile SM.
#include <cstdint>
#include <tiiny/kernel.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/bit.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>

namespace tiiny::llm {

TK_DEVICE_INLINE float fp16_u16_to_f32(uint16_t bits) {
    return static_cast<float>(tiiny::bit_cast<float16_t>(bits));
}

TK_DEVICE_INLINE uint16_t f32_to_fp16_u16(float val) {
    return tiiny::bit_cast<uint16_t>(static_cast<float16_t>(val));
}

TK_DEVICE_INLINE float inv_sqrt_f32(float x) {
#ifdef TIINY_HOST_MOCK
    return 1.0f / __builtin_sqrtf(x);
#else
    float root;
    asm volatile("fsqrt.s %0, %1" : "=f"(root) : "f"(x));
    return 1.0f / root;
#endif
}

#ifndef TIINY_HOST_MOCK
TK_DEVICE_INLINE uint16_t lane_u16_fast(vuint16m1_t v, size_t index) {
    uint32_t bits;
    const size_t vl = __riscv_vsetvl_e16m1(32);
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(v), "r"(index), "r"(vl));
    return static_cast<uint16_t>(bits);
}
#endif

TK_DEVICE_INLINE vuint16m1_t pack_u16_32_to_vec(const uint16_t vals[32]) {
    uint32_t z = 0;
    asm volatile("" : "+r"(z));
    vuint16m1_t v = __riscv_vmv_v_x_u16m1(static_cast<uint16_t>(z), 32);
    for (int i = 31; i >= 0; --i) {
        uint32_t w = vals[i];
        asm volatile("" : "+r"(w));
        v = __riscv_vslide1up_vx_u16m1(v, static_cast<uint16_t>(w), 32);
    }
    return v;
}

TK_DEVICE_INLINE float read_f32_from_sm(size_t sm_addr) {
    const auto v = __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(sm_addr), 32);
#ifdef TIINY_HOST_MOCK
    const auto vf     = __riscv_vreinterpret_v_u16m1_f16m1(v);
    const uint32_t lo = vec::lane_bits(vf, 0);
    const uint32_t hi = vec::lane_bits(vf, 1);
#else
    const uint32_t lo = lane_u16_fast(v, 0);
    const uint32_t hi = lane_u16_fast(v, 1);
#endif
    return tiiny::bit_cast<float>(lo | (hi << 16));
}

TK_DEVICE_INLINE void write_f32_16_to_sm(size_t sm_addr, const float vals[16]) {
    uint16_t halves[32];
    for (unsigned i = 0; i < 16; ++i) {
        const uint32_t b  = tiiny::bit_cast<uint32_t>(vals[i]);
        halves[2 * i]     = static_cast<uint16_t>(b & 0xFFFFU);
        halves[2 * i + 1] = static_cast<uint16_t>(b >> 16);
    }
    __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(sm_addr), pack_u16_32_to_vec(halves), 32);
}

TK_DEVICE_INLINE void read_f32_16_from_sm(size_t sm_addr, float vals[16]) {
    const auto v = __riscv_vreinterpret_v_u16m1_f16m1(
        __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(sm_addr), 32));
    for (unsigned i = 0; i < 16; ++i) {
        const uint32_t lo = vec::lane_bits(v, 2 * i);
        const uint32_t hi = vec::lane_bits(v, 2 * i + 1);
        vals[i]           = tiiny::bit_cast<float>(lo | (hi << 16));
    }
}

TK_DEVICE_INLINE void write_fp16_32_to_sm(size_t sm_addr, const uint16_t bits[32]) {
    __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(sm_addr), pack_u16_32_to_vec(bits), 32);
}

TK_DEVICE_INLINE void norm_sm_copy(Context &ctx, unsigned target_tile, unsigned signal, uint64_t from, uint64_t to,
                                   uint64_t layout) {
    using Copy        = cmd::SmDmaCmd;
    const auto target = 1ULL << (2 * target_tile + ctx.corePhyId);
    const auto route  = Copy::route(target, 1ULL << ctx.chipId);
    const auto mode   = target_tile == ctx.tileId ? Copy::Local : Copy::Remote;
    dma::issueRowCopy(route, Copy::addresses(from, to) | mode | signal, layout, layout, Copy::row_buffers(from, to));
}

template<unsigned Unit, unsigned TileUnits>
TK_DEVICE_INLINE void scale_norm_rows(size_t sm_data, size_t sm_weight, const uint16_t *inv_bits, unsigned count) {
    using Cmd                  = cmd::VectorCmd;
    constexpr uint64_t ROW_LAY = cmd::linearLayout(TileUnits);
    constexpr unsigned DONE    = signals::kVectorReduceBase + Unit;
    const unsigned w_w         = sm_weight / 16;
    const unsigned base_w      = sm_data / 16;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned r     = Unit + 4 * i;
        const unsigned row_w = base_w + r * TileUnits;
        Cmd::scaleScalar<Unit>(row_w, row_w, inv_bits[i], ROW_LAY, 0);
        Cmd::saturate<Unit>(row_w, ROW_LAY, DONE, false);
        Cmd::binary<Unit>(Cmd::Mul, row_w, w_w, row_w, ROW_LAY, ROW_LAY, Cmd::FP16, 0);
        Cmd::saturate<Unit>(row_w, ROW_LAY, DONE, i + 1 == count);
    }
}

// Normalizes `rows` rows of `Width` FP16 elements sharded 128C across 4 tiles in-place (sm_data).
// - `sm_data`    : byte offset in Tile SM holding `rows * (Width / 4)` FP16 elements.
// - `sm_weight`  : byte offset in Tile SM holding `Width / 4` FP16 norm weights.
// - `sm_scratch` : byte offset in Tile SM (64B-aligned), size >= 4 * MaxRows * 64 bytes.
//   Layout: 4 consecutive tile slots, each `MaxRows * 64` bytes (64B per row for dotFP32 output).
// Collective on all 4 RVs on each tile!
template<unsigned MaxRows, unsigned Width, unsigned SignalBase = 192>
TK_DEVICE inline void rms_norm_128c(Context &ctx, unsigned rows, size_t sm_data, size_t sm_weight, size_t sm_scratch,
                                    float eps) {
    static_assert(Width % 128 == 0 && MaxRows >= 1 && MaxRows <= 256);
    using Cmd                     = cmd::VectorCmd;
    constexpr unsigned TILE_ELEMS = Width / 4;
    constexpr unsigned TILE_UNITS = TILE_ELEMS / 8; // 16 B = 8 FP16 lanes (SM word)
    constexpr unsigned PART_BYTES = MaxRows * 64;
    constexpr unsigned PART_WORDS = PART_BYTES / 16;
    constexpr uint64_t ROW_SHAPE  = cmd::VectorLayout<1, 1, TILE_UNITS>::bits;
    const unsigned rv             = ctx.hartId % 4;
    const unsigned tile           = ctx.tileId;

    // 1. VP0..VP3 FP32 partial sum-of-squares (RV0 issues 4 rows at a time, matching xh2/tile/norm.h).
    if (rv == 0) {
        const uint64_t my_partial = (sm_scratch + tile * PART_BYTES) / 16;
        const uint64_t data_base  = sm_data / 16;
        for (unsigned r = 0; r < rows; r += 4) {
            const unsigned n = (rows - r < 4) ? (rows - r) : 4;
            // A short final group cannot signal for the VPs it leaves idle.
            // Drain the preceding full group too before SM2SM reads its partials.
            const bool do_sync = ((r & 12) == 12) || (rows - r < 8);
            if (n > 0) {
                const uint64_t d = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 0)) : 0ULL;
                const uint64_t a = data_base + size_t(r + 0) * TILE_UNITS;
                Cmd::dotFP32<0>(a, a, my_partial + size_t(r + 0) * 4, ROW_SHAPE, d);
            }
            if (n > 1) {
                const uint64_t d = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 1)) : 0ULL;
                const uint64_t a = data_base + size_t(r + 1) * TILE_UNITS;
                Cmd::dotFP32<1>(a, a, my_partial + size_t(r + 1) * 4, ROW_SHAPE, d);
            }
            if (n > 2) {
                const uint64_t d = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 2)) : 0ULL;
                const uint64_t a = data_base + size_t(r + 2) * TILE_UNITS;
                Cmd::dotFP32<2>(a, a, my_partial + size_t(r + 2) * 4, ROW_SHAPE, d);
            }
            if (n > 3) {
                const uint64_t d = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 3)) : 0ULL;
                const uint64_t a = data_base + size_t(r + 3) * TILE_UNITS;
                Cmd::dotFP32<3>(a, a, my_partial + size_t(r + 3) * 4, ROW_SHAPE, d);
            }
            if (do_sync) {
                for (unsigned k = 0; k < n; ++k) {
                    sync::wait(signals::kVectorReduceBase + k);
                }
            }
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);

        // 2. Gather each tile's FP32 partials across all 4 tiles via SM2SM.
        const uint64_t src_w = my_partial;
        const uint64_t lay   = cmd::linearLayout(PART_WORDS);
        for (unsigned t = 0; t < 4; ++t) {
            if (t != tile) {
                norm_sm_copy(ctx, t, SignalBase + tile, src_w, src_w, lay);
            }
        }
        for (unsigned t = 0; t < 4; ++t) {
            if (t != tile) {
                sync::wait(SignalBase + t);
            }
        }
        device::barrier::rvWaitForAllCmd(ctx);
        sync::command_barrier_4t(ctx);
    }
    device::barrierForRVsInThisTile(ctx);

    // 3a. Pass A (4 RVs, pure RVV): compute per-row FP16 inv_rms on stack from the 4 tile partials.
    constexpr float INV_WIDTH = 1.0f / static_cast<float>(Width);
    uint16_t inv_bits[(MaxRows + 3) / 4];
    unsigned count = 0;
    for (unsigned r = rv; r < rows; r += 4) {
        float total = 0.0f;
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
            total += read_f32_from_sm(sm_scratch + t * PART_BYTES + size_t(r) * 64);
        }
        inv_bits[count++] = f32_to_fp16_u16(inv_sqrt_f32(total * INV_WIDTH + eps));
    }
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);

    // 3b. Pass B (4 RVs, pure VP0..VP3): scale and apply norm weight in hardware.
    if (count > 0) {
        switch (rv) {
        case 0:
            scale_norm_rows<0, TILE_UNITS>(sm_data, sm_weight, inv_bits, count);
            break;
        case 1:
            scale_norm_rows<1, TILE_UNITS>(sm_data, sm_weight, inv_bits, count);
            break;
        case 2:
            scale_norm_rows<2, TILE_UNITS>(sm_data, sm_weight, inv_bits, count);
            break;
        case 3:
            scale_norm_rows<3, TILE_UNITS>(sm_data, sm_weight, inv_bits, count);
            break;
        }
    }
    device::barrierForRVsInThisTile(ctx);
    if (rv == 0) {
        const unsigned active_vps = rows < 4 ? rows : 4;
        for (unsigned u = 0; u < active_vps; ++u) {
            sync::wait(signals::kVectorReduceBase + u);
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
}

} // namespace tiiny::llm
