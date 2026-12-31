#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <hmipu_vector.h>
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/bit.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/sm_layout.h>
#include <tiiny/xh2/tile/pack.h>
#include <tiiny/xh2/te/projection_input.h>

namespace tiiny::tile {
namespace scalar {
#ifdef TIINY_HOST_MOCK
inline float read_float(uint64_t) {
    return 0.f;
}

inline void read_groups(uint64_t, uint32_t *, unsigned) {}

inline float inv_sqrt(float x) {
    return x;
}

inline uint16_t f32_to_f16_bits(float) {
    return 0;
}
#else
HDPL_KEYWORD_DEVICE inline uint16_t lane_u16(vuint16m1_t v, size_t index) {
    uint32_t bits;
    const size_t vl = __riscv_vsetvl_e16m1(32);
    asm volatile("vget.x.s %0, %1, %2" : "=r"(bits) : "vr"(v), "r"(index), "r"(vl));
    return static_cast<uint16_t>(bits);
}

HDPL_KEYWORD_DEVICE inline float read_float(uint64_t addr) {
    const auto v      = __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(addr), 32);
    const uint32_t lo = lane_u16(v, 0);
    const uint32_t hi = lane_u16(v, 1);
    return tiiny::bit_cast<float>(lo | (hi << 16));
}

HDPL_KEYWORD_DEVICE inline void read_groups(uint64_t addr, uint32_t *out, unsigned count) {
    for (unsigned base = 0; base < count; base += 16) {
        const unsigned n = (count - base < 16) ? (count - base) : 16;
        const auto v     = __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(addr + base * 4ULL), n * 2);
        for (unsigned i = 0; i < n; ++i) {
            const uint32_t lo = lane_u16(v, i * 2);
            const uint32_t hi = lane_u16(v, i * 2 + 1);
            out[base + i]     = lo | (hi << 16);
        }
    }
}

HDPL_KEYWORD_DEVICE inline float inv_sqrt(float variance) {
    float root;
    asm volatile("fsqrt.s %0, %1" : "=f"(root) : "f"(variance));
    return 1.f / root;
}

HDPL_KEYWORD_DEVICE inline uint16_t f32_to_f16_bits(float value) {
    return tiiny::bit_cast<uint16_t>(static_cast<_Float16>(value));
}
#endif
} // namespace scalar

struct RmsNormAdaLnConfig {
    unsigned rows;
    unsigned hidden;
    unsigned group_tokens;
    unsigned scratch_addr;
    unsigned partial_addr;
    unsigned packed_input_addr;
    unsigned norm_w_addr;
    unsigned scale_addr;
    unsigned shift_addr;
    unsigned mod_rows = 1;
};

// 4-tile RMSNorm + AdaLN + Pack256C stage (1024 rows in 256-row batches).
// Contract: hartId % 4 == 0 across all 4 tiles of one core; uses signals
// kInputLoadDone, kVectorReduceBase+0..3, kGatherBase+0..3, kPack256CBase+0..3;
// exits with barrier::alignCmdInThisCore(ctx).
template<RmsNormAdaLnConfig Cfg>
struct RmsNormAdaLn {
    using Cmd   = cmd::VectorCmd;
    using SmCmd = cmd::SmDmaCmd;

    static constexpr unsigned Rows           = Cfg.rows;
    static constexpr unsigned Hidden         = Cfg.hidden;
    static constexpr unsigned GroupTokens    = Cfg.group_tokens;
    static constexpr unsigned Groups         = Rows / GroupTokens;
    static constexpr unsigned BatchRows      = 256;
    static constexpr unsigned TILE_HIDDEN    = Hidden / 4;
    static constexpr unsigned TILE_ROW_BYTES = TILE_HIDDEN * sizeof(uint16_t);
    static constexpr unsigned FULL_ROW_BYTES = Hidden * sizeof(uint16_t);
    static constexpr unsigned TILE_UNITS     = TILE_HIDDEN / 8;
    static constexpr unsigned PARTIAL_TILE   = BatchRows * 64;
    static constexpr unsigned PARTIAL_WORDS  = PARTIAL_TILE / 16;
    static constexpr uint64_t ROW_SHAPE      = cmd::VectorLayout<1, 1, TILE_UNITS>::bits;

    static_assert(Rows == 1024 && Rows % BatchRows == 0 && Rows % GroupTokens == 0);
    static_assert(Groups <= 16 && GroupTokens == 64 && Hidden % 256 == 0);
    static_assert(Cfg.mod_rows > 0 && Cfg.mod_rows <= mem::kSmLimitBytes / TILE_ROW_BYTES,
                  "RmsNormAdaLn mod_rows exceeds 4 MiB SM");
    static_assert((Cfg.scratch_addr | Cfg.partial_addr | Cfg.packed_input_addr | Cfg.norm_w_addr | Cfg.scale_addr |
                   Cfg.shift_addr) %
                      64 ==
                  0);
    static_assert(
        mem::isValidLayout({
            {Cfg.scratch_addr, BatchRows * TILE_ROW_BYTES},
            {Cfg.partial_addr, 4 * PARTIAL_TILE},
            {Cfg.packed_input_addr, Rows * Hidden / 4},
            {Cfg.norm_w_addr, TILE_ROW_BYTES},
            {Cfg.scale_addr, Cfg.mod_rows * TILE_ROW_BYTES},
            {Cfg.shift_addr, Cfg.mod_rows * TILE_ROW_BYTES},
        }),
        "RmsNormAdaLn SM regions must be 64-byte aligned, disjoint and within 4 MiB");

    using Input = tiiny::te::PackInput<Hidden, Cfg.packed_input_addr, Cfg.scratch_addr>;

    static HDPL_KEYWORD_DEVICE void exchange_partials(Context &ctx) {
        const uint64_t addr   = (Cfg.partial_addr + ctx.tileId * PARTIAL_TILE) / 16;
        constexpr uint64_t ly = cmd::linearLayout(PARTIAL_WORDS);
#pragma unroll
        for (unsigned step = 1; step <= 3; ++step) {
            const unsigned target = (ctx.tileId + step) & 3U;
            const uint64_t route  = SmCmd::route(1ULL << (2 * target + ctx.corePhyId), 1ULL << ctx.chipId);
            // The final remote send also raises SMS on the sender (SYNC_EN_SMS_SMD) so waitAll
            // releases both incoming SMD writes and this tile's outgoing partial-buffer reads.
            const uint64_t sig  = step == 3 ? (SmCmd::Local | SmCmd::Remote) : SmCmd::Remote;
            const uint64_t ctrl = (signals::kGatherBase + ctx.tileId) | sig | SmCmd::addresses(addr, addr) | (5ULL << 30);
            dma::issueRowCopy(route, ctrl, ly, ly, SmCmd::buffers(addr, addr));
        }
        sync::waitAll<signals::kGatherBase, 4>();
        barrier::alignCmdInThisCore(ctx);
    }

    template<unsigned VP>
    static HDPL_KEYWORD_DEVICE void dot_row(uint64_t row_sm16, uint64_t out_sm16, uint64_t done = 0) {
        Cmd::dotFP32<VP>(row_sm16, row_sm16, out_sm16, ROW_SHAPE, done);
    }

    template<unsigned VP>
    static HDPL_KEYWORD_DEVICE void prescale_and_dot(uint64_t row_sm16, uint64_t out_sm16, uint64_t done = 0) {
        constexpr uint16_t SCALE_64 = 0x5400; // 64.0h (exact power of two; lifts h3_scaled out of any_small)
        Cmd::scaleScalar<VP>(row_sm16, row_sm16, SCALE_64, ROW_SHAPE);
        Cmd::dotFP32<VP>(row_sm16, row_sm16, out_sm16, ROW_SHAPE, done);
    }

    template<unsigned VP>
    static HDPL_KEYWORD_DEVICE void rescale_and_dot(uint64_t row_sm16, uint64_t out_sm16) {
        constexpr uint16_t SCALE_1024 = 0x6400; // 1024.0h (exact power of two)
        Cmd::scaleScalar<VP>(row_sm16, row_sm16, SCALE_1024, ROW_SHAPE);
        Cmd::dotFP32<VP>(row_sm16, row_sm16, out_sm16, ROW_SHAPE, Cmd::Sync | (signals::kVectorReduceBase + VP));
    }

    template<unsigned VP>
    static HDPL_KEYWORD_DEVICE void modulate_row(uint64_t row_sm16, uint16_t factor, unsigned group,
                                                 uint64_t done = 0) {
        constexpr uint64_t norm_w = Cfg.norm_w_addr / 16;
        const uint64_t scale_g    = Cfg.scale_addr / 16 + group * TILE_UNITS;
        const uint64_t shift_g    = Cfg.shift_addr / 16 + group * TILE_UNITS;
        Cmd::scaleScalar<VP>(row_sm16, row_sm16, factor, ROW_SHAPE);
        Cmd::binary<VP>(Cmd::MaskMul, row_sm16, norm_w, row_sm16, ROW_SHAPE, ROW_SHAPE, Cmd::FP16);
        Cmd::binary<VP>(Cmd::MaskMul, row_sm16, scale_g, row_sm16, ROW_SHAPE, ROW_SHAPE, Cmd::FP16);
        Cmd::binary<VP>(Cmd::MaskAdd, row_sm16, shift_g, row_sm16, ROW_SHAPE, ROW_SHAPE, Cmd::FP16, done);
    }

    static HDPL_KEYWORD_DEVICE void normalize_and_pack(Context &ctx, uint64_t src_gm, const uint32_t *group_ids,
                                                       float eps) {
        const uint64_t my_partial  = (Cfg.partial_addr + ctx.tileId * PARTIAL_TILE) / 16;
        constexpr uint64_t scratch = Cfg.scratch_addr / 16;
        const bool prescale        = eps < 1e-8f;
        const float eff_eps        = prescale ? eps * 4096.f : eps;
        uint16_t factors[BatchRows];
        bool small_mask[BatchRows];
        float variance[BatchRows];

        for (unsigned row = 0; row < Rows; row += BatchRows) {
            if (row) {
                // Ensure all tiles finished reading scratch before tile 0 multicasts the next batch.
                barrier::alignCmdInThisCore(ctx);
            }
            Input::distribute(ctx, src_gm + row * FULL_ROW_BYTES);
            sync::wait(signals::kInputLoadDone);
            for (unsigned i = 0; i < BatchRows; i += 4) {
                const bool do_sync = ((i & 12) == 12);
                const uint64_t d0  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 0)) : 0ULL;
                const uint64_t d1  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 1)) : 0ULL;
                const uint64_t d2  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 2)) : 0ULL;
                const uint64_t d3  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 3)) : 0ULL;
                if (prescale) {
                    prescale_and_dot<0>(scratch + (i + 0) * TILE_UNITS, my_partial + (i + 0) * 4, d0);
                    prescale_and_dot<1>(scratch + (i + 1) * TILE_UNITS, my_partial + (i + 1) * 4, d1);
                    prescale_and_dot<2>(scratch + (i + 2) * TILE_UNITS, my_partial + (i + 2) * 4, d2);
                    prescale_and_dot<3>(scratch + (i + 3) * TILE_UNITS, my_partial + (i + 3) * 4, d3);
                } else {
                    dot_row<0>(scratch + (i + 0) * TILE_UNITS, my_partial + (i + 0) * 4, d0);
                    dot_row<1>(scratch + (i + 1) * TILE_UNITS, my_partial + (i + 1) * 4, d1);
                    dot_row<2>(scratch + (i + 2) * TILE_UNITS, my_partial + (i + 2) * 4, d2);
                    dot_row<3>(scratch + (i + 3) * TILE_UNITS, my_partial + (i + 3) * 4, d3);
                }
                if (do_sync) {
                    sync::waitAll<signals::kVectorReduceBase, 4>();
                }
            }
            exchange_partials(ctx);
            barrier::rvWaitForSyncCmdDone(ctx);

            bool any_small = false;
            for (unsigned i = 0; i < BatchRows; ++i) {
                float sum = 0.f;
                for (unsigned t = 0; t < 4; ++t) {
                    sum += scalar::read_float(Cfg.partial_addr + t * PARTIAL_TILE + i * 64);
                }
                const float var = sum / static_cast<float>(Hidden);
                variance[i]     = var;
                const bool low  = var < 0x1p-12f;
                small_mask[i]   = low;
                any_small |= low;
            }
            barrier::rvWaitForRvvDone(ctx);
            barrier::alignCmdInThisCore(ctx);

            if (any_small) {
                unsigned batch[4];
                unsigned count   = 0;
                const auto flush = [&]() {
                    if (count > 0) {
                        rescale_and_dot<0>(scratch + batch[0] * TILE_UNITS, my_partial + batch[0] * 4);
                    }
                    if (count > 1) {
                        rescale_and_dot<1>(scratch + batch[1] * TILE_UNITS, my_partial + batch[1] * 4);
                    }
                    if (count > 2) {
                        rescale_and_dot<2>(scratch + batch[2] * TILE_UNITS, my_partial + batch[2] * 4);
                    }
                    if (count > 3) {
                        rescale_and_dot<3>(scratch + batch[3] * TILE_UNITS, my_partial + batch[3] * 4);
                    }
                    for (unsigned k = 0; k < count; ++k) {
                        sync::wait(signals::kVectorReduceBase + k);
                    }
                    count = 0;
                };
                for (unsigned i = 0; i < BatchRows; ++i) {
                    if (small_mask[i]) {
                        batch[count++] = i;
                        if (count == 4) {
                            flush();
                        }
                    }
                }
                flush();
                exchange_partials(ctx);
                barrier::rvWaitForSyncCmdDone(ctx);
                for (unsigned i = 0; i < BatchRows; ++i) {
                    if (small_mask[i]) {
                        float scaled = 0.f;
                        for (unsigned t = 0; t < 4; ++t) {
                            scaled += scalar::read_float(Cfg.partial_addr + t * PARTIAL_TILE + i * 64);
                        }
                        const float inv = scalar::inv_sqrt(scaled / static_cast<float>(Hidden) + eff_eps * 1048576.f);
                        factors[i]      = scalar::f32_to_f16_bits(inv);
                    }
                }
                barrier::rvWaitForRvvDone(ctx);
                barrier::alignCmdInThisCore(ctx);
            }
            for (unsigned i = 0; i < BatchRows; ++i) {
                if (!small_mask[i]) {
                    factors[i] = scalar::f32_to_f16_bits(scalar::inv_sqrt(variance[i] + eff_eps));
                }
            }

            // Within one 64-row group, every row shares the same modulation index.
            for (unsigned i = 0; i < BatchRows; i += 4) {
                const unsigned g   = group_ids[(row + i) / GroupTokens];
                const bool do_sync = ((i & 12) == 12);
                const uint64_t d0  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 0)) : 0ULL;
                const uint64_t d1  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 1)) : 0ULL;
                const uint64_t d2  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 2)) : 0ULL;
                const uint64_t d3  = do_sync ? (Cmd::Sync | (signals::kVectorReduceBase + 3)) : 0ULL;
                modulate_row<0>(scratch + (i + 0) * TILE_UNITS, factors[i + 0], g, d0);
                modulate_row<1>(scratch + (i + 1) * TILE_UNITS, factors[i + 1], g, d1);
                modulate_row<2>(scratch + (i + 2) * TILE_UNITS, factors[i + 2], g, d2);
                modulate_row<3>(scratch + (i + 3) * TILE_UNITS, factors[i + 3], g, d3);
                if (do_sync) {
                    sync::waitAll<signals::kVectorReduceBase, 4>();
                }
            }
            pack256C_fast<BatchRows, Hidden>(ctx, Cfg.scratch_addr, Cfg.packed_input_addr + row * Hidden / 4);
        }
        barrier::alignCmdInThisCore(ctx);
    }
};
} // namespace tiiny::tile
