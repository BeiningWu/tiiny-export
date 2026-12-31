#pragma once
#include <cstdint>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/device.h>
#endif
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::tile {
template<unsigned VP, unsigned WidthUnits>
TK_DEVICE_INLINE void gated_add_4rows(uint64_t out_sm16,
                                      uint64_t residual_sm16,
                                      uint64_t gate_sm16, uint64_t done = 0) {
    using cmd::VectorCmd;
    constexpr uint64_t shape = cmd::VectorLayout<1, 4, WidthUnits, WidthUnits>::bits;
    constexpr uint64_t bcast = cmd::VectorLayout<1, 4, WidthUnits, 0>::bits;
    VectorCmd::binary<VP>(VectorCmd::MaskMul, out_sm16, gate_sm16, out_sm16, shape, bcast, VectorCmd::FP16);
    VectorCmd::binary<VP>(VectorCmd::MaskAdd, out_sm16, residual_sm16, out_sm16, shape, shape, VectorCmd::FP16, done);
}

// In-place NL LUT activation followed by saturating FP16 multiply.
// GateSm16 is the SM address in 16-byte units; Bytes covers the activated span.
template<uint64_t GateSm16, unsigned Bytes, unsigned ChunkUnits>
struct LutGatedProduct {
    static_assert(Bytes > 0 && Bytes % 256 == 0 && Bytes / 64 <= 65536,
                  "Bytes must be a positive multiple of 256 up to 4 MiB");
    static_assert(ChunkUnits > 0 && ChunkUnits % 4 == 0 && ChunkUnits / 4 <= 65536 && ChunkUnits * 16 <= Bytes,
                  "ChunkUnits must be a positive multiple of 4 within activated Bytes");
    static_assert(GateSm16 % 4 == 0 && GateSm16 <= (mem::kSmLimitBytes - Bytes) / 16,
                  "Gate SM16 address must be 64-byte aligned and fit Bytes within 4 MiB SM");

    static HDPL_KEYWORD_DEVICE void activate() {
        tiiny::nl::applyInPlace(GateSm16, Bytes / 64, tiiny::signals::kNlActivateDone);
    }

    template<unsigned VP>
    static HDPL_KEYWORD_DEVICE void multiply(uint64_t gateBase, uint64_t upBase) {
        using cmd::VectorCmd;
        const uint64_t lhs       = gateBase + VP * ChunkUnits / 4;
        const uint64_t rhs       = upBase + VP * ChunkUnits / 4;
        constexpr uint64_t shape = cmd::linearLayout(ChunkUnits / 4);
        VectorCmd::binary<VP>(VectorCmd::Mul, rhs, lhs, lhs, shape, shape);
        // Match the saturating FP16 product before the Down input conversion.
        VectorCmd::saturate<VP>(lhs, shape, tiiny::signals::kVectorReduceBase + VP);
    }
};
} // namespace tiiny::tile
