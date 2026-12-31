#pragma once
#include <tiiny/xh2/isa/sm_dma.h>

namespace tiiny::attention {
// One WB macro stores three 96-row G32E8 stripes followed by the bias plane.
// SM staging splits each four-word row into two two-word columns.
struct WeightTransfer {
    static constexpr uint64_t ZERO       = 0x18000;
    static constexpr unsigned SLOT_WORDS = 96 * 4;
    static_assert(3 * SLOT_WORDS == cmd::WbLayout::BIAS.value);

    static constexpr uint64_t rows(unsigned count) {
        using Layout = cmd::Layout<{
            .h            = 1,
            .w            = 1,
            .c            = 4,
            .first        = 4,
            .axis         = cmd::Consecutive::Channels,
            .channel_bits = 12,
        }>;
        return Layout::with_width<192>(count);
    }

    static constexpr uint64_t staged(unsigned count, unsigned pitch = SLOT_WORDS) {
        tiiny::ct_assert(count <= 192 && pitch >= 2 * count);
        return cmd::tensor_layout(cmd::tensor_shape(count, 2, 2, 12, 8),
                                  cmd::tensor_strides(pitch, 2, cmd::Consecutive::Channels));
    }

    static constexpr uint64_t stage_control(uint64_t src, uint64_t dst, unsigned signal) {
        using Dma = cmd::SmDmaCmd;
        return Dma::addresses(cmd::SmWord{src}, cmd::SmWord{dst}) | Dma::C16x16 | Dma::Local |
               cmd::SyncCmd::Indicator::pack(signal);
    }

    // Request sender-side SMS as well as SMD if the multicast excludes the issuing tile.
    static constexpr uint64_t control(uint64_t src, unsigned slot, unsigned signal, bool local = false) {
        tiiny::ct_assert(slot < 3);
        const cmd::WbWord dst{slot * SLOT_WORDS};
        return cmd::WeightBufferCmd::control(cmd::SmWord{src}, dst, signal, cmd::WeightFormat::HMFP8, local);
    }
};
} // namespace tiiny::attention
