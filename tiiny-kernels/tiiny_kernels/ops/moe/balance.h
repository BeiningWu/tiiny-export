#pragma once
#include "routing_layout.h"

namespace tiiny::moe::routed {
// A contiguous cut preserves expert ID order within each partial sum.
// Moving the cut changes only the grouping of the final FP16 additions.
struct ExpertBalance {
    static constexpr unsigned SMALL       = 8;
    static constexpr unsigned EXPERTS     = PrefillLayout::W4::EXPERTS;
    static constexpr unsigned QUARTER     = EXPERTS / PrefillLayout::RVS;
    static constexpr unsigned TABLE_BYTES = EXPERTS * sizeof(uint16_t);
    static constexpr unsigned PROB_BYTES  = PrefillLayout::CORES * PrefillLayout::PROB_BYTES;
    static_assert(QUARTER == 64 && QUARTER * PrefillLayout::RVS == EXPERTS);
    static_assert(PROB_BYTES == PrefillLayout::STRIPE * TABLE_BYTES);

    // T256 W4 ASIC measurements in units of one extra row. Charge the fixed
    // transfer cost only for active experts, plus a small Split-K premium.
    static constexpr unsigned work(unsigned rows) {
        constexpr unsigned SETUP = 213, SPLIT = 22;
        return rows ? SETUP + rows + SPLIT * (rows > SMALL) : 0;
    }

    // Pick the prefix closest to half the total work. On equal imbalance,
    // leave the boundary expert on core 1. Empty IDs contribute no work.
    static constexpr unsigned cut(const uint16_t (&counts)[EXPERTS]) {
        unsigned total = 0;
        for (unsigned n : counts) {
            total += work(n);
        }
        unsigned prefix = 0;
        for (unsigned id = 0; id < EXPERTS; ++id) {
            const unsigned step = work(counts[id]);
            if (2 * prefix + step >= total) {
                return id;
            }
            prefix += step;
        }
        return EXPERTS;
    }
};
} // namespace tiiny::moe::routed
