#pragma once
#include "expert_layout.h"
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::moe {
// One shard per core. The four RVs of each tile share the same local SM.
struct RoutingLayout {
    using W4                                   = expert::W4Layout;
    static constexpr unsigned CORES            = 2;
    static constexpr unsigned RVS              = 4;
    static constexpr unsigned TOP_K            = 8;
    static constexpr unsigned EXPERTS_PER_CORE = W4::EXPERTS / CORES;
    static constexpr unsigned INPUT_BYTES      = W4::PACKED_ROW_BYTES;
    static constexpr unsigned OUTPUT_BYTES     = W4::OUTPUT_ROW_BYTES;
    static constexpr unsigned ROW_LANES        = INPUT_BYTES / sizeof(uint16_t);
    static_assert(INPUT_BYTES == ROW_LANES * sizeof(uint16_t) && ROW_LANES <= 256);
    static_assert(CORES == 2 && RVS == 4 && W4::TILES == 4 && EXPERTS_PER_CORE == 128);
};

// A T256 workspace reserves one FP16 stripe per core. Reduction uses
// only the first stripe, so the other one can carry rows across windows.
struct PrefillLayout : RoutingLayout {
    static constexpr unsigned STRIPE            = 256;
    static constexpr unsigned PACKED_TILE_BYTES = STRIPE * INPUT_BYTES;
    static constexpr unsigned OUTPUT_TILE_BYTES = STRIPE * OUTPUT_BYTES;
    static constexpr unsigned REDUCED_BYTES     = W4::TILES * OUTPUT_TILE_BYTES;
    static constexpr unsigned PACKED_OFFSET     = CORES * REDUCED_BYTES;
    static constexpr unsigned PROB_OFFSET       = PACKED_OFFSET + W4::TILES * PACKED_TILE_BYTES;
    static constexpr unsigned PROB_BYTES        = EXPERTS_PER_CORE * STRIPE * sizeof(uint16_t);
    // One FP16 shared-expert gate per token survives until the last post stage.
    static constexpr unsigned SHARED_GATE_OFFSET = PROB_OFFSET + CORES * PROB_BYTES;
    static constexpr unsigned WORKSPACE          = SHARED_GATE_OFFSET + STRIPE * sizeof(uint16_t);
    static_assert((INPUT_BYTES | OUTPUT_BYTES | PROB_BYTES) % W4::GM_LINE_BYTES == 0);
};
} // namespace tiiny::moe
