#pragma once
#include <tiiny/xh2/isa/route.h>

#include "ties.h"

namespace tiiny::qsa_select {
constexpr unsigned CORE_TILES = 4;
constexpr unsigned TILES      = 2 * CORE_TILES;
constexpr unsigned PART       = GROUPS / TILES;

// Scores return to logical core zero, tile zero even when the cores are swapped.
constexpr cmd::PhysicalMask score_root(unsigned core, unsigned core_phy) {
    return cmd::physical_mask(cmd::TileMask{0}, 0, core_phy ^ core);
}

// Only the root issues this load. The first four partitions are on its own core.
TK_ALWAYS_INLINE constexpr cmd::PhysicalMask query_targets(unsigned groups, unsigned root_phy) {
    cmd::PhysicalMask mask{0};
    for (unsigned t = 0; t * PART < groups; ++t) {
        mask.value |= cmd::physical_mask(cmd::TileMask{0}, t % CORE_TILES, root_phy ^ (t / CORE_TILES)).value;
    }
    return mask;
}
} // namespace tiiny::qsa_select
