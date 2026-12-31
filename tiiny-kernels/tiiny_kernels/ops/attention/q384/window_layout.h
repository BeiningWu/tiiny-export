#pragma once
#include "../tiled/output_layout.h"

// Tile-local SM in 16-byte units. QK and PV scratch is shared between windows.
enum class QueryRole { solo,
                       left,
                       right };

template<QueryRole Role>
struct QueryLayout {
    using Sm                             = tiled::WindowConfig::Sm;
    static constexpr bool Paired         = Role != QueryRole::solo;
    static constexpr bool Second         = Role == QueryRole::right;
    static constexpr bool PrefetchK      = Role != QueryRole::left;
    static constexpr uint64_t QueryBase  = (Second ? Sm::SecondQuery : Sm::FirstQuery) / 16;
    static constexpr uint64_t ResultBase = Second ? tiled_output::Second : tiled_output::First;
    static constexpr uint64_t StateBase  = (Second ? Sm::SecondState : Sm::FirstState) / 16;
    static_assert(ResultBase + tiled_output::Size <= QueryBase);
    static_assert(QueryBase + 0xc00 <= (Second ? StateBase : tiled_output::Second));
    static_assert(StateBase + 0x1800 <= 0x40000);
};
