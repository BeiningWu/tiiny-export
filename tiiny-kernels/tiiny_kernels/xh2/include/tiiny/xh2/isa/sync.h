#pragma once
#include <tiiny/xh2/isa/fields.h>

namespace tiiny::cmd {
struct SyncCmd {
    using Indicator = Field<0, 9>;

    // The three completion bits are independent of the indicator number.
    // DMS returns completion to the sender of a single remote transfer.
    static constexpr uint64_t SMS = Field<9, 1>::MASK;
    static constexpr uint64_t SMD = Field<10, 1>::MASK;
    static constexpr uint64_t DMS = Field<11, 1>::MASK;
};

struct NotifyCmd {
    using Chip = Field<20, 3>;
    using Tile = Field<23, 2>;
    using Core = Field<25, 2>;
    using Op   = Field<27, 2>;

    static constexpr uint64_t set(unsigned tile, unsigned signal) {
        return Op::pack(1) | Tile::pack(tile) | SyncCmd::Indicator::pack(signal);
    }
};

// Only command-stream scopes. RV alignment (4RV) uses the SDK dispatch fence.
enum class CommandBarrier : uint64_t { FourTiles = 1,
                                       AllCores  = 2 };
} // namespace tiiny::cmd
