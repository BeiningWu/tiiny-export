#include "linear_config_gen.h"
#include <tiiny/entry.h>

#include "linear_tile.h"

namespace tiiny::linear {
using Config = gen::Config;
using Kernel = Tile<Config>;
static_assert(TIINY_NCORE == 2 && Config::Rows == 512);
static_assert(Config::PortSlots::Hidden == 0u && Config::PortSlots::Weight == 1u);
} // namespace tiiny::linear

TK_KERNEL() {
    using Tile  = tiiny::linear::Kernel;
    using Slots = tiiny::linear::Config::PortSlots;
    if (ctx.hartId % 4 || !tiiny::feature::packSupported(ctx)) {
        return;
    }
    const uint64_t weights = ctx.variableMemSpaces[Slots::Weight];
    Tile::Input::load<Tile::Shape::Rows>(ctx, ctx.variableMemSpaces[Slots::Hidden]);
    Tile::Projection::initialize(ctx, Tile::Weights::zeros(weights));
    Tile::Projection::project(ctx, Tile::Weights::at(ctx, weights), Tile::Sm::output / 16);
    Tile::store(ctx, ctx.variableMemSpaces[Slots::Output]);
}
