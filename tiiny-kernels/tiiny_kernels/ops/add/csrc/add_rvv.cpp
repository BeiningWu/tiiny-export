#include <tiiny/kernel.h>
#include <tiiny/xh2/mem/sm_layout.h>
#include "add_config_gen.h"

namespace {
using Config                = tiiny::add::gen::Config;
using Slots                 = Config::PortSlots;
using Sm                    = Config::Sm;
constexpr size_t TILE_BYTES = Config::TileBytes;
static_assert(Config::Rows > 0 && Config::Width > 0 && Config::Width % 128 == 0);
static_assert(size_t(Config::Rows) * Config::Width * sizeof(float16_t) == TILE_BYTES * 8);
constexpr tiiny::mem::SmRange REGIONS[] = {{Sm::left, TILE_BYTES}, {Sm::right, TILE_BYTES}};
static_assert(TILE_BYTES % 64 == 0 && tiiny::mem::isValidLayout(REGIONS));
} // namespace

// Each tile owns one contiguous range. The schedule synchronizes adjacent stages.
TK_KERNEL() {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const size_t offset     = (ctx.coreId * 4 + ctx.tileId) * TILE_BYTES;
    constexpr unsigned BASE = tiiny::signals::kPipelineLoadBase;
    tiiny::dma::load(ctx, Slots::Left, offset, Sm::left, TILE_BYTES, BASE);
    tiiny::dma::load(ctx, Slots::Right, offset, Sm::right, TILE_BYTES, BASE + 1);
    tiiny::sync::waitAll<BASE, 2>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
    for (size_t address = 0; address < TILE_BYTES; address += 64) {
        const auto left  = tiiny::vec::read(Sm::left + address);
        const auto right = tiiny::vec::read(Sm::right + address);
        tiiny::vec::write(Sm::left + address, tiiny::vec::add(left, right));
    }
    tiiny::dma::store_blocking(ctx, Slots::Output, offset, Sm::left, TILE_BYTES, tiiny::signals::kStoreDone);
}
