#pragma once
#include <tiiny/kernel.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/local_dma.h>

namespace tiiny::qsa_history {
constexpr unsigned ROWS            = TK_INDEX_ROWS;
constexpr unsigned WIDTH           = 128;
constexpr unsigned ROW_BYTES       = WIDTH * sizeof(float16_t);
constexpr unsigned GROUP           = 4;
constexpr unsigned HEADS           = 4;
constexpr unsigned TILES           = 8;
constexpr unsigned WORD            = 16;
constexpr unsigned GROUPS_PER_TILE = ROWS == 256 ? ROWS / GROUP / TILES : 1;
static_assert((ROWS == 1 || ROWS == 2 || ROWS == 4 || ROWS == 8 || ROWS == 256) && TIINY_NCORE == 2);

HDPL_KEYWORD_DEVICE inline bool supported(Context &ctx, uint64_t old) {
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2 || old > 8192 - ROWS || old % ROWS) {
        ctx.unsupported("QSA history requires two ECO2 cores and an aligned prefix");
        return false;
    }
    return true;
}
} // namespace tiiny::qsa_history
