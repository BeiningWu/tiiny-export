#include <tiiny/tile.h>
#include "gdr_block_config_gen.h"
#include "gdr_step.h"

namespace {
using namespace tiiny;
using namespace tiiny::cmd;
using Slots = Config::PortSlots;

constexpr unsigned TILES      = TIINY_NCORE * 4;
constexpr unsigned HEAD_COUNT = HEADS * TILES;
constexpr unsigned CONV_BYTES = Config::HistoryBytes;
constexpr unsigned HALF_ROW   = TILE_ROW_BYTES / 2;
constexpr unsigned LOAD       = signals::kPipelineLoadBase;
constexpr unsigned STORE      = signals::kPipelineStoreBase;
static_assert(PAIRED && (STEPS != 1 || Config::Inplace));
static_assert(LOAD + 6 < signals::kNlActivateDone);
static_assert(SCALE_BYTES == HEAD_COUNT * 2);

using Qk     = LocalDma<{.rows = STEPS, .row_bytes = HALF_ROW, .pitch_bytes = HEAD_COUNT / GROUP * ROW_BYTES},
                        {.rows = STEPS, .row_bytes = HALF_ROW, .pitch_bytes = TILE_ROW_BYTES}>;
using Tokens = LocalDma<{.rows = STEPS, .row_bytes = TILE_ROW_BYTES, .pitch_bytes = HEAD_COUNT * ROW_BYTES}>;
using Scales = LinearDma<STEPS * SCALE_BYTES>;
using State  = LinearDma<HEADS * STATE_BYTES>;
using Conv   = LinearDma<CONV_BYTES>;

template<typename T>
TK_DEVICE void prepare_inputs(Context &ctx, unsigned first) {
    const auto *ports = ctx.variableMemSpaces;
    const unsigned qk = first / GROUP * ROW_BYTES;
    nl::loadTable(ctx);
    LoadCmd<Scales>::issue(ctx, ports[Slots::Gate], GATE / 16, LOAD);
    LoadCmd<Scales>::issue(ctx, ports[Slots::Beta], BETA / 16, LOAD + 1);
    LoadCmd<Qk>::issue(ctx, ports[Slots::Query] + qk, QUERY / 16, LOAD + 2);
    LoadCmd<Qk>::issue(ctx, ports[Slots::Key] + qk, KEY / 16, LOAD + 3);
    LoadCmd<Tokens>::issue(ctx, ports[Slots::Value] + first * ROW_BYTES, VALUE / 16, LOAD + 4);
    if constexpr (T::Inplace) {
        static_assert(STEPS * TILE_ROW_BYTES <= T::Sm::history && T::Sm::history + CONV_BYTES <= VALUE);
        LoadCmd<Conv>::issue(ctx, ports[T::PortSlots::NextHistory] + first / HEADS * CONV_BYTES, T::Sm::history / 16, LOAD + 6);
    }
    LoadCmd<State>::issue(ctx, ports[Slots::State] + first * STATE_BYTES, STATE / 16, LOAD + 5);
    sync::wait(signals::kNlTableDone);
    sync::wait(LOAD);
    nl::applyInPlace(GATE / 16, STEPS, signals::kNlActivateDone);
    sync::wait(LOAD + 1);
    sync::wait(signals::kNlActivateDone);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

template<typename T>
TK_DEVICE_INLINE void commit_history(Context &ctx, unsigned first) {
    if constexpr (T::Inplace) {
        const auto *ports = ctx.variableMemSpaces;
        sync::wait(LOAD + 6);
        const auto dst = ports[T::PortSlots::History] + first / HEADS * CONV_BYTES;
        StoreCmd<Conv>::issue(ctx, T::Sm::history / 16, dst, signals::kStoreDone);
    }
}

template<typename T>
consteval unsigned state_destination() {
    if constexpr (T::Inplace) {
        return T::PortSlots::State;
    } else {
        return T::PortSlots::NextState;
    }
}
} // namespace

TK_KERNEL() {
    static_assert(TIINY_NCORE == 2);
    static_assert(map_inputs == (Config::Inplace ? 8 : 6) && map_outputs == (Config::Inplace ? 1 : 2));
    if (ctx.hartId % 4 != 0) {
        return;
    }
    const unsigned first = (ctx.coreId * 4 + ctx.tileId) * HEADS;
    prepare_inputs<Config>(ctx, first);
    uint16_t decay[STEPS][HEADS], beta[STEPS][HEADS];
    for (unsigned t = 0; t < STEPS; ++t) {
        const auto scales  = vec::read(GATE + t * SCALE_BYTES);
        const auto weights = vec::read(BETA + t * SCALE_BYTES);
        for (unsigned i = 0; i < HEADS; ++i) {
            decay[t][i] = vec::lane_bits(scales, first + i);
            beta[t][i]  = vec::lane_bits(weights, first + i);
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
    const auto *ports = ctx.variableMemSpaces;
    commit_history<Config>(ctx, first);
    sync::waitAll<LOAD + 2, 4>();
    for (unsigned t = 0; t < STEPS; ++t) {
        expand_columns(QUERY + t * TILE_ROW_BYTES, QUERY_COL);
        issue_heads<0, 1, 2, 3>(decay[t], beta[t], t);
        // All four pipes have finished reading the columns and updating NEXT.
        // The next token can now reuse these columns and consume NEXT in place.
        sync::waitAll<signals::kVectorReduceBase, HEADS>();
    }
    // A tile owns its four states for the full block. LOAD+5 and the last
    // four VP waits precede overwriting precisely those input bytes.
    constexpr unsigned STATE_PORT = state_destination<Config>();
    StoreCmd<State>::issue(ctx, NEXT / 16, ports[STATE_PORT] + first * STATE_BYTES, STORE);
    StoreCmd<Tokens>::issue(ctx, CORE / 16, ports[Slots::Readout] + first * ROW_BYTES, STORE + 1);
    if constexpr (Config::Inplace) {
        sync::wait(signals::kStoreDone);
    }
    sync::waitAll<STORE, 2>();
    device::barrier::rvWaitForSyncCmdDone(ctx);
}
