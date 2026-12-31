#include <tiiny/kernel.h>
#include "generic_expert_config_gen.h"
#include "w4_project.h"

namespace tiiny::moe::generic {
inline namespace TIINY_ENTRY {

using Config = gen::Config;
using G      = W4Geom<Config>;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;

constexpr unsigned ROWS = Config::Rows;
constexpr unsigned ID   = Config::ExpertId;
static_assert(ROWS >= 1 && ROWS <= G::CAPACITY && ID < G::EXPERTS);

template<unsigned Channels>
struct Shard {
    static constexpr unsigned PITCH    = Channels * sizeof(uint16_t);
    static constexpr unsigned FRAGMENT = PITCH / G::TILES;
    static constexpr unsigned CHUNKS   = ROWS * (G::HIDDEN / Channels);
    using Transfer                     = cmd::LocalDma<{.rows = CHUNKS, .row_bytes = FRAGMENT, .pitch_bytes = PITCH}>;
    static_assert(CHUNKS * FRAGMENT == ROWS * G::OUTPUT_BYTES);
};

TK_DEVICE inline void load_and_pack_input(Context &ctx) {
    using Input             = Shard<256>;
    constexpr unsigned RAW  = Sm::raw / G::SM_WORD;
    constexpr unsigned PACK = Sm::input / G::SM_WORD;
    const uint64_t src      = ctx.variableMemSpaces[Slots::Hidden] + ctx.tileId * Input::FRAGMENT;
    cmd::LoadCmd<Input::Transfer>::issue(ctx, src, RAW, signals::kInputLoadDone);
    wait(signals::kInputLoadDone);

    using VP                = cmd::VectorCmd;
    constexpr auto DONE     = Signals::PACK_DONE;
    constexpr unsigned BITS = cmd::channel_bits_for_width(G::CAPACITY);
    const uint64_t out_layout =
        cmd::VectorLayout<1, 1, G::INPUT_WORDS, G::INPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::with_width(ROWS);
    const uint64_t in_layout =
        cmd::VectorLayout<1, 1, G::OUTPUT_WORDS, G::OUTPUT_WORDS, 0, cmd::Consecutive::Channels, BITS>::with_width(ROWS);
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(RAW, PACK) | VP::Sync | DONE, out_layout, in_layout,
                          VP::buffers(RAW, PACK));
    wait(DONE);
    device::barrier::rvWaitForSyncCmdDone(ctx);
}

TK_DEVICE inline void store_result(Context &ctx) {
    transfer_128c<Config, true>(ctx, Sm::output / G::SM_WORD, ctx.variableMemSpaces[Slots::Output],
                                tiiny::signals::kStoreDone);
    device::barrier::rvWaitForAllCmd(ctx);
}

} // namespace TIINY_ENTRY
} // namespace tiiny::moe::generic

TK_KERNEL() {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    if (ctx.compatVersion < 2) {
        ctx.unsupported("Generic W4 expert requires XH2 ECO2 or later");
        return;
    }
    using namespace tiiny::moe::generic;
    const auto *ports = ctx.variableMemSpaces;
    const ExpertWeights weights{
        gate_projection<Config>(ports[Slots::Gate], ID, ctx.tileId),
        gate_projection<Config>(ports[Slots::Up], ID, ctx.tileId),
        down_projection<Config>(ports[Slots::Down], ID, ctx.tileId),
    };
    tiiny::nl::loadTable(ctx);
    wait(tiiny::signals::kNlTableDone);
    load_and_pack_input(ctx);
    zero_weight_arena<Config>(ctx);
    compute_expert<Config>(ctx, weights, ROWS, Sm::input / G::SM_WORD, Sm::output / G::SM_WORD);
    store_result(ctx);
}
