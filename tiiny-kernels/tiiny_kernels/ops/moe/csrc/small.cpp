#include <tiiny/kernel.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include "expert_config_gen.h"
#include "expert_tables.h"
#include "plan.h"

namespace tiiny::moe::expert {
inline namespace TIINY_ENTRY {
using Config            = gen::Config;
using Sm                = Config::Sm;
using Slots             = Config::PortSlots;
using Layout            = CompactLayout<COMPACT_ROWS, false, Config::RoutedBits>;
using Geometry          = Layout::Geometry;
constexpr unsigned ROWS = Config::Rows;
constexpr unsigned ID   = Config::ExpertId;
constexpr bool FULL_K   = Config::FullK;
static_assert(ROWS >= 1 && ROWS <= (FULL_K ? FULL_K_ROWS : COMPACT_ROWS) && ID < Geometry::EXPERTS);
static_assert(matches_expert<Config, Layout>());

// The external FP16 tensor uses 128C. Pack consumes 256C groups and the
// output stays in 128C. Each tile transfers one quarter of each GM group.
template<unsigned Channels>
struct Shard {
    static constexpr unsigned PITCH    = Channels * sizeof(uint16_t);
    static constexpr unsigned FRAGMENT = PITCH / Geometry::TILES;
    static constexpr unsigned CHUNKS   = ROWS * (Geometry::INPUT_CHANNELS / Channels);
    using Transfer                     = cmd::LocalDma<{.rows = CHUNKS, .row_bytes = FRAGMENT, .pitch_bytes = PITCH}>;
    static_assert(CHUNKS * FRAGMENT == ROWS * Geometry::OUTPUT_ROW_BYTES);
};

static_assert(ROWS * Geometry::OUTPUT_WORDS <= Bias);

TK_DEVICE inline void prepare_input(Context &ctx) {
    // No bias input is required for the independent projection.
    const auto zero = vec::splat(0);
    for (unsigned i = 0; i < Geometry::DOWN_BIAS_BYTES; i += 64) {
        vec::write(Sm::w4_bias + i, zero);
    }
    device::barrier::rvWaitForRvvDone(ctx);

    // Gather 64 channels out of every 256. SM zero is free until the first weight fetch.
    using Input            = Shard<256>;
    constexpr unsigned RAW = Sm::raw / SM_WORD, PACKED = Sm::w4_input / SM_WORD;
    const auto src = ctx.variableMemSpaces[Slots::Hidden] + ctx.tileId * Input::FRAGMENT;
    cmd::LoadCmd<Input::Transfer>::issue(ctx, src, RAW, signals::kInputLoadDone);
    wait(signals::kInputLoadDone);
    using VP            = cmd::VectorCmd;
    constexpr auto DONE = signals::kPack256CBase;
    vector::issueSplit<0>(VP::Pack, VP::Packed | VP::addresses(RAW, PACKED) | VP::Sync | DONE,
                          cmd::VectorLayout<1, ROWS, Geometry::INPUT_WORDS, Geometry::INPUT_WORDS>::bits, cmd::VectorLayout<1, ROWS, Geometry::OUTPUT_WORDS, Geometry::OUTPUT_WORDS>::bits,
                          VP::buffers(RAW, PACKED));
    wait(DONE);
}

TK_DEVICE inline void store_result(Context &ctx) {
    // A tile owns 32 channels of each consecutive 128-channel output group.
    using Result   = Shard<128>;
    const auto dst = ctx.variableMemSpaces[Slots::Output] + ctx.tileId * Result::FRAGMENT;
    cmd::StoreCmd<Result::Transfer>::issue(ctx, Sm::w4_output / SM_WORD, dst, signals::kStoreDone);
    wait(signals::kStoreDone);
    device::barrier::rvWaitForAllCmd(ctx);
}
} // namespace TIINY_ENTRY
} // namespace tiiny::moe::expert

TK_KERNEL() {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    // Earlier silicon requires an extra VP command after each FP16-to-BFP conversion.
    if (ctx.compatVersion < 2) {
        ctx.unsupported("Expert vector packing requires XH2 ECO2 or later");
        return;
    }
    using namespace tiiny::moe::expert;
    const auto *ports  = ctx.variableMemSpaces;
    const auto weights = tiiny::moe::routed::weights_for<Config::RoutedBits>(ports + Slots::Gate, ID, ctx.tileId);
    tiiny::nl::loadTable(ctx);
    wait(tiiny::signals::kNlTableDone);
    prepare_input(ctx);
    compute_rows<false, Layout>(ctx, weights, ROWS, FULL_K);
    store_result(ctx);
}
