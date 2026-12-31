#include <tiiny/entry.h>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/dma.h>
#include <tiiny/xh2/core/lookup.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/vector512.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include "swiglu_config_gen.h"

namespace tiiny::swiglu {
inline namespace TIINY_ENTRY {
using Config = gen::Config;
using Sm     = Config::Sm;
using Slots  = Config::PortSlots;
using sync::wait;
constexpr unsigned BLOCKS = Config::Blocks, BYTES = Config::StripeBytes;
constexpr uint64_t UNITS     = BYTES / 16;
using Dma                    = cmd::LinearDma<BYTES>;
constexpr unsigned GATE_DONE = signals::kPipelineLoadBase, UP_DONE = GATE_DONE + 2;
constexpr unsigned LOOKUP_DONE = signals::kNlActivateDone, PRODUCT_DONE = signals::kVectorReduceBase;
// These two stores occupy the otherwise idle input and peer indicators.
constexpr unsigned STORE_DONE = signals::kInputLoadDone;
static_assert(BLOCKS % 2 == 0 && BYTES % 256 == 0 && 6 * BYTES <= mem::kSmLimitBytes);

template<unsigned Bank>
struct Stripe {
    static_assert(Bank < 2);
    static constexpr uint64_t GATE    = (Bank ? Sm::pong_gate : Sm::ping_gate) / 16;
    static constexpr uint64_t UP      = (Bank ? Sm::pong_up : Sm::ping_up) / 16;
    static constexpr uint64_t PRODUCT = (Bank ? Sm::pong_product : Sm::ping_product) / 16;
};

template<unsigned Bank>
TK_DEVICE void load(Context &ctx, uint64_t off) {
    using S = Stripe<Bank>;
    cmd::LoadCmd<Dma>::issue(ctx, ctx.variableMemSpaces[Slots::Gate] + off, S::GATE, GATE_DONE + Bank);
    cmd::LoadCmd<Dma>::issue(ctx, ctx.variableMemSpaces[Slots::Up] + off, S::UP, UP_DONE + Bank);
}

template<unsigned VP, typename S>
TK_DEVICE void multiply() {
    using cmd::VectorCmd;
    constexpr uint64_t OFFSET = VP * UNITS / 4;
    constexpr uint64_t SHAPE  = cmd::linearLayout(UNITS / 4);
    VectorCmd::binary<VP>(VectorCmd::Mul, S::UP + OFFSET, S::GATE + OFFSET, S::PRODUCT + OFFSET, SHAPE, SHAPE);
    // A standalone FP16 multiply can still emit infinity on overflow.
    VectorCmd::saturate<VP>(S::PRODUCT + OFFSET, SHAPE, PRODUCT_DONE + VP);
}

template<unsigned Bank>
TK_DEVICE void run(Context &ctx, uint64_t off, bool more, bool reuse) {
    using S = Stripe<Bank>;
    wait(GATE_DONE + Bank);
    nl::applyInPlace(S::GATE, BYTES / 64, LOOKUP_DONE);
    if (more) {
        load<1 - Bank>(ctx, off + BYTES);
    }
    wait(UP_DONE + Bank);
    wait(LOOKUP_DONE);
    // Inputs can be refilled while the previous result is still being stored.
    if (reuse) {
        wait(STORE_DONE + Bank);
    }
    multiply<0, S>();
    multiply<1, S>();
    multiply<2, S>();
    multiply<3, S>();
    sync::waitAll<PRODUCT_DONE, 4>();
    cmd::StoreCmd<Dma>::issue(ctx, S::PRODUCT, ctx.variableMemSpaces[Slots::Output] + off, STORE_DONE + Bank);
}
} // namespace TIINY_ENTRY
} // namespace tiiny::swiglu

TK_KERNEL() {
    if (ctx.hartId % 4 != 0) {
        return;
    }
    using namespace tiiny::swiglu;
    uint64_t off = uint64_t(ctx.coreId * 4 + ctx.tileId) * BYTES * BLOCKS;
    tiiny::nl::loadTable(ctx);
    load<0>(ctx, off);
    wait(tiiny::signals::kNlTableDone);
    for (unsigned i = 0; i < BLOCKS; i += 2) {
        run<0>(ctx, off, true, i > 0);
        run<1>(ctx, off + BYTES, i + 2 < BLOCKS, i > 0);
        off += 2 * BYTES;
    }
    wait(STORE_DONE);
    wait(STORE_DONE + 1);
    device::barrier::rvWaitForAllCmd(ctx);
}
