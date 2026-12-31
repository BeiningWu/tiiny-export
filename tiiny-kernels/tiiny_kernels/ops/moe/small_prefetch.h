#pragma once
#include "large.h"
#include "shared_weights.h"

namespace tiiny::moe::small::prefetch {
using W = expert::W4Layout;
using L = shared::Layout;
using sync::wait;

// The Gate and Up records are contiguous. Transpose their scales in one pass.
// The final fragment includes one unused group per macro in both planes.
struct DualFields {
    using S                             = expert::ExpertSignals;
    using F                             = expert::TileInputFields;
    static constexpr unsigned EXP       = F::BASE + 2 * F::BYTES / expert::SM_WORD;
    static constexpr unsigned SIG       = EXP + 2 * W::EXPONENT_BYTES / expert::SM_WORD;
    static constexpr unsigned UP_OFFSET = F::BYTES / expert::SM_WORD;
    static constexpr unsigned BYTES     = 2 * (F::BYTES + W::EXPONENT_BYTES + W::SIGNIFICAND_BYTES) + W::MACROS * 64;
    static_assert(S::LOAD_EXPONENT + 1 == S::LOAD_SIGNIFICAND);
    static_assert(S::LOAD_SIGNIFICAND + 2 < signals::kIndicatorCount);
    static_assert(F::BASE_BYTES + BYTES <= mem::kSmLimitBytes);

    static TK_DEVICE inline void load(Context &ctx, const expert::Weights &weights) {
        using namespace cmd;
        using LoadExp = LoadCmd<LinearDma<W::EXPONENT_BYTES>>;
        using LoadSig = LoadCmd<LinearDma<W::SIGNIFICAND_BYTES>>;
        LoadExp::issue(ctx, weights.gate.exponent, EXP, S::LOAD_EXPONENT);
        LoadSig::issue(ctx, weights.gate.significand, SIG, S::LOAD_SIGNIFICAND);
        LoadExp::issue(ctx, weights.up.exponent, EXP + W::EXPONENT_BYTES / expert::SM_WORD, S::LOAD_EXPONENT + 2);
        LoadSig::issue(ctx, weights.up.significand, SIG + W::SIGNIFICAND_BYTES / expert::SM_WORD, S::LOAD_SIGNIFICAND + 2);
    }

    static TK_DEVICE inline void prepare(Context &ctx) {
        sync::waitAll<S::LOAD_EXPONENT, 4>();
        F::transpose<false, false, 2 * W::BLOCKS, EXP>(ctx);
        F::transpose<false, true, 2 * W::BLOCKS, SIG>(ctx);
        sync::waitAll<S::EXPONENT_BASE, 2>();
        sync::waitAll<S::SIGNIFICAND_BASE, 2>();
    }
};

// Twelve Full-K blocks share one three-slot ring. The WB bank still follows
// the logical block within each projection, independent of the SM slot.
enum class Projection : unsigned { Gate,
                                   Up,
                                   Down };

template<Projection P, unsigned Input, typename Layout, typename... Lookahead>
TK_DEVICE inline void project(Context &ctx, unsigned rows, uint64_t gm, uint64_t next = 0, bool more = false, Lookahead... prefetch) {
    using namespace cmd;
    constexpr bool DOWN            = P == Projection::Down;
    using Fields                   = std::conditional_t<DOWN, expert::TileDownFields, expert::TileInputFields>;
    constexpr unsigned KERNELS     = DOWN ? 32 : 8;
    constexpr unsigned OUT_WORDS   = (DOWN ? W::OUTPUT_WORDS : W::HIDDEN_ROW_WORDS) / W::BLOCKS;
    constexpr unsigned INPUT_WORDS = DOWN ? W::PRODUCT_WORDS : W::INPUT_WORDS;
    constexpr unsigned OUTPUT      = P == Projection::Gate ? expert::Gate : DOWN ? Layout::OUTPUT
                                                                                 : Layout::UP;
    constexpr TensorOperand INPUT  = {Input, TensorStrides<0, INPUT_WORDS>::bits};
    constexpr uint64_t PITCH       = TensorStrides<0, W::BLOCKS * OUT_WORDS>::bits;
    constexpr unsigned FIRST       = static_cast<unsigned>(P) * W::BLOCKS;
    static_assert(W::SLOTS == 3 && W::BLOCKS == 4);
    const auto shape = expert::expert_shape<DOWN ? 8 : 32, Layout>(rows);
#pragma unroll
    for (unsigned block = 0; block < W::BLOCKS; ++block) {
        const unsigned slot   = (FIRST + block) % W::SLOTS;
        const unsigned target = (slot + 1) % W::SLOTS;
        // After staging two blocks all receivers can release two slots.
        // Gate starts aligned and pack_product already aligned Down.
        if (block == 2 || (!block && P == Projection::Up)) {
            device::barrier::alignCmdInThisCore(ctx);
        }
        if (block + 1 < W::BLOCKS) {
            expert::fetch<DOWN, Layout::ROUTED_BITS>(ctx, gm, block + 1, target);
        } else if constexpr (!DOWN) {
            expert::fetch<P == Projection::Up, Layout::ROUTED_BITS>(ctx, next, 0, target);
        } else if (more) {
            // The preceding alignment released slot 0 on all receivers.
            expert::fetch<false, Layout::ROUTED_BITS>(ctx, next, 0, target);
        }
        expert::stage_at<DOWN>(ctx, block, slot, Fields::records(block) + (P == Projection::Up ? DualFields::UP_OFFSET : 0));
        if (block) {
            wait(signals::kTensorDone);
        }
        const auto op = TensorCmd::encode<KERNELS, TensorInput::C64C, TensorOutput::C32x16, true>(
            shape, INPUT, {OUTPUT + (W::BLOCKS - 1 - block) * OUT_WORDS, PITCH});
        TensorCmd::issue<true>(op.control | TensorCmd::bankBit(block % 2), op.feature, op.layout, op.shape, op.residual, op.buffers);
        expert::advance_expert<Layout, DOWN>(block, prefetch...);
    }
    wait(signals::kTensorDone);
}

template<unsigned Input, typename Layout, typename... Lookahead>
TK_DEVICE inline void compute_ready(Context &ctx, const expert::Weights &weights, unsigned rows, const expert::Weights &next, bool more, Lookahead... prefetch) {
    using Down = expert::TileDownFields;
    static_assert(Layout::WB_ORDER);
    DualFields::prepare(ctx);
    Down::load(ctx, weights.down);
    project<Projection::Gate, Input, Layout>(ctx, rows, weights.gate.mantissa, weights.up.mantissa);
    nl::applyInPlace(expert::Gate, rows * (W::HIDDEN_ROW_BYTES / 64), signals::kNlActivateDone);

    Down::prepare(ctx);
    project<Projection::Up, Input, Layout>(ctx, rows, weights.up.mantissa, weights.down.mantissa);
    wait(signals::kNlActivateDone);
    expert::pack_product<Layout>(ctx, rows);
    if (more) {
        // Up and Gate are no longer using the two input planes.
        DualFields::load(ctx, next);
    }
    project<Projection::Down, Layout::UP, Layout>(ctx, rows, weights.down.mantissa, next.gate.mantissa, more, prefetch...);
}

template<unsigned Input, typename Layout>
TK_DEVICE inline void compute(Context &ctx, const expert::Weights &weights, unsigned rows, bool first, const expert::Weights &next, bool more) {
    if (first) {
        DualFields::load(ctx, weights);
        device::barrier::alignCmdInThisCore(ctx);
        expert::fetch<false, Layout::ROUTED_BITS>(ctx, weights.gate.mantissa, 0, 0);
    } else {
        // Complete the previous expert's Down 2 and 3 on all receivers
        // before the first pair of Gate fetches overwrites slots 1 and 2.
        device::barrier::alignCmdInThisCore(ctx);
    }
    // Keep the decode prologue and its consumer in one function. The
    // independent prefill call site can still use the outlined consumer.
#ifdef __clang__
    [[clang::always_inline]]
#endif
    compute_ready<Input, Layout>(ctx, weights, rows, next, more);
}

// Within a projection consecutive blocks can fill the padded SM slots
// in a single LOAD. Preserve the ninth group gap in each macro's ring.
template<bool Down, bool Paired = false>
struct Mantissas : cmd::LinearDma<(Down && !Paired ? L::BLOCKS : L::STEPS) * L::SLOT_BYTES> {
    static constexpr unsigned COUNT = Down && !Paired ? L::BLOCKS : L::STEPS;
    static constexpr unsigned ROWS  = Down ? W::MACROS : W::MACROS / 2;
    static constexpr unsigned WORDS = L::SLOT_BYTES / L::WORD / ROWS;
    static constexpr uint64_t Sm    = cmd::VectorLayout<COUNT, ROWS, WORDS, expert::Fields / ROWS, expert::Slot>::bits;
    static_assert(WORDS * L::WORD * ROWS == L::SLOT_BYTES);
};

// An early load keeps all three pairs of indicators live across routing.
constexpr unsigned GATE_READY = signals::kPipelineLoadBase;
constexpr unsigned UP_READY   = GATE_READY + 2;
constexpr unsigned DOWN_READY = UP_READY + 2;
static_assert(DOWN_READY + 2 <= signals::kNlActivateDone);

template<unsigned Bits, bool Early, bool Down, bool Paired = false>
TK_DEVICE inline void load_projection(Context &ctx, uint64_t weights, unsigned first, unsigned base, unsigned ready) {
    using namespace cmd;
    using Table              = shared::WeightTable<Bits>;
    constexpr unsigned COUNT = Mantissas<Down, Paired>::COUNT;
    using Fields             = LocalDma<{.row_bytes = COUNT * L::RECORD_BYTES},
                                        {.rows = COUNT, .row_bytes = L::RECORD_BYTES, .pitch_bytes = expert::Slot * L::WORD}>;
    Table::template load<Mantissas<Down, Paired>, COUNT>(ctx, weights, first, base, Early ? ready : signals::kWeightStageBase);
    const uint64_t fields = weights + Table::FIELD_OFFSET + first * L::RECORD_BYTES;
    LoadCmd<Fields>::issue(ctx, fields, base + expert::Fields, Early ? ready + 1 : signals::kParamLoadDone);
    if constexpr (!Early) {
        wait(signals::kParamLoadDone);
        wait(signals::kWeightStageBase);
    }
}

template<bool Paired = false, unsigned Bits = 8, bool Early = false, unsigned Gate = L::GATE_WEIGHTS>
TK_DEVICE inline void load_shared(Context &ctx, const uint64_t *weights) {
    const unsigned first = L::STEPS * (W::TILES * ctx.coreId + ctx.tileId);
    load_projection<Bits, Early, false>(ctx, weights[0], first, Gate, GATE_READY);
    load_projection<Bits, Early, false>(ctx, weights[1], first, L::UP_WEIGHTS, UP_READY);
    if constexpr (Paired) {
        static_assert(2 * L::STEPS == L::BLOCKS);
        load_projection<Bits, Early, true, true>(ctx, weights[2], ctx.tileId * L::BLOCKS + ctx.coreId * L::STEPS, L::DOWN_WEIGHTS, DOWN_READY);
    } else if (!ctx.coreId) {
        load_projection<Bits, Early, true>(ctx, weights[2], ctx.tileId * L::BLOCKS, L::DOWN_WEIGHTS, DOWN_READY);
    }
}

template<bool Paired>
TK_DEVICE inline void wait_down(Context &ctx) {
    if (Paired || !ctx.coreId) {
        sync::waitAll<DOWN_READY, 2>();
    }
}
} // namespace tiiny::moe::small::prefetch
