#include <tiiny/xh2/isa/target.h>

// The first KV block packs Q once and initializes the running maximum, sum and output.
namespace first_block {
using tiiny::attention::BlockSlots;
using namespace online_softmax;
constexpr int64_t Key  = q384_layout::Paired ? qk::KeyBase : tiled::Sm::FirstKey / 16;
constexpr uint64_t Max = q384_layout::StateBase, Total = q384_layout::StateBase + 0x600;

TK_DEVICE_INLINE void loadKey(Context &ctx, int64_t head, unsigned signal = 210) {
    attention_input::first_key<Key>(ctx, head, signal);
}

template<unsigned Half>
TK_DEVICE_INLINE void packQuery() {
    attention_input::pack_query<384, Half, q384_layout::QueryBase>();
}

template<unsigned Tile, unsigned Index>
TK_DEVICE_INLINE void lastStripe(Context &ctx) {
    constexpr unsigned bank = Index % 2;
    qk::transfer<Tile, bank>(ctx, Key + qk::Stripe * Index);
    if constexpr (Index < 15) {
        wait(7);
        product::queryKey<bank>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase + 0x900, 0x15000 + (Index - 12) * 8);
    }
}

using boundary::finishGather;

template<unsigned Tile, bool Stream, unsigned... Head>
TK_DEVICE_INLINE void finishMask(Context &ctx) {
    static_assert(!Stream);
    const bool masked = !ctx.variableMemSpaces[BlockSlots::ZeroMask];
    if constexpr (!q384_layout::Second) {
        product::transposeValue<Tile, Tile % 2, true>();
        product::transposeValue<Tile, 1 - Tile % 2, true>();
    }
    if constexpr (Tile == 0) {
        if (masked) {
            attention_input::mask(ctx);
        }
    }
    if constexpr (!q384_layout::Second) {
        tile_sync::Exchange<{.tile = Tile, .first = 210, .receivers = 2}>::run(ctx);
        if constexpr (Tile < 2) {
            product::gatherValue(ctx, 0x18000, 0x28000);
            wait(218);
            product::gatherValue(ctx, 0x18400, 0x28100);
        }
    }
    if (masked) {
        wait(226);
        boundary::mask<Head...>();
    }
    if constexpr (!q384_layout::Second && Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18800, 0x28200);
    }
    if (masked) {
        (score_mask::Stripe<Head>::template convert<227>(), ...);
    }
    if constexpr (!q384_layout::Second && Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18c00, 0x28300);
    }
    if (masked) {
        (wait(227 + Head), ...);
        boundary::mask<Head...>();
    }
    (score_mask::Stripe<Head>::template convert<231>(), ...);
}

template<unsigned VP, bool Last>
TK_DEVICE_INLINE void maxRows(int64_t group) {
    const uint64_t src = group * 4096 + VP * 12288;
    const uint64_t dst = group * 4 + Max + VP * 12;
    uint64_t control   = VectorCmd::Input | (Last ? VectorCmd::Sync | (210 + VP) : 0);
    control |= VectorCmd::addresses(src, dst);
    const uint64_t buffer = VectorCmd::buffers(src, dst);
    tiiny::vector::issueSplit<VP>(VectorCmd::Maximum, control, VectorLayout<1, 1024, 4, 4>::bits, buffer, 0);
}

template<bool Last, unsigned... VP>
TK_DEVICE_INLINE void maxima(int64_t group) {
    (maxRows<VP, Last>(group), ...);
    if constexpr (Last) {
        (wait(210 + VP), ...);
    }
}

template<unsigned Tile>
TK_DEVICE_INLINE void multiply(Context &ctx) {
    q384::multiply<Tile, false, 0, false>(ctx);
    q384::multiply<Tile, false, 1, false>(ctx);
    q384::multiply<Tile, false, 2, false>(ctx);
    q384::multiply<Tile, false, 3, false>(ctx);
}

TK_DEVICE_INLINE void finish(Context &ctx) {
    wait(7);
    product::probabilityValue<3, false>(ctx);
    wait(7);
}

} // namespace first_block
