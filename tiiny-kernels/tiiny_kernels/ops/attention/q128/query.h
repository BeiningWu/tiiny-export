#include <tiiny/xh2/isa/target.h>

// The first KV block packs Q once and initializes the running maximum, sum and output.
namespace first_block {
using namespace online_softmax;
constexpr int64_t Key  = tiled::Sm::FirstKey / 16;
constexpr uint64_t Max = q384_layout::StateBase, Total = Max + 0x600;

TK_DEVICE_INLINE void loadKey(Context &ctx, int64_t head) {
    attention_input::first_key<Key>(ctx, head, 210);
}

template<unsigned Half>
TK_DEVICE_INLINE void packQuery() {
    attention_input::pack_query<128, Half, q384_layout::QueryBase>();
}

template<unsigned Tile, unsigned Index>
TK_DEVICE_INLINE void lastStripe(Context &ctx) {
    constexpr unsigned bank = Index % 2;
    qk::transfer<Tile, bank>(ctx, Key + qk::Stripe * Index);
    if constexpr (Index < 15) {
        wait(7);
        product::queryKey<bank>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase + 0x300, 0xf000 + (Index - 12) * 8);
    }
}

} // namespace first_block

namespace q128 {
using tiiny::sync::wait;

TK_DEVICE_INLINE void alignCore(Context &ctx) {
    device::barrier::alignCmdInThisCore(ctx, device::optional<uint8_t>{});
}

template<unsigned Tile, unsigned Index>
TK_DEVICE_INLINE void lastStripe(Context &ctx) {
    constexpr unsigned bank = Index % 2;
    qk::transfer<Tile, bank>(ctx, qk::KeyBase + qk::Stripe * Index);
    wait(7);
    product::queryKey<bank>(tiiny::cmd::Target::from(ctx).auto_map(false), q384_layout::QueryBase + 0x300, 0xf000 + (Index - 12) * 8);
}

template<unsigned Tile>
TK_DEVICE_INLINE void startGather(Context &ctx) {
    product::transposeValue<Tile, Tile % 2, true>();
    product::transposeValue<Tile, 1 - Tile % 2, true>();
    if constexpr (Tile == 0) {
        attention_input::mask(ctx);
    }
    tile_sync::Exchange<{.tile = Tile, .first = 210, .receivers = 2}>::run(ctx);
    if constexpr (Tile < 2) {
        product::gatherValue(ctx, 0x18000, 0x28000);
        wait(218);
        product::gatherValue(ctx, 0x18400, 0x28100);
    }
}

template<unsigned Tile>
TK_DEVICE_INLINE void finishScores(Context &ctx) {
    lastStripe<Tile, 13>(ctx);
    lastStripe<Tile, 14>(ctx);
    lastStripe<Tile, 15>(ctx);
    wait(7);
    alignCore(ctx);
    startGather<Tile>(ctx);
}

} // namespace q128
