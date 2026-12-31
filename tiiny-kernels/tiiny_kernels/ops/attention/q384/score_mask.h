#include "../tiled/block_slots.h"

// Four 384 x 256 FP16 score heads share a broadcast mask at SM offset zero.
namespace score_mask {
using tiiny::attention::BlockSlots;
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;
constexpr uint64_t Shape = VectorLayout<1, 384, 32, 32>::bits;

template<unsigned Head>
struct Stripe {
    static_assert(Head < 4);
    static constexpr uint64_t Base      = (786432 + Head * 196608) / 16;
    static constexpr uint64_t MaskShape = VectorLayout<1, 384, 32>::bits;

    template<uint64_t MaskAddr = 0>
    static TK_DEVICE_INLINE void addMask() {
        VectorCmd::binary<Head>(VectorCmd::Add, Base, MaskAddr, Base, Shape, MaskShape);
    }

    static TK_DEVICE_INLINE void add(Context &ctx) {
        if (!ctx.variableMemSpaces[BlockSlots::ZeroMask]) {
            addMask();
        }
    }

    template<unsigned First>
    static TK_DEVICE_INLINE void convert() {
        static_assert(First == 227 || First == 231);
        VectorCmd::saturate<Head>(Base, Shape, First + Head);
    }

    // The compact zero-mask path needs only the final saturation pass.
    static TK_DEVICE_INLINE void first(Context &ctx) {
        if (ctx.variableMemSpaces[BlockSlots::StreamMode] != 3 || !ctx.variableMemSpaces[BlockSlots::ZeroMask]) {
            convert<227>();
        }
    }

    static TK_DEVICE_INLINE void waitFirst(Context &ctx) {
        if (ctx.variableMemSpaces[BlockSlots::StreamMode] != 3 || !ctx.variableMemSpaces[BlockSlots::ZeroMask]) {
            tiiny::sync::wait(227 + Head);
        }
    }
};
} // namespace score_mask
