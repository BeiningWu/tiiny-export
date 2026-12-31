#include "../tiled/block_slots.h"
#include <tiiny/xh2/isa/nonlinear_cmd.h>

// Online softmax for one 384 x 1024 window. SM addresses are in 16-byte units.
namespace online_softmax {
using tiiny::attention::BlockSlots;
using tiiny::sync::wait;
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;
constexpr uint64_t Rows      = VectorLayout<1, 1, 48>::bits;
constexpr uint64_t Stripe    = VectorLayout<3, 1024, 4, 4, 4096>::bits;
constexpr uint64_t Broadcast = VectorLayout<3, 1024, 4, 0, 4>::bits;
constexpr uint64_t FP16 = VectorCmd::FP16, Compare = VectorCmd::Compare, Select = VectorCmd::Select;
constexpr uint64_t Add = VectorCmd::Add, Sub = VectorCmd::Sub, Mul = VectorCmd::Mul;
constexpr uint64_t Scratch = 0x2de00, Scale = 0x2e400, Sum = 0x2ea00, PreviousWeight = 0x2d800;

TK_DEVICE_INLINE uint64_t addresses(uint64_t src, uint64_t dst) {
    return VectorCmd::addresses(src, dst);
}

TK_DEVICE_INLINE uint64_t buffers(uint64_t src, uint64_t dst) {
    return VectorCmd::buffers(src, dst);
}

TK_DEVICE_INLINE void exp_scale() {
    using tiiny::cmd::SmWord;
    constexpr auto packet = tiiny::cmd::NonlinearCmd<>::encode(SmWord{Scratch}, SmWord{Scale}, 12, 210);
    tiiny::nl::lookup(packet.buffers, packet.control, packet.mode, packet.shape);
}

template<unsigned VP, bool Matrix = false>
TK_DEVICE_INLINE void binary(uint64_t op, uint64_t left, uint64_t right, uint64_t dst,
                             uint64_t mode = FP16, uint64_t done = 0) {
    constexpr uint64_t shape = Matrix ? Stripe : Rows;
    VectorCmd::binary<VP>(op, left, right, dst, shape, Matrix ? Broadcast : Rows, mode, done);
}

template<unsigned VP, bool Matrix = false>
TK_DEVICE_INLINE void saturate(uint64_t addr, uint64_t signal) {
    constexpr uint64_t shape = Matrix ? Stripe : Rows;
    VectorCmd::saturate<VP>(addr, shape, signal);
}

// The producer owns the signal only when its in-place saturation pass is bypassed.
template<unsigned VP, bool Normalize>
TK_DEVICE_INLINE void calculate(Context &ctx, uint64_t rows) {
    constexpr unsigned bit    = Normalize ? 2 : 1;
    constexpr uint64_t dst    = VP * (96 * 1024 * 2 / 16);
    constexpr uint64_t src    = dst + (Normalize ? 384 * 1024 * 2 / 16 : 0);
    constexpr uint64_t signal = (Normalize ? 219 : 210) + VP;
    if (ctx.variableMemSpaces[BlockSlots::SoftmaxMode] & bit) {
        binary<VP, true>(Normalize ? Mul : Sub, src, rows + VP * 12, dst, FP16, VectorCmd::Sync | signal);
    } else {
        binary<VP, true>(Normalize ? Mul : Sub, src, rows + VP * 12, dst);
    }
}

template<unsigned VP, bool Normalize>
TK_DEVICE_INLINE void convert(Context &ctx) {
    if (!(ctx.variableMemSpaces[BlockSlots::SoftmaxMode] & (Normalize ? 2 : 1))) {
        saturate<VP, true>(VP * (96 * 1024 * 2 / 16), (Normalize ? 219 : 210) + VP);
    }
}

template<bool Normalize>
TK_DEVICE_INLINE void matrix(Context &ctx, uint64_t rows) {
    calculate<0, Normalize>(ctx, rows);
    calculate<1, Normalize>(ctx, rows);
    calculate<2, Normalize>(ctx, rows);
    calculate<3, Normalize>(ctx, rows);
    convert<0, Normalize>(ctx);
    convert<1, Normalize>(ctx);
    convert<2, Normalize>(ctx);
    convert<3, Normalize>(ctx);
    constexpr unsigned first = Normalize ? 219 : 210;
    wait(first);
    wait(first + 1);
    wait(first + 2);
    wait(first + 3);
}

template<bool Pong>
struct Window {
    static constexpr uint64_t OldMax = Pong ? q384_layout::StateBase + 0xc00 : q384_layout::StateBase;
    static constexpr uint64_t NewMax = Pong ? q384_layout::StateBase : q384_layout::StateBase + 0xc00;
    static constexpr uint64_t OldSum = OldMax + 0x600, NewSum = NewMax + 0x600;

    static TK_DEVICE_INLINE void updateMax() {
        // Preserve the comparison and selection arithmetic of the original row update.
        binary<0>(VectorCmd::CompareMax, Scratch, OldMax, Sum, Compare);
        binary<0>(VectorCmd::MaskSub, Scratch, OldMax, NewMax, Select);
        binary<0>(VectorCmd::MaskMul, NewMax, Sum, NewMax, Select);
        binary<0>(VectorCmd::MaskAdd, NewMax, OldMax, NewMax, Select, VectorCmd::Sync | 210);
        wait(210);
        binary<0>(Sub, OldMax, NewMax, Scratch);
        saturate<0>(Scratch, 210);
        wait(210);
    }

    static TK_DEVICE_INLINE void shift(Context &ctx) {
        wait(210); // Exponential LUT loaded.
        exp_scale();
        wait(210);
        binary<0>(Mul, OldSum, Scale, Scratch);
        saturate<0>(Scratch, 210);
        wait(210);
        matrix<false>(ctx, NewMax);
    }

    static TK_DEVICE_INLINE void updateSum() {
        wait(211);
        wait(212);
        wait(213);
        wait(214);
        binary<0>(Add, Sum, Scratch, NewSum);
        saturate<0>(NewSum, 215);
        wait(215);
    }

    static TK_DEVICE_INLINE void normalize(Context &ctx) {
        tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(NewSum, Scratch),
                                     Rows, Rows, buffers(NewSum, Scratch));
        saturate<0>(Scratch, 216);
        wait(216);
        binary<0>(Mul, OldSum, Scratch, PreviousWeight);
        saturate<0>(PreviousWeight, 217);
        wait(217);
        binary<0>(Mul, PreviousWeight, Scale, PreviousWeight);
        saturate<0>(PreviousWeight, 218);
        wait(218);
        matrix<true>(ctx, Scratch);
    }
};

} // namespace online_softmax
