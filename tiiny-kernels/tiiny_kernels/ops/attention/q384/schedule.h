#pragma once

// Deferred-norm steady-state Q384 schedule:
//  - Overlaps Scale lookup with shift<1..3>, and shift || nlExp || pv::transpose<0,1> || vpSum
//  - Skips steady-state nl::loadTable (LUT persists from first_block)
//  - Left PV stages V head-by-head into persistent StagedVBase (no softmax SM contention); right PV reuses it directly
namespace online_softmax {
constexpr uint64_t SingleStripe    = VectorLayout<1, 1024, 4, 4, 0>::bits;
constexpr uint64_t SingleBroadcast = VectorLayout<1, 1024, 4, 0, 0>::bits;

template<unsigned VP>
TK_DEVICE_INLINE void shiftToExpBuf(unsigned s, uint64_t rows, unsigned signal) {
    const uint64_t src = s * 4096ULL;
    const uint64_t dst = 49152ULL + src;
    VectorCmd::binary<VP>(Sub, src, rows + s * 4ULL, dst, SingleStripe, SingleBroadcast, FP16, VectorCmd::Sync | signal);
}

TK_DEVICE_INLINE void nlExpToZero(unsigned start, uint64_t signal) {
    const uint64_t out = start * 4096ULL, in = 49152ULL + out;
    tiiny::nl::apply_grouped(in, out, 1024, signal);
}

template<unsigned VP, bool Last, uint64_t SumDst = 190976ULL>
TK_DEVICE_INLINE void vpSumFromZero(unsigned row) {
    const uint64_t src = row * 4096ULL, dst = SumDst + row * 4ULL;
    uint64_t control = VectorCmd::FP16;
    if constexpr (Last) {
        control |= VectorCmd::Sync | (211 + VP);
    }
    control |= VectorCmd::addresses(src, dst);
    tiiny::vector::issue<VP>(VectorCmd::Sum, control, VectorLayout<1, 1, 4>::bits, VectorLayout<1, 1024, 4, 4>::bits,
                             VectorCmd::buffers(src, dst));
}

template<bool Pong>
TK_DEVICE_INLINE void shiftExpTransposeDeferred(Context &) {
    using W = Window<Pong>;
    exp_scale();
    shiftToExpBuf<1>(1, W::NewMax, 216);
    shiftToExpBuf<2>(2, W::NewMax, 217);
    shiftToExpBuf<3>(3, W::NewMax, 218);
    wait(210);
    binary<0>(Mul, W::OldSum, Scale, Scratch);
    saturate<0>(Scratch, 210);
    wait(210);
    shiftToExpBuf<0>(0, W::NewMax, 215);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, W::NewMax, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, W::NewMax, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, W::NewMax, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, W::NewMax, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, W::NewMax, 227);
    wait(220);
    nlExpToZero(5, 255);
    shiftToExpBuf<1>(9, W::NewMax, 228);
    wait(221);
    nlExpToZero(6, 256);
    shiftToExpBuf<2>(10, W::NewMax, 229);
    wait(222);
    nlExpToZero(7, 257);
    shiftToExpBuf<3>(11, W::NewMax, 230);

    wait(227);
    nlExpToZero(8, 258);
    wait(228);
    nlExpToZero(9, 259);
    wait(229);
    nlExpToZero(10, 260);
    wait(230);
    nlExpToZero(11, 261);

    wait(250);
    wait(251);
    pv::transpose<0>();
    vpSumFromZero<0, false>(0);
    vpSumFromZero<1, false>(1);
    wait(252);
    wait(253);
    pv::transpose<1>();
    vpSumFromZero<2, false>(2);
    vpSumFromZero<3, false>(3);

    wait(254);
    vpSumFromZero<0, false>(4);
    wait(255);
    vpSumFromZero<1, false>(5);
    wait(256);
    vpSumFromZero<2, false>(6);
    wait(257);
    vpSumFromZero<3, false>(7);

    wait(258);
    vpSumFromZero<0, true>(8);
    wait(259);
    vpSumFromZero<1, true>(9);
    wait(260);
    vpSumFromZero<2, true>(10);
    wait(261);
    vpSumFromZero<3, true>(11);
}

TK_DEVICE_INLINE void shiftExpTransposeDeferredFirst() {
    constexpr uint64_t Max   = q384_layout::StateBase;
    constexpr uint64_t Total = q384_layout::StateBase + 0x600;
    shiftToExpBuf<0>(0, Max, 215);
    shiftToExpBuf<1>(1, Max, 216);
    shiftToExpBuf<2>(2, Max, 217);
    shiftToExpBuf<3>(3, Max, 218);

    wait(215);
    nlExpToZero(0, 250);
    shiftToExpBuf<0>(4, Max, 219);
    wait(216);
    nlExpToZero(1, 251);
    shiftToExpBuf<1>(5, Max, 220);
    wait(217);
    nlExpToZero(2, 252);
    shiftToExpBuf<2>(6, Max, 221);
    wait(218);
    nlExpToZero(3, 253);
    shiftToExpBuf<3>(7, Max, 222);

    wait(219);
    nlExpToZero(4, 254);
    shiftToExpBuf<0>(8, Max, 227);
    wait(220);
    nlExpToZero(5, 255);
    shiftToExpBuf<1>(9, Max, 228);
    wait(221);
    nlExpToZero(6, 256);
    shiftToExpBuf<2>(10, Max, 229);
    wait(222);
    nlExpToZero(7, 257);
    shiftToExpBuf<3>(11, Max, 230);

    wait(227);
    nlExpToZero(8, 258);
    wait(228);
    nlExpToZero(9, 259);
    wait(229);
    nlExpToZero(10, 260);
    wait(230);
    nlExpToZero(11, 261);

    wait(250);
    wait(251);
    pv::transpose<0>();
    vpSumFromZero<0, false, Total>(0);
    vpSumFromZero<1, false, Total>(1);
    wait(252);
    wait(253);
    pv::transpose<1>();
    vpSumFromZero<2, false, Total>(2);
    vpSumFromZero<3, false, Total>(3);

    wait(254);
    vpSumFromZero<0, false, Total>(4);
    wait(255);
    vpSumFromZero<1, false, Total>(5);
    wait(256);
    vpSumFromZero<2, false, Total>(6);
    wait(257);
    vpSumFromZero<3, false, Total>(7);

    wait(258);
    vpSumFromZero<0, true, Total>(8);
    wait(259);
    vpSumFromZero<1, true, Total>(9);
    wait(260);
    vpSumFromZero<2, true, Total>(10);
    wait(261);
    vpSumFromZero<3, true, Total>(11);
}

TK_DEVICE_INLINE void invertFirstSum() {
    constexpr uint64_t Total  = q384_layout::StateBase + 0x600;
    constexpr uint64_t InvSum = PreviousWeight + 48ULL;
    wait(211);
    wait(212);
    wait(213);
    wait(214);
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(Total, InvSum), Rows, Rows,
                                 buffers(Total, InvSum));
    saturate<0>(InvSum, 216);
    wait(216);
}

template<bool Pong>
TK_DEVICE_INLINE void normalizeScalarsOnly() {
    using W = Window<Pong>;
    // Write InvSum immediately after PreviousWeight so broadcastVec96 transfers both in one copy.
    constexpr uint64_t InvSum = PreviousWeight + 48ULL;
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(W::NewSum, InvSum),
                                 Rows, Rows, buffers(W::NewSum, InvSum));
    saturate<0>(InvSum, 216);
    wait(216);
    binary<0>(Mul, W::OldSum, InvSum, PreviousWeight);
    saturate<0>(PreviousWeight, 217);
    wait(217);
    binary<0>(Mul, PreviousWeight, Scale, PreviousWeight);
    saturate<0>(PreviousWeight, 218);
    wait(218);
}

} // namespace online_softmax

namespace q384 {
using tiiny::attention::BlockSlots;
enum class Phase { Exchange,
                   Restore,
                   Multiply };

template<bool Stream, bool Wide>
struct Schedule {
    template<Phase P, unsigned Tile, bool Ping = false>
    static TK_DEVICE_INLINE void launch(Context &ctx) {
        if (ctx.hartId % 4 != 0) {
            return;
        }
        if constexpr (P == Phase::Exchange) {
            exchange<Tile, 0>(ctx);
            exchange<Tile, 1>(ctx);
            exchange<Tile, 2>(ctx);
            exchange<Tile, 3>(ctx);
            pv::exchange<4, Tile>(ctx);
            online_softmax::Window<Ping>::updateSum();
            online_softmax::normalizeScalarsOnly<Ping>();
            tile_sync::Exchange<{.tile = Tile, .first = 395}>::run(ctx);
            alignCore(ctx);
            exchange<Tile, 5>(ctx);
        }
        if constexpr (P == Phase::Restore) {
            restorePermTrans<Tile, Wide>(ctx);
        }
        if constexpr (P == Phase::Multiply) {
            multiplyAndFinishPermTrans<Tile, Wide>(ctx);
        }
    }

    template<Phase P, bool Ping = false>
    static TK_DEVICE_INLINE void dispatch(Context &ctx) {
        switch (ctx.tileId) {
        case 0:
            launch<P, 0, Ping>(ctx);
            break;
        case 1:
            launch<P, 1, Ping>(ctx);
            break;
        case 2:
            launch<P, 2, Ping>(ctx);
            break;
        case 3:
            launch<P, 3, Ping>(ctx);
            break;
        }
    }

    template<bool Ping>
    static TK_DEVICE_INLINE void complete(Context &ctx) {
        using Window            = online_softmax::Window<Ping>;
        constexpr unsigned base = Ping ? 33 : 14;
        if (prolog(ctx, base + 2, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            reduce<Stream, 1>(ctx);
            reduce<Stream, 2>(ctx);
            reduce<Stream, 3>(ctx);
            reduce<Stream, 4>(ctx);
            reduce<Stream, 5>(ctx);
            reduce<Stream, 6>(ctx);
            reduce<Stream, 7>(ctx);
            if constexpr (!Stream) {
                if (ctx.variableMemSpaces[BlockSlots::StreamMode]) {
                    splitMax<8, 9, 10, 11>();
                }
            }
            reduce<Stream, 8>(ctx);
            reduce<Stream, 9>(ctx);
            reduce<Stream, 10>(ctx);
            reduce<Stream, 11>(ctx);
            waitMax<Stream, 0>(ctx);
            waitMax<Stream, 1>(ctx);
            waitMax<Stream, 2>(ctx);
            waitMax<Stream, 3>(ctx);
            Window::updateMax();
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 3, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            online_softmax::shiftExpTransposeDeferred<Ping>(ctx);
            alignCore(ctx);
        }
        if constexpr (q384_layout::PrefetchK) {
            if (shouldPrefetchK(ctx) && ctx.tileId == 0 && ctx.hartId % 4 == 0) {
                attention_input::key(ctx, 0, 204);
                attention_input::key(ctx, 1, 205);
                attention_input::key(ctx, 2, 206);
                attention_input::key(ctx, 3, 207);
            }
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 6, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            packFirstTwo();
            alignCore(ctx);
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 7, "cmd_bundle", 0, true, false)) {
            return;
        }
        if (ctx.hartId % 4 == 0) {
            alignCore(ctx);
        }
        dispatch<Phase::Exchange, Ping>(ctx);
        if constexpr (q384_layout::PrefetchK) {
            if (shouldPrefetchK(ctx) && ctx.hartId % 4 == 0) {
                wait(204);
                wait(205);
                wait(206);
                wait(207);
            }
        }
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 8, "cmd_bundle", 0, true, false)) {
            return;
        }
        // Keep tiles synchronized before Restore and after Multiply across multi-block KV loops.
        if (ctx.hartId % 4 == 0) {
            alignCore(ctx);
        }
        dispatch<Phase::Restore>(ctx);
        epilog(ctx, 0, 0, false);

        if (prolog(ctx, base + 9, "cmd_bundle", 0, true, false)) {
            return;
        }
        dispatch<Phase::Multiply>(ctx);
        if (ctx.hartId % 4 == 0) {
            alignCore(ctx);
        }
        epilog(ctx, 0, 0, false);
    }
};

} // namespace q384
