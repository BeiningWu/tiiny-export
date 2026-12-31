// The last KV block has no K prefetch. Its LUT, row sums and probability packing reuse slots 210..213.
namespace boundary {
using tiiny::attention::BlockSlots;
using namespace online_softmax;

template<unsigned... Head>
TK_DEVICE_INLINE void mask() {
    (score_mask::Stripe<Head>::addMask(), ...);
}

template<unsigned Tile, bool Stream, unsigned... Head>
TK_DEVICE_INLINE void finishMask(Context &ctx) {
    static_assert(!Stream);
    if constexpr (Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18800, 0x28200);
    }
    (score_mask::Stripe<Head>::template convert<227>(), ...);
    if constexpr (Tile < 2) {
        wait(218);
        product::gatherValue(ctx, 0x18c00, 0x28300);
    }
    (wait(227 + Head), ...);
    mask<Head...>();
    (score_mask::Stripe<Head>::template convert<231>(), ...);
}

template<unsigned Tile, bool Stream>
TK_DEVICE_INLINE void finishGather(Context &ctx) {
    static_assert(!Stream);
    wait(231);
    wait(232);
    wait(233);
    wait(234);
    if constexpr (!q384_layout::Second) {
        tile_sync::releaseValue<Tile>(ctx);
    }
    q384::alignCore(ctx);
    score_dma::round<Tile, 0, 12, 210>();
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
}

template<unsigned... I>
TK_DEVICE_INLINE void maxima() {
    (row_max::roundRobin<I>(), ...);
    wait(210);
    wait(211);
    wait(212);
    wait(213);
}

// Boundary blocks always apply the saturating conversion, regardless of interior schedule flags.
template<bool Normalize, unsigned... VP>
TK_DEVICE_INLINE void matrixPass(uint64_t rows) {
    (binary<VP, true>(Normalize ? Mul : Sub, (Normalize ? 0xc000 : 0) + VP * 0x3000, rows + VP * 12, VP * 0x3000), ...);
    (saturate<VP, true>(VP * 0x3000, 210 + VP), ...);
    (wait(210 + VP), ...);
}

template<bool Pong>
TK_DEVICE_INLINE void shift(Context &ctx) {
    using State = Window<!Pong>;
    if (!(ctx.variableMemSpaces[BlockSlots::Flags] & 32ULL)) {
        tiiny::nl::loadTable(ctx);
        wait(210);
    }
    exp_scale();
    wait(210);
    binary<0>(Mul, State::OldSum, Scale, Scratch);
    saturate<0>(Scratch, 210);
    wait(210);
    matrixPass<false, 0, 1, 2, 3>(State::NewMax);
}

TK_DEVICE_INLINE void exponent(Context &ctx) {
    if (!(ctx.variableMemSpaces[BlockSlots::Flags] & 32ULL)) {
        tiiny::nl::loadTable(ctx);
        wait(210);
    }
    tiiny::nl::apply(0, 0xc000, 12288, 210);
    wait(210);
}

template<unsigned VP, bool Last, unsigned Base, unsigned Signal>
TK_DEVICE_INLINE void accumulate(int64_t index) {
    const uint64_t src = index * 4096 + 0xc000 + VP * 12288;
    const uint64_t dst = index * 4 + Base + VP * 12;
    uint64_t control   = FP16 | (Last ? VectorCmd::Sync | (Signal + VP) : 0);
    control |= VectorCmd::addresses(src, dst);
    const uint64_t buffer = VectorCmd::buffers(src, dst);
    tiiny::vector::issueSplit<VP>(VectorCmd::Sum, control, VectorLayout<1, 1, 4>::bits, VectorLayout<1, 1024, 4, 4>::bits, buffer);
}

template<bool Last, unsigned Base, unsigned Signal, unsigned... VP>
TK_DEVICE_INLINE void sumRows(int64_t index) {
    (accumulate<VP, Last, Base, Signal>(index), ...);
    if constexpr (Last) {
        (wait(Signal + VP), ...);
    }
}

template<unsigned Signal, uint64_t Denominator>
TK_DEVICE_INLINE void invertSum() {
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(Denominator, Scratch), Rows, Rows,
                                 buffers(Denominator, Scratch));
    saturate<0>(Scratch, Signal);
    wait(Signal);
}

template<unsigned... VP>
TK_DEVICE_INLINE void normalize() {
    (binary<VP, true>(Mul, 0xc000 + VP * 0x3000, Scratch + VP * 12, VP * 0x3000), ...);
}

template<unsigned Signal, unsigned... VP>
TK_DEVICE_INLINE void convert() {
    (saturate<VP, true>(VP * 0x3000, Signal + VP), ...);
    (wait(Signal + VP), ...);
}

template<bool Pong>
TK_DEVICE_INLINE void reciprocal() {
    constexpr uint64_t next = Window<!Pong>::NewSum;
    binary<0>(Add, Sum, Scratch, next);
    saturate<0>(next, 210);
    wait(210);
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(next, Scratch), Rows, Rows, buffers(next, Scratch));
    saturate<0>(Scratch, 210);
    wait(210);
}

// Two multiplications form (old sum / new sum) * exp(old max - new max).
template<bool Pong>
TK_DEVICE_INLINE void factor(int64_t step) {
    constexpr int64_t previous = Window<!Pong>::OldSum;
    const uint64_t right       = step * 1536 + Scratch;
    const uint64_t left        = step * (PreviousWeight - previous) + previous;
    binary<0>(Mul, left, right, PreviousWeight);
    saturate<0>(PreviousWeight, 210);
    wait(210);
}

} // namespace boundary
