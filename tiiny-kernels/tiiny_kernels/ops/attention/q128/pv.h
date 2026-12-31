namespace q128 {
constexpr uint64_t Output = q384_layout::ResultBase, HeadSize = 512;
constexpr uint64_t Matrix = VectorLayout<1, 128, 4, 4>::bits;

template<unsigned Tile, bool Restore, unsigned... Index>
TK_DEVICE_INLINE void exchangeState(Context &ctx) {
    (attention_state::exchange<{
         .tile    = Tile,
         .head    = score_dma::Order[Tile][Index],
         .restore = Restore,
         .rows    = 128,
         .base    = Output,
     }>(),
     ...);
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
}

template<unsigned VP>
TK_DEVICE_INLINE void reweight() {
    constexpr uint64_t base   = VP * HeadSize;
    constexpr uint64_t factor = PreviousWeight + 4 * VP;
    VectorCmd::binary<VP>(VectorCmd::Mul, base, factor, base, Matrix, VectorLayout<1, 128, 4>::bits);
}

template<unsigned VP, bool Final>
TK_DEVICE_INLINE void convertOutput() {
    constexpr uint64_t base  = (Final ? Output : 0) + VP * HeadSize;
    constexpr uint64_t shape = Final ? VectorLayout<1, 1, 512>::bits : Matrix;
    VectorCmd::saturate<VP>(base, shape, 210 + VP);
}

template<bool Final, unsigned... VP>
TK_DEVICE_INLINE void finishOutput() {
    (convertOutput<VP, Final>(), ...);
    (wait(210 + VP), ...);
}

template<unsigned Head, bool Accumulate>
TK_DEVICE_INLINE void probabilityValue(Context &ctx) {
    product::multiplyValue<Head, Accumulate, Output>(ctx);
}

template<unsigned Tile, bool Accumulate, unsigned Head>
TK_DEVICE_INLINE void multiply(Context &ctx) {
    using Transfer = pv::Transfer<{.head = Head, .sender = Tile % 2, .wide = false}>;
    if constexpr (Tile < 2) {
        Transfer::issue(ctx);
    } else {
        Transfer::finish();
    }
    if constexpr (Head < 3) {
        if constexpr (Head > 0) {
            wait(7);
        }
        probabilityValue<Head, Accumulate>(ctx);
        if constexpr (Head == 0) {
            product::prepareZero<1>(ctx);
        }
    }
}

template<unsigned Tile, bool Accumulate>
TK_DEVICE_INLINE void multiplyHeads(Context &ctx) {
    multiply<Tile, Accumulate, 0>(ctx);
    multiply<Tile, Accumulate, 1>(ctx);
    multiply<Tile, Accumulate, 2>(ctx);
    multiply<Tile, Accumulate, 3>(ctx);
}

template<bool Accumulate>
TK_DEVICE_INLINE void lastHead(Context &ctx) {
    wait(7);
    probabilityValue<3, Accumulate>(ctx);
    wait(7);
}

} // namespace q128
