namespace q128 {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;

template<unsigned Head>
struct Scores {
    static constexpr uint64_t Base      = 0xc000 + Head * 4096;
    static constexpr uint64_t Shape     = VectorLayout<1, 128, 32, 32>::bits;
    static constexpr uint64_t MaskShape = VectorLayout<1, 128, 32>::bits;

    static TK_DEVICE_INLINE void add() {
        VectorCmd::binary<Head>(VectorCmd::Add, Base, 0, Base, Shape, MaskShape);
    }

    template<unsigned Signal>
    static TK_DEVICE_INLINE void convert() {
        VectorCmd::saturate<Head>(Base, Shape, Signal + Head);
    }

    template<unsigned Tile>
    static TK_DEVICE_INLINE void send() {
        score_dma::transpose<Tile, Head, 4, 210>(Base, Tile * 128);
    }
};

template<unsigned Signal, unsigned... Head>
TK_DEVICE_INLINE void applyMask() {
    (Scores<Head>::add(), ...);
    (Scores<Head>::template convert<Signal>(), ...);
}

template<unsigned Tile, unsigned... Index>
TK_DEVICE_INLINE void sendScores() {
    (Scores<score_dma::Order[Tile][Index]>::template send<Tile>(), ...);
}

} // namespace q128
