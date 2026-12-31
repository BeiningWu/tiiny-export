namespace q128 {

// One transpose and two 64-row VP conversions cover the whole probability matrix.
template<unsigned Signal>
TK_DEVICE_INLINE void transpose() {
    using Layout = tiiny::cmd::Fp16Transpose1024<128>;
    using Cmd    = tiiny::cmd::SmDmaCmd;
    tiiny::dma::issueTranspose(Cmd::Transpose, Cmd::addresses(0, 0xc000) | Layout::control | Signal, Layout::dst_layout, Layout::src_layout,
                               0, 0, 0, Cmd::buffers(0, 0xc000));
}

template<unsigned Half, unsigned Signal>
TK_DEVICE_INLINE void pack() {
    constexpr uint64_t src = 0xc000 + Half * 8192;
    constexpr uint64_t dst = Half * 4096;
    const uint64_t control = VectorCmd::Packed | VectorCmd::Sync | addresses(src, dst) | Signal;
    VectorCmd::pack1024<Half * 2, 64>(control, buffers(src, dst));
}

template<unsigned Tile, unsigned Target, unsigned Signal>
TK_DEVICE_INLINE void send(Context &ctx) {
    constexpr unsigned mask = Target == Tile ? 0 : 1u << Target;
    constexpr uint64_t src = Target * 4, dst = 0xc000 + Tile * 2048;
    tiiny::dma::gatherStripes<512, mask, Signal + Tile>(ctx, src, dst);
}

template<unsigned Tile, unsigned Signal, unsigned... Index>
TK_DEVICE_INLINE void distribute(Context &ctx) {
    (send<Tile, score_dma::Order[Tile][Index], Signal>(ctx), ...);
}

} // namespace q128
