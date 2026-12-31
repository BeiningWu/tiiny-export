namespace boundary {
using tiiny::cmd::VectorCmd;

// Alternate two 64-row buffers, packing slice N+1 before sending slice N.
TK_DEVICE_INLINE void transpose(uint64_t src, uint64_t dst) {
    using Cmd        = tiiny::cmd::SmDmaCmd;
    using Layout     = tiiny::cmd::Fp16Transpose1024<64>;
    uint64_t control = Layout::control | 210, buffer = 0;
    Cmd::setSource(src, control, buffer);
    Cmd::setDestination(dst, control, buffer);
    tiiny::dma::issueTranspose(Cmd::Transpose, control, Layout::dst_layout, Layout::src_layout, 0, 0, 0, buffer);
    wait(210);
}

template<unsigned Half>
TK_DEVICE_INLINE void packHalf(uint64_t src, uint64_t dst) {
    const uint64_t control = VectorCmd::Packed | (VectorCmd::Sync | (210 + Half)) | VectorCmd::addresses(src, dst);
    const uint64_t buffer  = VectorCmd::buffers(src, dst);
    VectorCmd::pack1024<Half * 2, 32>(control, buffer);
}

TK_DEVICE_INLINE void packSlice(uint64_t src, uint64_t dst) {
    packHalf<0>(src, dst);
    packHalf<1>(src + 4096, dst + 2048);
    wait(210);
    wait(211);
}

template<unsigned Tile, unsigned Target, bool Last>
TK_DEVICE_INLINE void send(Context &ctx, int64_t bank, int64_t pair) {
    using Cmd    = tiiny::cmd::SmDmaCmd;
    using Layout = tiiny::cmd::StripeCopy<256>;
    constexpr tiiny::cmd::TileMask mask{Tile == Target ? 0u : 1u << Target};
    const auto target   = tiiny::cmd::physical_mask(mask, ctx.tileId, ctx.corePhyId);
    const uint64_t chip = 1ULL << ctx.chipId;

    uint64_t route, control = (Tile == Target ? Cmd::Local : Cmd::Remote) | (210 + Tile), buffer = 0;
    // Keep the address calculation and insertion order to avoid extra spills in the Q384 tail.
    if constexpr (Last) {
        const uint64_t src = bank * 4096 + 0x1c000 + Target * 4;
        const uint64_t dst = bank * 1024 + 0xd000 + Tile * 6144;
        route              = Cmd::route(target, chip);
        Cmd::setSource(src, control, buffer);
        Cmd::setDestination(dst, control, buffer);
    } else {
        const uint64_t dst = bank * 1024 + 0xc000 + Tile * 6144 + pair * 2048;
        const uint64_t src = bank * 4096 + 0x1c000 + Target * 4;
        route              = Cmd::route(target, chip);
        Cmd::setDestination(dst, control, buffer);
        Cmd::setSource(src, control, buffer);
    }
    tiiny::dma::issueCopy(route, control, Layout::output, Layout::input, buffer);
}

template<unsigned Tile, bool Last>
TK_DEVICE_INLINE void sendSlice(Context &ctx, int64_t bank, int64_t pair) {
    q384::alignCore(ctx);
    send<Tile, score_dma::Order[Tile][0], Last>(ctx, bank, pair);
    send<Tile, score_dma::Order[Tile][1], Last>(ctx, bank, pair);
    send<Tile, score_dma::Order[Tile][2], Last>(ctx, bank, pair);
    send<Tile, score_dma::Order[Tile][3], Last>(ctx, bank, pair);
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
}

template<unsigned Tile, bool Restore>
TK_DEVICE_INLINE void exchangeState(Context &ctx) {
    attention_state::redistribute<Tile, Restore>();
    tile_sync::Exchange<{.tile = Tile, .first = 210}>::run(ctx);
}

template<unsigned Tile>
TK_DEVICE_INLINE void multiply(Context &ctx) {
    exchangeState<Tile, true>(ctx);
    product::prepareZero<0>(ctx);
    q384::multiply<Tile, false, 0>(ctx);
    q384::multiply<Tile, false, 1>(ctx);
    q384::multiply<Tile, false, 2>(ctx);
    q384::multiply<Tile, false, 3>(ctx);
}

} // namespace boundary
