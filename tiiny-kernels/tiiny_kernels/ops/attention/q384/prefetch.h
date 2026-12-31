namespace boundary {

// When another KV block follows, K occupies slot 210 until its fourth head arrives.
// First blocks use three fewer slots because they do not rescale previous state.
template<bool First>
struct Prefetch {
    static constexpr unsigned Start = First ? 220 : 223;
    template<unsigned Slice>
    static constexpr unsigned Ready = Slice == 0 ? Start : Start + 18 + (Slice - 1) * 34;
    template<unsigned Slice>
    static constexpr unsigned Done = Start + (Slice == 5 ? 188 : 36 + Slice * 34);

    template<unsigned Slice>
    static TK_DEVICE_INLINE void transpose() {
        constexpr uint64_t src = Slice * 8192;
        constexpr uint64_t dst = 0x18000 + (Slice % 2) * 8192;
        using Cmd              = tiiny::cmd::SmDmaCmd;
        using Layout           = tiiny::cmd::Fp16Transpose1024<64>;
        const uint64_t control = Cmd::addresses(src, dst) | Layout::control | Ready<Slice>;
        tiiny::dma::issueTranspose(Cmd::Transpose, control, Layout::dst_layout, Layout::src_layout, 0, 0, 0, Cmd::buffers(src, dst));
    }

    template<unsigned Slice>
    static TK_DEVICE_INLINE void pack() {
        constexpr unsigned signal = Ready<Slice> + 16;
        constexpr uint64_t src    = 0x18000 + (Slice % 2) * 8192;
        constexpr uint64_t dst    = 0x1c000 + (Slice % 2) * 4096;
        wait(Ready<Slice>);
        tiiny::hmfp8::pack32x1024<0, src, dst, signal>();
        tiiny::hmfp8::pack32x1024<2, src + 4096, dst + 2048, signal + 1>();
        wait(signal);
        wait(signal + 1);
    }

    template<unsigned Slice, unsigned Tile, unsigned Target>
    static TK_DEVICE_INLINE void send(Context &ctx) {
        constexpr uint64_t src  = 0x1c000 + (Slice % 2) * 4096 + Target * 4;
        constexpr uint64_t dst  = 0xc000 + (Tile * 6 + Slice) * 1024;
        constexpr unsigned mask = Target == Tile ? 0 : 1u << Target;
        tiiny::dma::copyStripes<src, dst, mask, Done<Slice> + Tile>(ctx);
    }

    template<unsigned Slice, unsigned Tile>
    static TK_DEVICE_INLINE void exchange(Context &ctx) {
        send<Slice, Tile, score_dma::Order[Tile][0]>(ctx);
        send<Slice, Tile, score_dma::Order[Tile][1]>(ctx);
        send<Slice, Tile, score_dma::Order[Tile][2]>(ctx);
        send<Slice, Tile, score_dma::Order[Tile][3]>(ctx);
        if constexpr (Slice == 0) {
            for (int64_t i = 0; i < 2; ++i) {
                wait(210);
                q384::alignCore(ctx);
                if constexpr (Tile == 0) {
                    attention_input::key(ctx, i + 2);
                }
            }
        }
        tile_sync::Exchange<{.tile = Tile, .first = Done<Slice>}>::run(ctx);
        if constexpr (Slice < 4) {
            transpose<Slice + 2>();
            pack<Slice + 2>();
        }
        if constexpr (Slice < 5) {
            q384::alignCore(ctx);
        }
    }

    template<unsigned Tile>
    static TK_DEVICE_INLINE void run(Context &ctx) {
        if (ctx.hartId % 4 != 0) {
            return;
        }
        if constexpr (First) {
            if constexpr (Tile == 0) {
                attention_input::key(ctx, 1);
            }
            pack<1>();
            q384::alignCore(ctx);
        }
        exchange<0, Tile>(ctx);
        exchange<1, Tile>(ctx);
        exchange<2, Tile>(ctx);
        exchange<3, Tile>(ctx);
        exchange<4, Tile>(ctx);
        exchange<5, Tile>(ctx);
    }

    static TK_DEVICE_INLINE void dispatch(Context &ctx) {
        switch (ctx.tileId) {
        case 0:
            run<0>(ctx);
            break;
        case 1:
            run<1>(ctx);
            break;
        case 2:
            run<2>(ctx);
            break;
        case 3:
            run<3>(ctx);
            break;
        }
        if (ctx.hartId % 4 == 0) {
            wait(210);
        }
    }
};

} // namespace boundary
