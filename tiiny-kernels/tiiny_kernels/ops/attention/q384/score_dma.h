#pragma once
#include <tiiny/xh2/isa/sm_dma.h>

// Each sender contributes 256 keys to every head. The head number is the receiving tile.
namespace score_dma {
template<unsigned Tile, unsigned Head, unsigned Groups, unsigned First>
TK_DEVICE_INLINE void transpose(uint64_t src, uint64_t dst) {
    static_assert(Tile < 4 && Head < 4);
    static_assert(Groups == 4 || Groups == 8 || Groups == 9 || Groups == 12);
    static_assert(First == 210 || First == 235);
    using Cmd                 = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t op     = Tile == Head ? Cmd::Transpose : Cmd::RemoteTranspose;
    constexpr uint64_t route  = Tile == Head ? Cmd::Local : Cmd::Remote;
    constexpr uint64_t output = tiiny::cmd::TensorLayout<Groups, 8, 128, 512, 4096>::bits;
    constexpr uint64_t input  = tiiny::cmd::Layout<{
        .h      = Groups,
        .w      = 8,
        .c      = 128,
        .first  = 32,
        .second = 1024,
        .axis   = tiiny::cmd::Consecutive::Width,
    }>::bits;
    const uint64_t control    = Cmd::Fp16Layout | Cmd::addresses(src, dst) | route | (First + Tile);
    tiiny::dma::issueTranspose(op, control, output, input, 0, Head, 0, Cmd::buffers(src, dst));
}

template<unsigned Tile, unsigned Head, unsigned Start, unsigned Groups, unsigned First>
TK_DEVICE_INLINE void transfer() {
    static_assert((Start == 0 && (Groups == 12 || Groups == 8)) || (Start == 8 && Groups == 4));
    // One group of 32 queries spans 16 KiB on the sender and 64 KiB on the receiver.
    constexpr uint64_t src = (786432 + Head * 196608 + Start * 16384) / 16;
    constexpr uint64_t dst = (Tile * 2048 + Start * 65536) / 16;
    transpose<Tile, Head, Groups, First>(src, dst);
}

// Preserve the original destination order in each round, including local transfers.
constexpr unsigned Order[4][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}};

template<unsigned Tile, unsigned Start, unsigned Groups, unsigned First>
TK_DEVICE_INLINE void round() {
    transfer<Tile, Order[Tile][0], Start, Groups, First>();
    transfer<Tile, Order[Tile][1], Start, Groups, First>();
    transfer<Tile, Order[Tile][2], Start, Groups, First>();
    transfer<Tile, Order[Tile][3], Start, Groups, First>();
}

template<unsigned Tile, unsigned Head>
TK_DEVICE_INLINE void streamed() {
    // The intervening V transpose owns indicators 210..217.
    transfer<Tile, Head, 0, 12, 235>();
}
} // namespace score_dma
