#include "../zero_weight.h"

namespace product {
using tiiny::attention::prepareZero;
using tiiny::attention::zeroWeight;

// The first pair of V stripes is issued before the loop. Later pairs reuse the same destinations.
constexpr int64_t PairStride = 2048;
template<unsigned Receiver>
constexpr int64_t FirstStripe = 0x2f000 + Receiver * 1024;
template<unsigned Receiver>
constexpr int64_t NextStripe = FirstStripe<Receiver> + PairStride;

template<unsigned Tile, unsigned Receiver, bool First>
TK_DEVICE_INLINE void transposeValue(int64_t address = 0) {
    static_assert(Tile < 4 && Receiver < 2);
    using Cmd                 = tiiny::cmd::SmDmaCmd;
    const uint64_t src        = First ? FirstStripe<Receiver> : address;
    constexpr uint64_t dst    = 0x18000 + Tile * 1024;
    constexpr uint64_t route  = Tile == Receiver ? Cmd::Local : Cmd::Remote;
    const uint64_t control    = Cmd::addresses(src, dst) | route | (210 + Tile);
    const uint64_t buffers    = Cmd::buffers(src, dst);
    constexpr uint64_t op     = Tile == Receiver ? Cmd::Transpose : Cmd::RemoteTranspose;
    constexpr uint64_t output = tiiny::cmd::TensorLayout<4, 64, 4, 4, 256>::bits;
    constexpr uint64_t input  = tiiny::cmd::TensorLayout<4, 64, 4, 16, 4>::bits;
    tiiny::dma::issueTranspose(op, control, output, input, 0, Receiver, 0, buffers);
}

// The two receiving tiles assemble four 16 KiB stripes per head, with 4 KiB output pitch.
TK_DEVICE_INLINE void gatherValue(Context &ctx, uint64_t src, uint64_t dst) {
    constexpr uint64_t input  = tiiny::cmd::TensorLayout<4, 64, 4, 4, 256>::bits;
    constexpr uint64_t output = tiiny::cmd::TensorLayout<4, 64, 4, 4, 1024>::bits;
    tiiny::dma::stageWeight<{.set_source = true, .set_destination = true}>(
        ctx, tiiny::cmd::SmDmaCmd::Local | 218, output, input, 0, src, dst);
}
} // namespace product
