// Q384 state exchanged between online softmax and the PV product.
// Each head occupies 384 x 32 FP16 elements per tile, or 1536 SM address units.
namespace attention_state {
using tiiny::cmd::VectorCmd;
using tiiny::cmd::VectorLayout;
constexpr uint64_t Output = q384_layout::ResultBase, HeadSize = 1536;
constexpr uint64_t Distributed = tiiny::cmd::TensorLayout<1, 12, 128, 128>::bits;
constexpr uint64_t Matrix      = VectorLayout<3, 128, 4, 4, 512>::bits;

struct ExchangeConfig {
    unsigned tile = 0;
    unsigned head = 0;
    bool restore  = false;
    unsigned rows = 384;
    uint64_t base = Output;
};

template<ExchangeConfig Config>
    requires(Config.tile < 4 && Config.head < 4 && (Config.rows == 128 || Config.rows == 384))
TK_DEVICE_INLINE void exchange() {
    using Cmd                      = tiiny::cmd::SmDmaCmd;
    constexpr uint64_t packed      = tiiny::cmd::TensorLayout<1, Config.rows / 32, 128, 512>::bits;
    constexpr uint64_t distributed = tiiny::cmd::TensorLayout<1, Config.rows / 32, 128, 128>::bits;
    constexpr uint64_t src         = Config.restore ? Config.head * 128 : Config.base + Config.head * Config.rows * 4;
    constexpr uint64_t dst         = Config.restore ? Config.base + Config.tile * Config.rows * 4 : Config.tile * 128;
    constexpr uint64_t op          = Config.tile == Config.head ? Cmd::Transpose : Cmd::RemoteTranspose;
    constexpr uint64_t route       = Config.tile == Config.head ? Cmd::Local : Cmd::Remote;
    constexpr uint64_t control     = Cmd::addresses(src, dst) | Cmd::Fp16Layout | route | (210 + Config.tile);
    tiiny::dma::issueTranspose(op, control, Config.restore ? distributed : packed, Config.restore ? packed : distributed,
                               0, Config.head, 0, Cmd::buffers(src, dst));
}

template<unsigned Tile, bool Restore>
TK_DEVICE_INLINE void redistribute() {
    exchange<{.tile = Tile, .head = score_dma::Order[Tile][0], .restore = Restore}>();
    exchange<{.tile = Tile, .head = score_dma::Order[Tile][1], .restore = Restore}>();
    exchange<{.tile = Tile, .head = score_dma::Order[Tile][2], .restore = Restore}>();
    exchange<{.tile = Tile, .head = score_dma::Order[Tile][3], .restore = Restore}>();
}

template<unsigned VP>
TK_DEVICE_INLINE void reweight() {
    constexpr uint64_t base   = VP * HeadSize;
    constexpr uint64_t factor = online_softmax::PreviousWeight + 12 * VP;
    VectorCmd::binary<VP>(VectorCmd::Mul, base, factor, base, Matrix, VectorLayout<3, 128, 4, 0, 4>::bits);
}

template<unsigned VP, bool Final>
TK_DEVICE_INLINE void convert() {
    constexpr uint64_t base  = (Final ? Output : 0) + VP * HeadSize;
    constexpr uint64_t shape = Final ? VectorLayout<1, 1, 1536>::bits : Matrix;
    VectorCmd::saturate<VP>(base, shape, 210 + VP);
}

TK_DEVICE_INLINE void rescale() {
    reweight<0>();
    reweight<1>();
    reweight<2>();
    reweight<3>();
    convert<0, false>();
    convert<1, false>();
    convert<2, false>();
    convert<3, false>();
    tiiny::sync::wait(210);
    tiiny::sync::wait(211);
    tiiny::sync::wait(212);
    tiiny::sync::wait(213);
}

} // namespace attention_state
