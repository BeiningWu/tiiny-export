// Four VPs each reduce 32 rows of 1024 keys. SM offsets are in 16-byte units.
namespace q128 {
using namespace online_softmax;
constexpr uint64_t RowShape       = VectorLayout<1, 1, 16>::bits;
constexpr uint64_t MatrixShape    = VectorLayout<1, 1024, 4, 4>::bits;
constexpr uint64_t BroadcastShape = VectorLayout<1, 1024, 4>::bits;

template<unsigned VP>
TK_DEVICE_INLINE void initialMax() {
    constexpr uint64_t src = VP * 4096, dst = first_block::Max + VP * 4;
    tiiny::vector::issueSplit<VP>(VectorCmd::Maximum, addresses(src, dst) | VectorCmd::Input | (VectorCmd::Sync | (210 + VP)), MatrixShape,
                                  buffers(src, dst), 0);
}

template<unsigned... VP>
TK_DEVICE_INLINE void subtract(uint64_t maxima) {
    (VectorCmd::binary<VP>(Sub, VP * 4096, maxima + VP * 4, VP * 4096, MatrixShape, BroadcastShape), ...);
}

template<unsigned... VP>
TK_DEVICE_INLINE void normalize() {
    (VectorCmd::binary<VP>(Mul, 0xc000 + VP * 4096, Scratch + VP * 4, VP * 4096, MatrixShape, BroadcastShape), ...);
}

template<unsigned Signal, unsigned... VP>
TK_DEVICE_INLINE void convertMatrix() {
    (VectorCmd::saturate<VP>(VP * 4096, MatrixShape, Signal + VP), ...);
    (wait(Signal + VP), ...);
}

TK_DEVICE_INLINE void exponent(Context &ctx, uint64_t src, uint64_t dst, unsigned lines) {
    tiiny::nl::loadTable(ctx);
    wait(210);
    tiiny::nl::apply(src, dst, lines, 210);
    wait(210);
}

template<uint64_t Base, unsigned Signal, unsigned... VP>
TK_DEVICE_INLINE void sumRows() {
    (tiiny::vector::issueSplit<VP>(VectorCmd::Sum,
                                   FP16 | addresses(0xc000 + VP * 4096, Base + VP * 4) | (VectorCmd::Sync | (Signal + VP)),
                                   VectorLayout<1, 1, 4>::bits, MatrixShape, buffers(0xc000 + VP * 4096, Base + VP * 4)),
     ...);
    (wait(Signal + VP), ...);
}

TK_DEVICE_INLINE void rowOp(uint64_t op, uint64_t left, uint64_t right, uint64_t dst, uint64_t mode = FP16,
                            uint64_t done = 0) {
    VectorCmd::binary<0>(op, left, right, dst, RowShape, RowShape, mode, done);
}

TK_DEVICE_INLINE void convertRows(uint64_t addr, unsigned signal) {
    VectorCmd::saturate<0>(addr, RowShape, signal);
    wait(signal);
}

TK_DEVICE_INLINE void invertSum(uint64_t denominator, unsigned signal) {
    tiiny::vector::issueSplit<0>(VectorCmd::Reciprocal, FP16 | addresses(denominator, Scratch), RowShape, RowShape,
                                 buffers(denominator, Scratch));
    convertRows(Scratch, signal);
}

template<bool Pong>
struct Running : Window<!Pong> {
    using State = Window<!Pong>;

    static TK_DEVICE_INLINE void mergeMax() {
        rowOp(VectorCmd::CompareMax, Scratch, State::OldMax, Sum, Compare);
        rowOp(VectorCmd::MaskSub, Scratch, State::OldMax, State::NewMax, Select);
        rowOp(VectorCmd::MaskMul, State::NewMax, Sum, State::NewMax, Select);
        rowOp(VectorCmd::MaskAdd, State::NewMax, State::OldMax, State::NewMax, Select, VectorCmd::Sync | 210);
        wait(210);
        rowOp(Sub, State::OldMax, State::NewMax, Scratch);
        convertRows(Scratch, 210);
    }

    static TK_DEVICE_INLINE void factor(int64_t step) {
        constexpr int64_t previous = State::OldSum;
        const uint64_t right       = step * 1536 + Scratch;
        const uint64_t left        = step * (PreviousWeight - previous) + previous;
        rowOp(Mul, left, right, PreviousWeight);
        convertRows(PreviousWeight, 210);
    }
};

} // namespace q128
