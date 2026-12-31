#include <tiiny/xh2/isa/target.h>

namespace product {

// The short window produces 1024 scores per query, the long one 512.
template<unsigned Bank>
TK_DEVICE_INLINE void queryKey(uint64_t mapping, uint64_t query, uint64_t score) {
    using namespace tiiny::cmd;
    static_assert(Bank < 2 && (QueryRows == 128 || QueryRows == 384));
    constexpr unsigned columns = QueryRows == 384 ? 32 : 64;
    constexpr unsigned rows    = QueryRows == 384 ? 12 : 2;
    constexpr auto base        = TensorCmd::encode<16, TensorInput::W64C, TensorOutput::C32x16>(
        TensorShape<2, rows, columns>::bits, {0, TensorStrides<32, 2 * columns>::bits},
        {0, TensorStrides<32, 32 * columns>::bits});
    uint64_t control = base.control | TensorCmd::bankBit(Bank);
    uint64_t feature = base.feature;
    uint64_t layout  = base.layout;
    uint64_t buffers = base.buffers;
    layout |= TensorCmd::mapping(mapping);
    TensorCmd::setInput(query, control, feature);
    TensorCmd::setOutput(score, feature, buffers);
    TensorCmd::issue(control, feature, layout, base.shape, base.residual, buffers);
}

template<unsigned Head, bool Accumulate, uint64_t Output>
TK_DEVICE_INLINE void multiplyValue(Context &ctx) {
    using namespace tiiny::cmd;
    static_assert(Head < 4);
    constexpr unsigned columns = QueryRows == 384 ? 8 : 16;
    constexpr unsigned rows    = QueryRows / columns;
    constexpr uint64_t src     = 0xc000 + Head * QueryRows * 16;
    constexpr uint64_t dst     = Output + Head * QueryRows * 4;
    constexpr TensorOperand output{dst, TensorStrides<columns * 4, 4, Consecutive::Channels>::bits};
    constexpr auto base = TensorCmd::encode<8, TensorInput::C64C, TensorOutput::C32x16>(
        TensorShape<16, rows, columns>::bits, {src, TensorStrides<16, columns * 16>::bits}, output,
        Accumulate ? output : TensorOperand{});
    uint64_t layout = base.layout;
    layout |= TensorCmd::mapping(tiiny::cmd::Target::from(ctx).auto_map(false));
    TensorCmd::issue(base.control | TensorCmd::bankBit(Head % 2), base.feature, layout, base.shape, base.residual,
                     base.buffers);
}

} // namespace product
