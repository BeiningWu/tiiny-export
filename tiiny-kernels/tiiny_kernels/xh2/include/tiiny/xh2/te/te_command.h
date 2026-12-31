#pragma once
#include <cstdint>
#include <tiiny/xh2/isa/tensor_cmd.h>

namespace tiiny::te {
// SM offsets are bytes. By default the final FP16 block replaces the FP32 accumulator.
struct ProjectionConfig {
    unsigned rows;
    unsigned groups;
    unsigned input;
    unsigned temp;
    unsigned output   = temp;
    bool single_macro = true;
    bool keep_wb      = false;
};

template<ProjectionConfig Config, unsigned Step>
HDPL_KEYWORD_DEVICE void issueProjection(unsigned block = 0) {
    constexpr unsigned Groups = Config.groups, M = Config.rows;
    static_assert((Config.input | Config.temp | Config.output) % 16 == 0);
    constexpr uint64_t Temp = Config.temp / 16;
    static_assert(Groups > 16 && (Groups % 16 == 0 || Groups % 16 == 4));
    constexpr unsigned steps = (Groups + 15) / 16;
    constexpr bool tail      = Groups % 16 && Step == 0;
    constexpr bool first = Step == 0, last = Step + 1 == steps;
    constexpr uint64_t dst   = last ? Config.output / 16 : Temp;
    constexpr uint64_t input = Config.input / 16 + (steps - 1 - Step) * 16;
    const uint64_t bank      = Config.keep_wb ? !first : (block * steps + Step) % 2;
    using namespace tiiny::cmd;
    static_assert(Step < steps && input < (1 << 18));
    static_assert(Temp < (1 << 18) && dst < (1 << 18));
    constexpr bool shortK = tail && Config.single_macro;
    static_assert(!shortK || M % 2 == 0);
    using Shape           = TensorShape<shortK ? 4 : (tail ? 10 : 16), shortK ? M / 2 : M, shortK ? 2 : 1, 8>;
    constexpr auto format = last ? TensorOutput::C16x16 : TensorOutput::C16x32;
    constexpr TensorOperand previous{Temp, TensorStrides<16, 16>::bits};
    // Only the folded short-K step traverses two channels. Otherwise stride 1 stays zero.
    constexpr auto cmd = TensorCmd::encode<16, TensorInput::C64C, format, TensorWeights{.scale = true}>(
        Shape::bits, {input, TensorStrides < shortK ? Groups : 0, shortK ? 2 * Groups : Groups > ::bits},
        {dst, TensorStrides < 16, shortK ? 32 : 16 > ::bits}, first ? TensorOperand{} : previous, last);
    // Keep the projection writes grouped so the compiler prepares all operands before dispatch.
    TensorCmd::issue<true>(cmd.control | TensorCmd::bankBit(bank), cmd.feature, cmd.layout, cmd.shape, cmd.residual,
                           cmd.buffers);
}
} // namespace tiiny::te
