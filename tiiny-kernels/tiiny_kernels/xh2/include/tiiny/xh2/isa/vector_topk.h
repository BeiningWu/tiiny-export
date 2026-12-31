#pragma once
#include <tiiny/xh2/isa/address.h>
#include <tiiny/xh2/isa/tensor_layout.h>

namespace tiiny::cmd {
enum class TopKOutput : unsigned { Values,
                                   Indices };

// One largest-K VP command on a contiguous FP16 row. Both values and indices
// occupy 32 lanes per 64-byte line. The final input line can be partial.
template<unsigned Channels, unsigned K, TopKOutput Output>
struct VectorTopK {
    static constexpr unsigned LANES      = 32;
    static constexpr unsigned LINE_WORDS = LANES * sizeof(uint16_t) / SmWord::UNIT;
    static_assert(Channels > 0 && Channels <= 896 / sizeof(uint16_t));
    static_assert(K > 0 && K <= Channels && K <= 56);
    static_assert(Output == TopKOutput::Values || Output == TopKOutput::Indices);

    static constexpr uint64_t COMMAND      = 5 | Field<8, 1>::pack(uint64_t(Output)) |
                                             Field<39, 6>::pack((Channels - 1) % LANES) | Field<45, 9>::pack(K - 1);
    static constexpr unsigned INPUT_WORDS  = (Channels + LANES - 1) / LANES * LINE_WORDS;
    static constexpr unsigned OUTPUT_WORDS = (K + LANES - 1) / LANES * LINE_WORDS;
    static constexpr uint64_t INPUT        = linearLayout(INPUT_WORDS);
    static constexpr uint64_t OUTPUT       = linearLayout(OUTPUT_WORDS);
};
} // namespace tiiny::cmd
