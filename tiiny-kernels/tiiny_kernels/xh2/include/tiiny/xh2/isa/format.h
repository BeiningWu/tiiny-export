#pragma once
#include <tiiny/xh2/isa/fields.h>

namespace tiiny::cmd {
// Channels count lanes on one tile. A channel split spans four such blocks.
template<unsigned Channels, unsigned ElementBits, bool Split = false>
consteval uint64_t layout_code() {
    static_assert(Channels == 16 || Channels == 32 || Channels == 64);
    static_assert(ElementBits == 8 || ElementBits == 16 || ElementBits == 32);
    return Field<4, 1>::pack(Split) | Field<2, 2>::pack(32 / Channels) | Field<0, 2>::pack(ElementBits / 16);
}

// The three format bits above the layout use different numberings on TE and VP.
enum class TensorInput : uint64_t {
    W64C   = Field<5, 3>::pack(2) | layout_code<64, 8>(),
    C64C   = Field<5, 3>::pack(2) | layout_code<64, 8, true>(),
    C32x16 = Field<5, 3>::pack(2) | layout_code<32, 16, true>(),
};
enum class TensorOutput : uint64_t {
    W32x16 = Field<5, 3>::pack(1) | layout_code<32, 16>(),
    C32x16 = Field<5, 3>::pack(1) | layout_code<32, 16, true>(),
    C16x16 = Field<5, 3>::pack(1) | layout_code<16, 16, true>(),
    C16x32 = Field<5, 3>::pack(1) | layout_code<16, 32, true>(),
};
// SM2WB format 4 uses the layout to distinguish the two HMFP precisions.
enum class WeightFormat : uint64_t {
    I8     = Field<5, 3>::pack(1) | layout_code<64, 8>(),
    HMFP8  = Field<5, 3>::pack(4) | layout_code<64, 8>(),
    HMFP16 = Field<5, 3>::pack(4) | layout_code<32, 16>(),
};
enum class VectorFormat : uint64_t {
    I8     = Field<5, 3>::pack(1) | layout_code<64, 8>(),
    I16    = Field<5, 3>::pack(1) | layout_code<32, 16>(),
    FP16   = Field<5, 3>::pack(2) | layout_code<32, 16>(),
    FP32   = Field<5, 3>::pack(2) | layout_code<16, 32>(),
    HMFP8  = Field<5, 3>::pack(4) | layout_code<64, 8>(),
    HMFP16 = Field<5, 3>::pack(4) | layout_code<32, 16>(),
};

consteval uint64_t vector_input(VectorFormat format) {
    return Field<30, 8>::pack(uint64_t(format));
}

consteval uint64_t vector_output(VectorFormat format) {
    return Field<56, 8>::pack(uint64_t(format));
}
} // namespace tiiny::cmd
