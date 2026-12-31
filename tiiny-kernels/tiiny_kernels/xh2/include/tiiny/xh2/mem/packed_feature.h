#pragma once
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/te/projection_abi.h>

namespace tiiny::feature {
HDPL_KEYWORD_DEVICE inline Layout channels(uint8_t p) {
    return Layout(std::array<Component, 1>{Component({p, -1})});
}

HDPL_KEYWORD_DEVICE inline TensorDesc feature(unsigned addr, unsigned m, unsigned n, bool packed, unsigned p) {
    unsigned s = n * (packed ? 1 : 2) / 4, c = (1 << p) * (packed ? 1 : 2) / 4;
    return TensorDesc{{1, m, n}, {m * s, s, c}, channels(p), addr, 1, packed ? Dtype::INT8 : Dtype::FP16, AddrMode::UNIVERSAL};
}

HDPL_KEYWORD_DEVICE inline bool packSupported(Context &) {
    return true;
}

template<unsigned Rows, unsigned Width>
TK_DEVICE_INLINE void pack256C(Context &ctx, unsigned src, unsigned dst) {
    std::array<TensorDesc, 2> tensors{feature(dst, Rows, Width, true, 8), feature(src, Rows, Width, false, 8)};
    primitive_xh2_bfp_cast(ctx, KernelConfig{}, tensors, 1, 2, 0);
    tiiny::sync::waitUnit(ctx, signals::kSdkPackDone);
}
} // namespace tiiny::feature
