#pragma once
#include <tiiny/xh2/isa/vector_cmd.h>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/mem/weight_dma.h>
#endif

#include "weight_transfer.h"

namespace tiiny::attention {
// VP0 clears the signed bias plane in SM before the first QK/PV product in each WB bank.
template<unsigned Signal>
TK_DEVICE_INLINE void zeroWeight() {
    static_assert(Signal == 55 || Signal == 56);
    using Vp                   = cmd::VectorCmd;
    constexpr uint64_t op      = Vp::ClearBytes & ~Vp::Int16Attr;
    constexpr uint64_t control = Vp::SignedBytes | Vp::Sync | Signal;
    tiiny::vector::issueBinary<0>(op, control, cmd::linearLayout(16), cmd::TensorShape<1, 1, 16>::bits,
                                  0, Vp::buffers(0, WeightTransfer::ZERO), 0, 0);
}

template<unsigned Bank>
TK_DEVICE_INLINE void prepareZero(Context &ctx) {
    static_assert(Bank < 2);
    using Wb                  = cmd::WeightBufferCmd;
    constexpr unsigned signal = 55 + Bank;
    constexpr cmd::SmWord src{WeightTransfer::ZERO};
    constexpr auto bias = cmd::WbLayout::BIAS;
    zeroWeight<signal>();
    tiiny::sync::wait(signal);
    tiiny::dma::loadWeight<0>(ctx, Wb::target(Bank, 0), Wb::control(src, bias, signal),
                              cmd::linearLayout(16), Wb::buffer(src));
    tiiny::sync::wait(signal);
}
} // namespace tiiny::attention
