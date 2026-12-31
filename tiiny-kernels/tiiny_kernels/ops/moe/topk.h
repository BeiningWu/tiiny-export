#pragma once
#include "routing_layout.h"
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/isa/vector_topk.h>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/barrier.h>
#endif

namespace tiiny::moe {
template<cmd::TopKOutput Output>
using RouteTopK = cmd::VectorTopK<RoutingLayout::W4::EXPERTS, RoutingLayout::TOP_K, Output>;

// XH2 requires an in-place add-zero after TopK, with the result's data type.
// Both routing schedules reserve a single output line and wait before reuse.
template<cmd::TopKOutput Output>
TK_DEVICE_INLINE void topk_row(cmd::SmWord src, cmd::SmWord dst) {
    using V   = cmd::VectorCmd;
    using Top = RouteTopK<Output>;
    static_assert(RoutingLayout::TOP_K <= Top::LANES);
    constexpr auto DONE   = signals::kVectorReduceBase;
    constexpr auto SIGNAL = V::Sync | DONE;
    constexpr auto FORMAT = Output == cmd::TopKOutput::Values ? V::FP16 : V::Select;
    vector::issue<0>(Top::COMMAND, V::Input | V::addresses(src.value, dst.value) | SIGNAL,
                     Top::OUTPUT, Top::INPUT, V::buffers(src.value, dst.value));
    sync::wait(DONE);
    vector::issue<0>(V::AddZero, FORMAT | V::addresses(dst.value, dst.value) | SIGNAL,
                     Top::OUTPUT, Top::OUTPUT, V::buffers(dst.value, dst.value));
    sync::wait(DONE);
}
} // namespace tiiny::moe
