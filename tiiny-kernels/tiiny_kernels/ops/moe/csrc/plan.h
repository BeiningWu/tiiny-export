#pragma once
#include "large.h"
#include "shared_weights.h"

namespace tiiny::moe {
// The stand-alone routing and expert primitives also have callers without a
// generated header. Reject any drift between their word addresses and the plan.
template<typename Config, typename Layout>
consteval bool matches_expert() {
    using W                 = typename Layout::Geometry;
    using Sm                = typename Config::Sm;
    using Slots             = typename Config::PortSlots;
    constexpr unsigned WORD = W::SM_WORD_BYTES;
    static_assert(Config::RoutedBits == Layout::ROUTED_BITS);
    static_assert(Slots::Up == Slots::Gate + 1 && Slots::Down == Slots::Up + 1);
    static_assert(Config::MantissaStride == W::MANTISSA_BYTES);
    static_assert(Config::ExponentStride == W::EXPONENT_BYTES);
    static_assert(Config::SignificandStride == W::SIGNIFICAND_BYTES);
    static_assert(Config::ExponentOffset == W::GM_EXPONENT);
    static_assert(Config::SignificandOffset == W::GM_SIGNIFICAND);
    static_assert(Sm::w4_slot0 == 0 && Sm::w4_slot1 == expert::Slot * WORD && Sm::w4_slot2 == 2 * expert::Slot * WORD);
    static_assert(Sm::w4_bias == expert::Bias * WORD && Sm::w4_scale == expert::Scale * WORD);
    static_assert(Sm::w4_params == expert::Params * WORD && Sm::w4_gate == expert::Gate * WORD);
    static_assert(Sm::w4_up == Layout::UP * WORD && Sm::w4_product == Sm::w4_up);
    static_assert(Sm::w4_partial == Layout::PARTIAL * WORD && Sm::w4_input == Layout::INPUT * WORD);
    static_assert(Sm::w4_output == Layout::OUTPUT * WORD);
    if constexpr (Layout::WB_ORDER) {
        static_assert(Sm::w4_down_fields == expert::TileDownFields::BASE * WORD);
        static_assert(Sm::w4_input_fields == expert::TileInputFields::BASE_BYTES);
    }
    return true;
}

template<typename Config>
consteval bool matches_shared() {
    using L     = shared::Layout;
    using Sm    = typename Config::Sm;
    using Slots = typename Config::PortSlots;
    static_assert(Slots::SharedGate == Slots::Down + 1 && Slots::SharedUp == Slots::SharedGate + 1);
    static_assert(Slots::SharedDown == Slots::SharedUp + 1);
    // Each table includes trailing padding beyond the NL transfer.
    static_assert(Config::LutBytes == 3 * Config::TableStride);
    static_assert(Config::TableStride >= nl::kLutUnits * L::WORD && Config::TableStride % 64 == 0);
    static_assert(Config::LutMemspace == nl::kLutMemSpace);
    static_assert(Sm::shared_partial == L::PARTIAL * L::WORD && Sm::shared_gate == L::GATE * L::WORD);
    static_assert(Sm::shared_up == L::UP * L::WORD && Sm::shared_down == L::DOWN * L::WORD);
    static_assert(Sm::shared_product == Sm::shared_down);
    if constexpr (!requires { Sm::shared_sigmoid_lines; }) {
        static_assert(Sm::shared_routed == L::ROUTED * L::WORD);
        static_assert(Sm::shared_gate_weights == L::GATE_WEIGHTS * L::WORD);
    }
    static_assert(Sm::shared_up_weights == L::UP_WEIGHTS * L::WORD);
    static_assert(Sm::shared_down_weights == L::DOWN_WEIGHTS * L::WORD);
    return true;
}
} // namespace tiiny::moe
