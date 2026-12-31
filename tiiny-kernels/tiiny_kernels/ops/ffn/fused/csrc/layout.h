#pragma once
#include <tiiny/xh2/te/gemm_plan.h>
#include <tiiny/xh2/te/row_reduction.h>

#include "schedule.h"

namespace tiiny::ffn {
template<class Schedule>
struct SwiGLULayout {
    static constexpr unsigned Rows = Schedule::Rows, Hidden = Schedule::Hidden;
    static constexpr unsigned Stripe = Schedule::Stripe, Shard = Schedule::Shard;
    static constexpr unsigned DownStripe = Schedule::DownStripe;
    using Sm                             = typename Schedule::Sm;
    using PairShape                      = te::GemmShape<{.rows = Rows, .columns = Stripe, .depth = Hidden}>;
    using DownShape                      = te::GemmShape<{.rows = Rows, .columns = DownStripe, .depth = Shard}>;
    using Reduction                      = te::RowReduction<Rows, DownStripe, Schedule::exchange == Exchange::SM, Hidden>;
    static constexpr unsigned Bytes      = PairShape::OutputBytes;
    static constexpr unsigned Gate = Sm::gate, Up = Sm::up, Packed = Sm::packed;

    static constexpr te::GemmOffsets PAIR_OFFSETS = {
        .input    = Sm::packed_input,
        .temp     = Sm::temp,
        .slots    = Sm::slot0,
        .metadata = Sm::fields,
    };
    static constexpr te::GemmOffsets DOWN_OFFSETS = {
        .input    = Sm::down_packed_input,
        .temp     = Sm::down_temp,
        .slots    = Sm::down_slot0,
        .metadata = Sm::down_fields,
    };
    using Pair = te::GemmPlan<PairShape, PAIR_OFFSETS>;
    using Down = te::GemmPlan<DownShape, DOWN_OFFSETS>;

    // StreamGemm indexes a contiguous three-slot ring. RowReduction owns a fixed prefix.
    static_assert(Sm::slot1 == Sm::slot0 + PairShape::SlotBytes && Sm::slot2 == Sm::slot1 + PairShape::SlotBytes);
    static_assert(Sm::down_slot1 == Sm::down_slot0 + DownShape::SlotBytes &&
                  Sm::down_slot2 == Sm::down_slot1 + DownShape::SlotBytes);
    static_assert(Sm::down == 0 && Sm::peer == Reduction::Peer);
    static_assert(Sm::input_staging == Gate && Pair::Input + PairShape::InputBytes <= Gate);
    static_assert(Up == Gate + Bytes && Up + Bytes <= Pair::Temp && Packed == Up);
    static_assert(Down::Temp >= Reduction::Peer + Reduction::Half);
    static_assert(Shard % Stripe == 0 && Hidden % DownStripe == 0 && DownStripe % 256 == 0);
    static_assert(Rows == 512 || Rows == 1024);
    static_assert(Down::WorkEnd <= Down::Input);
    static_assert(Schedule::prefetch == Prefetch::AfterGather || Packed + Bytes / 2 <= Down::Work,
                  "Down prefetch must not overwrite a live product");
    static_assert(Schedule::slots != Slots::Reuse || (Shard % 1024 == 0 && Down::SlotBase == Pair::SlotBase),
                  "Reusing the short-batch slot requires full Down steps");
};
} // namespace tiiny::ffn
