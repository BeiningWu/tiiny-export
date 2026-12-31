#pragma once
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::te {
// Dimensions are per core. Each block produces 256 columns across four tiles.
struct GemmDimensions {
    unsigned rows;
    unsigned columns;
    unsigned depth;
};

struct GemmOffsets {
    unsigned input;
    unsigned temp;
    unsigned slots;
    unsigned metadata;
};

template<GemmDimensions Size>
struct GemmShape {
    static constexpr unsigned Rows = Size.rows, Columns = Size.columns, Depth = Size.depth;
    static_assert(Rows && Rows <= 4096 && Rows % 4 == 0, "Invalid row extent");
    static_assert(Columns && Columns % 256 == 0, "Output blocks require 256 columns");
    static_assert(Depth > 1024 && Depth <= 131072 && (Depth % 1024 == 0 || Depth % 1024 == 256),
                  "Need at least two steps and a full or four-group first step");
    static constexpr unsigned Blocks = Columns / 256, Groups = Depth / 64;
    static constexpr unsigned Steps  = (Groups + 15) / 16;
    static constexpr unsigned Fields = 1152, SlotBytes = 78336, RingBytes = 3 * SlotBytes;
    static constexpr unsigned BlockBytes  = 8 * Groups * 2048;
    static constexpr unsigned BlockFields = Steps * 4 * Fields;
    static_assert(Blocks <= 1048576 / BlockFields, "Parameter DMA exceeds 1 MiB");
    static constexpr unsigned FieldBytes = Blocks * BlockFields;
    static constexpr unsigned InputBytes = Rows * Depth / 4, TempBytes = Rows * 256;
    static constexpr unsigned OutputBytes = Rows * Columns / 2;

    // Linear and channel projections keep the ring directly after the packed input.
    static consteval GemmOffsets after_input(unsigned input) {
        const unsigned slots = input + InputBytes;
        const unsigned temp  = slots + RingBytes;
        return {.input = input, .temp = temp, .slots = slots, .metadata = temp + TempBytes};
    }

    // Striped projections reserve space between the input and the TE accumulator.
    static consteval GemmOffsets after_temp(unsigned input, unsigned temp, bool fields_first) {
        const unsigned work = temp + TempBytes;
        return {
            .input    = input,
            .temp     = temp,
            .slots    = fields_first ? work + FieldBytes : work,
            .metadata = fields_first ? work : work + RingBytes,
        };
    }
};

// The caller owns aliases between projections. All four ranges are live within one projection.
template<typename T_shape, GemmOffsets Sm>
struct GemmPlan {
    using Shape                     = T_shape;
    static constexpr unsigned Input = Sm.input, Temp = Sm.temp;
    static constexpr unsigned SlotBase = Sm.slots, Metadata = Sm.metadata;
    static constexpr unsigned Work = Temp + Shape::TempBytes;
    static constexpr mem::SmRange RING{SlotBase, Shape::RingBytes};
    static constexpr mem::SmRange FIELDS{Metadata, Shape::FieldBytes};
    static constexpr unsigned WorkEnd = mem::highWaterMark({RING, FIELDS});
    static_assert(mem::isValidLayout({{Input, Shape::InputBytes}, {Temp, Shape::TempBytes}, RING, FIELDS}),
                  "GEMM SM ranges must be aligned, disjoint and within 4 MiB");
};

struct RoutedLoads {
    static constexpr bool SingleMacro = true, AlignLoads = true, RouteLoads = true;
};
} // namespace tiiny::te
