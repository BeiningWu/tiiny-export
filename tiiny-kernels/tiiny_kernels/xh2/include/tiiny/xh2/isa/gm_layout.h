#pragma once
#include <tiiny/xh2/isa/address.h>

namespace tiiny::cmd {
// GM D1 counts bytes. D2 and D3 pitches count 64-byte lines. The D1 count
// shares the chip word with D3, separate from the GM address and D2 fields.
constexpr uint64_t gmExtent(unsigned bytes, unsigned planes = 1, unsigned plane_pitch_bytes = 0) {
    tiiny::ct_assert(plane_pitch_bytes % GmLine::UNIT == 0);
    return Field<36, 22>::pack(bytes - 1) | Field<24, 12>::pack(planes - 1) |
           Field<0, 24>::pack(plane_pitch_bytes / GmLine::UNIT);
}

// D2 is shared by load and store. Its pitch counts lines in the high half of the GM address word.
constexpr uint64_t gm_rows(unsigned count, unsigned pitch_bytes) {
    tiiny::ct_assert(pitch_bytes % GmLine::UNIT == 0);
    return Field<52, 12>::pack(count - 1) | Field<32, 20>::pack(pitch_bytes / GmLine::UNIT);
}

struct GmShape {
    unsigned rows = 1;
    unsigned row_bytes;
    unsigned pitch_bytes       = 0;
    unsigned planes            = 1;
    unsigned plane_pitch_bytes = 0;
};

template<GmShape Shape>
struct GmRows {
    static_assert(Shape.rows >= 1 && Shape.rows <= 4096 && Shape.planes >= 1 && Shape.planes <= 4096);
    static_assert(Shape.row_bytes >= 1 && Shape.row_bytes <= (1U << 22));
    static_assert(Shape.pitch_bytes % 64 == 0 && Shape.pitch_bytes / 64 < (1U << 20));
    static_assert(Shape.rows == 1 || Shape.pitch_bytes >= Shape.row_bytes);
    static_assert(Shape.plane_pitch_bytes % 64 == 0 && Shape.plane_pitch_bytes / 64 < (1U << 24));
    static constexpr uint64_t Bytes  = uint64_t(Shape.rows) * Shape.row_bytes * Shape.planes;
    static constexpr uint64_t Gm     = gm_rows(Shape.rows, Shape.pitch_bytes);
    static constexpr uint64_t Extent = gmExtent(Shape.row_bytes, Shape.planes, Shape.plane_pitch_bytes);
};
} // namespace tiiny::cmd
