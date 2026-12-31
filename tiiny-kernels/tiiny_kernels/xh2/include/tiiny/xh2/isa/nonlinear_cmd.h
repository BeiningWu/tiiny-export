#pragma once
#include <tiiny/xh2/isa/buffer.h>
#include <tiiny/xh2/isa/format.h>
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/sync.h>
#include <tiiny/xh2/isa/tensor_layout.h>

namespace tiiny::cmd {
enum class LutSlot : unsigned {
    LUT0,
    LUT1,
};

template<LutSlot Slot = LutSlot::LUT0>
struct NonlinearCmd {
    static_assert(Slot == LutSlot::LUT0 || Slot == LutSlot::LUT1);
    // LOAD destination zero is SM. The NL packet numbers the two tables from zero.
    static constexpr uint64_t LOAD_ROUTE    = GmDmaCmd::Raw | Field<3, 3>::pack(1 + unsigned(Slot));
    static constexpr unsigned TABLE_BYTES   = 288 * sizeof(uint16_t);
    static constexpr unsigned TABLE_WORDS   = TABLE_BYTES / SmWord::UNIT;
    static constexpr uint64_t LOAD_EXTENT   = Field<36, 22>::pack(TABLE_BYTES - 1);
    static constexpr unsigned BUFFER_LENGTH = 2560;
    static constexpr uint64_t LOAD_BUFFER   = SmBuffer::Length::pack(BUFFER_LENGTH) | SmBuffer::Secondary::pack(BUFFER_LENGTH);
    static constexpr uint64_t FP16          = Field<30, 5>::pack(layout_code<32, 16>()) | SyncCmd::SMS;
    static constexpr uint64_t MODE          = Field<62, 2>::pack(uint64_t(Consecutive::Channels)) | Field<0, 1>::pack(unsigned(Slot));

    uint64_t buffers, control, mode, shape;

    // The NL shape counts 64-byte layout blocks. SM addresses and LOAD shapes count 16-byte words.
    static constexpr NonlinearCmd encode(SmWord src, SmWord dst, unsigned lines64, unsigned done) {
        constexpr unsigned WORDS_PER_LINE = 64 / SmWord::UNIT;
        const uint64_t span               = uint64_t(lines64) * WORDS_PER_LINE;
        tiiny::ct_assert(src.value % WORDS_PER_LINE == 0 && dst.value % WORDS_PER_LINE == 0 &&
                         SmBuffer::fits_span(src, span) && SmBuffer::fits_span(dst, span));
        return {
            SmBuffer::encode(src) | (SmBuffer::encode(dst) << 32),
            Field<12, 18>::pack(src.value) | Field<38, 18>::pack(dst.value) | FP16 | SyncCmd::Indicator::pack(done),
            MODE,
            linearLayout(lines64),
        };
    }

    static constexpr NonlinearCmd in_place(SmWord sm, unsigned lines64, unsigned done) {
        return encode(sm, sm, lines64, done);
    }
};
} // namespace tiiny::cmd
