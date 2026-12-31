#pragma once
#include <tiiny/xh2/isa/address.h>

namespace tiiny::cmd {
// A single SM buffer descriptor packs a primary length and a secondary address.
// Length zero uses the aligned secondary buffer for the entire transfer.
struct SmBuffer {
    using Length                            = Field<0, 14>;
    using Secondary                         = Field<14, 18>;
    static constexpr unsigned MAX_LENGTH    = Length::MAX;
    static constexpr unsigned PRIMARY_WORDS = MAX_LENGTH + 1 - 4;

    static constexpr bool fits_span(SmWord start, uint64_t span_words) {
        return span_words && SmWord::Index::fits(start.value) &&
               span_words <= SmWord::Index::MAX + 1 - start.value &&
               (start.value % 4 == 0 || span_words <= PRIMARY_WORDS);
    }

    static constexpr uint64_t encode(SmWord secondary, unsigned length = 0) {
        // The SmWord is already bounded. Mask only the low field so a long ring cannot change its base.
        return (secondary.value << 14) | Length::pack(length);
    }

    static constexpr uint64_t row(SmWord start) {
        return start.value % 4 ? PRIMARY_WORDS : encode(start);
    }
};
} // namespace tiiny::cmd
