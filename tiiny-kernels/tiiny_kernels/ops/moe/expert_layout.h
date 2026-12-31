#pragma once
#include <cstdint>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::moe::expert {
// One Qwen4 routed projection. Gate/Up and Down transpose the geometry but
// have the same packed size. GM strides exclude the tile-local scale planes.
template<unsigned Bits>
struct ExpertLayout {
    static_assert(Bits == 4 || Bits == 8);
    static constexpr unsigned EXPERTS = 256, INPUT_CHANNELS = 2048, HIDDEN_CHANNELS = 512;
    static constexpr unsigned TILES = 4, PAIRS = TILES / 2, MACROS = 4;
    static constexpr unsigned BLOCKS = 4, SLOTS = 3;
    static constexpr uint64_t GM_LINE_BYTES = 64, SM_WORD_BYTES = 16;

    static constexpr unsigned GM_GROUP_BYTES = 64 * Bits / 8;
    static constexpr uint64_t MANTISSA_BYTES = uint64_t(INPUT_CHANNELS) * HIDDEN_CHANNELS * Bits / 8;
    static constexpr uint64_t BLOCK_BYTES    = MANTISSA_BYTES / BLOCKS;
    static constexpr unsigned BLOCK_LINES    = BLOCK_BYTES / GM_LINE_BYTES;
    static constexpr unsigned PAIR_LINES     = BLOCK_LINES / PAIRS;
    static_assert(PAIR_LINES * PAIRS * GM_LINE_BYTES * BLOCKS == MANTISSA_BYTES);

    // Each tile owns one exponent byte and one FP16 significand per group of 64.
    static constexpr uint64_t EXPONENT_BYTES    = INPUT_CHANNELS * HIDDEN_CHANNELS / (TILES * 64);
    static constexpr uint64_t SIGNIFICAND_BYTES = EXPONENT_BYTES * sizeof(uint16_t);
    static constexpr uint64_t GM_EXPONENT       = EXPERTS * MANTISSA_BYTES;
    static constexpr uint64_t GM_SIGNIFICAND    = GM_EXPONENT + EXPERTS * TILES * EXPONENT_BYTES;
    static constexpr uint64_t PACKED_ROW_BYTES  = INPUT_CHANNELS / TILES;
    static constexpr uint64_t HIDDEN_ROW_BYTES  = HIDDEN_CHANNELS * sizeof(uint16_t) / TILES;
    static constexpr uint64_t OUTPUT_ROW_BYTES  = INPUT_CHANNELS * sizeof(uint16_t) / TILES;
    static constexpr uint64_t GATE_BIAS_BYTES   = HIDDEN_ROW_BYTES;
    static constexpr uint64_t DOWN_BIAS_BYTES   = OUTPUT_ROW_BYTES;
    static constexpr unsigned INPUT_WORDS       = PACKED_ROW_BYTES / SM_WORD_BYTES;
    static constexpr unsigned HIDDEN_ROW_WORDS  = HIDDEN_ROW_BYTES / SM_WORD_BYTES;
    static constexpr unsigned OUTPUT_WORDS      = OUTPUT_ROW_BYTES / SM_WORD_BYTES;
    static constexpr unsigned PRODUCT_WORDS     = HIDDEN_CHANNELS / TILES / SM_WORD_BYTES;

    // A WB macro record has a bias prefix, nine 32-byte exponent groups,
    // one 32-byte hole and nine 64-byte significand groups.
    static constexpr unsigned GROUPS_PER_MACRO         = 9;
    static constexpr uint64_t EXPONENT_OFFSET_BYTES    = DOWN_BIAS_BYTES / MACROS;
    static constexpr uint64_t SIGNIFICAND_OFFSET_BYTES = EXPONENT_OFFSET_BYTES + (GROUPS_PER_MACRO + 1) * 32;
    static constexpr uint64_t RECORD_BYTES             = SIGNIFICAND_OFFSET_BYTES + GROUPS_PER_MACRO * 64;
    static constexpr unsigned RECORD_WORDS             = RECORD_BYTES / SM_WORD_BYTES;
    static constexpr unsigned FIELD_WORDS              = MACROS * RECORD_WORDS;
    static_assert(RECORD_WORDS * SM_WORD_BYTES == RECORD_BYTES);

    // Full-K Gate/Up copies 4 x 9 groups per block, including four padding groups.
    static constexpr unsigned EXPONENT_BLOCK_WORDS    = EXPONENT_BYTES / BLOCKS / SM_WORD_BYTES;
    static constexpr unsigned SIGNIFICAND_BLOCK_WORDS = SIGNIFICAND_BYTES / BLOCKS / SM_WORD_BYTES;
    static constexpr unsigned EXPONENT_RING_WORDS     = MACROS * GROUPS_PER_MACRO * 32 / SM_WORD_BYTES;
    static constexpr unsigned SIGNIFICAND_RING_WORDS  = MACROS * GROUPS_PER_MACRO * 64 / SM_WORD_BYTES;
};

// W4 and W8 have identical unpacked SM geometry, WB records and signal ranges.
using W4Layout = ExpertLayout<4>;

// Per-tile signal assignments. Split-K uses a subset of the Full-K field
// range. NL, the product exchange and packing reuse IDs only after a wait.
struct ExpertSignals {
    static constexpr unsigned WB_BASE = signals::kPanelStageBase, SPLIT_COPY_BASE = 155, MANTISSA_BASE = 163;
    static constexpr unsigned PRODUCT_DONE           = MANTISSA_BASE + 2 * W4Layout::SLOTS;
    static constexpr unsigned BIAS_BASE              = PRODUCT_DONE + 1;
    static constexpr unsigned EXPONENT_BASE          = BIAS_BASE + 1;
    static constexpr unsigned SIGNIFICAND_BASE       = EXPONENT_BASE + W4Layout::TILES * W4Layout::TILES;
    static constexpr unsigned SPLIT_EXPONENT_BASE    = EXPONENT_BASE + W4Layout::TILES;
    static constexpr unsigned SPLIT_SIGNIFICAND_BASE = SIGNIFICAND_BASE + W4Layout::TILES;
    static constexpr unsigned PAIR_BASE              = signals::kPack256CBase;
    static constexpr unsigned LOAD_BIAS = 226, PACK_DONE = 227, LOAD_EXPONENT = 228, LOAD_SIGNIFICAND = 229;
    static_assert(WB_BASE + 2 * W4Layout::MACROS <= SPLIT_COPY_BASE);
    static_assert(SPLIT_COPY_BASE + W4Layout::TILES <= MANTISSA_BASE);
    static_assert(SIGNIFICAND_BASE + W4Layout::TILES * W4Layout::TILES <= PAIR_BASE);
    static_assert(PAIR_BASE + W4Layout::PAIRS <= LOAD_BIAS && LOAD_SIGNIFICAND < 512);
};

// SM placement is a schedule choice. Keep the original arena boundaries in
// bytes and convert to the 16-byte addresses consumed by the instructions.
constexpr uint64_t SM_WORD     = W4Layout::SM_WORD_BYTES;
constexpr uint64_t KIB         = 1024;
constexpr uint64_t Fields      = 72 * KIB / SM_WORD; // Unpacked mantissas, including the WB bank padding.
constexpr uint64_t Slot        = Fields + W4Layout::FIELD_WORDS;
constexpr uint64_t Bias        = 256 * KIB / SM_WORD;
constexpr uint64_t Scale       = Bias + W4Layout::DOWN_BIAS_BYTES / SM_WORD;
constexpr uint64_t Params      = Scale + W4Layout::EXPONENT_BYTES / SM_WORD;
constexpr uint64_t Gate        = 288 * KIB / SM_WORD;
constexpr uint64_t SPLIT_TEMP  = 384 * KIB / SM_WORD;
constexpr uint64_t Output      = 512 * KIB / SM_WORD;
constexpr uint64_t Gather      = 1024 * KIB / SM_WORD;
constexpr uint64_t SHORT_INPUT = 2 * 1024 * KIB / SM_WORD;

template<unsigned Rows>
struct Activations {
    static_assert(Rows > 0 && (Rows <= 16 || Rows == 32));
    static constexpr uint64_t SLOT    = (Rows == 32 ? 32 : 16) * W4Layout::HIDDEN_ROW_WORDS;
    static constexpr uint64_t UP      = Gate + SLOT;
    static constexpr uint64_t PRODUCT = UP + SLOT;
    static constexpr uint64_t PACKED  = PRODUCT + SLOT;
    static_assert(PACKED + Rows * W4Layout::PRODUCT_WORDS <= SPLIT_TEMP);
};

constexpr bool valid_expert_layout() {
    using W = W4Layout;
    // The last exponent ring reads into the read-only Params prefix. Keep
    // the corresponding significand tail free until the first activation.
    constexpr auto last = W::BLOCKS - 1;
    static_assert(Scale + last * W::EXPONENT_BLOCK_WORDS + W::EXPONENT_RING_WORDS <= Params + W::SIGNIFICAND_BYTES / SM_WORD);
    static_assert(Params + last * W::SIGNIFICAND_BLOCK_WORDS + W::SIGNIFICAND_RING_WORDS <= Gate);
    constexpr mem::SmRange regions[] = {
        {0, W::SLOTS * Slot * SM_WORD},
        {Bias * SM_WORD, W::DOWN_BIAS_BYTES},
        {Scale * SM_WORD, W::EXPONENT_BYTES},
        {Params * SM_WORD, W::SIGNIFICAND_BYTES},
        {Gate * SM_WORD, 4 * Activations<32>::SLOT * SM_WORD},
        {SPLIT_TEMP * SM_WORD, 16 * W::HIDDEN_ROW_BYTES},
        {Output * SM_WORD, 32 * W::OUTPUT_ROW_BYTES},
        {Gather * SM_WORD, 32 * W::PACKED_ROW_BYTES},
        {SHORT_INPUT * SM_WORD, 8 * W::PACKED_ROW_BYTES},
    };
    return mem::isValidLayout(regions);
}

static_assert(valid_expert_layout());

// The persistent prefill window begins immediately after this arena.
// All SM addresses are in 16-byte words. Down reuses Gate/Up scratch after packing.
constexpr unsigned FULL_K_ROWS = 128;

template<unsigned Rows, bool WbOrder = false, unsigned RoutedBits = 4, bool Pipeline = WbOrder && Rows == 384>
struct CompactLayout {
    static_assert(Rows == 256 || Rows == 384);
    static_assert(!Pipeline || WbOrder);
    static constexpr bool PIPELINE        = Pipeline;
    static constexpr unsigned ROUTED_BITS = RoutedBits;
    using Geometry                        = ExpertLayout<ROUTED_BITS>;
    static constexpr bool WB_ORDER        = WbOrder;
    static constexpr unsigned ROWS        = Rows;
    static constexpr unsigned BYTES       = (Rows == 256 ? 704 : 864) * KIB;
    static constexpr uint64_t UP          = Gate + ROWS * Geometry::HIDDEN_ROW_WORDS;
    static constexpr uint64_t PARTIAL     = UP + ROWS * Geometry::HIDDEN_ROW_WORDS;
    static constexpr uint64_t INPUT       = PARTIAL + ROWS * Geometry::HIDDEN_ROW_WORDS;
    static constexpr uint64_t OUTPUT      = BYTES / SM_WORD - ROWS * Geometry::OUTPUT_WORDS;

    // A deferred product stays in UP. Full-K needs no partial sums and can
    // use PARTIAL for its Up activation until the VP multiply has drained.
    static_assert(UP + ROWS * Geometry::PRODUCT_WORDS <= PARTIAL);
    static_assert(PARTIAL + FULL_K_ROWS * Geometry::HIDDEN_ROW_WORDS <= INPUT);
};

using Compact                   = CompactLayout<256>;
constexpr unsigned COMPACT_ROWS = Compact::ROWS, COMPACT_BYTES = Compact::BYTES;
constexpr uint64_t LARGE_UP = Compact::UP, PARTIAL = Compact::PARTIAL;
constexpr uint64_t LARGE_INPUT = Compact::INPUT, LARGE_OUTPUT = Compact::OUTPUT;
constexpr uint64_t LARGE_END = COMPACT_BYTES / SM_WORD;

template<typename Layout = Compact>
constexpr bool valid_compact_layout() {
    using W                 = typename Layout::Geometry;
    constexpr unsigned ROWS = Layout::ROWS;
    constexpr mem::SmRange prefix{0, Gate * SM_WORD};
    constexpr mem::SmRange projection[] = {
        prefix,
        {Gate * SM_WORD, ROWS * W::HIDDEN_ROW_BYTES},
        {Layout::UP * SM_WORD, ROWS * W::HIDDEN_ROW_BYTES},
        {Layout::PARTIAL * SM_WORD, ROWS * W::HIDDEN_ROW_BYTES},
        {Layout::INPUT * SM_WORD, ROWS * W::PACKED_ROW_BYTES},
    };
    constexpr mem::SmRange down[] = {
        prefix,
        {Layout::UP * SM_WORD, ROWS * W::PRODUCT_WORDS * SM_WORD},
        {Layout::OUTPUT * SM_WORD, ROWS * W::OUTPUT_ROW_BYTES},
    };
    return Layout::BYTES <= mem::kSmLimitBytes && mem::isValidLayout(projection, Layout::BYTES) &&
           mem::isValidLayout(down, Layout::BYTES);
}

static_assert(valid_compact_layout() && valid_compact_layout<CompactLayout<384>>());
} // namespace tiiny::moe::expert
