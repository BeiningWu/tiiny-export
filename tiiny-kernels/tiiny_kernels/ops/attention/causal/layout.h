#pragma once
#include <cstdint>

#ifndef TK_CAUSAL_ROWS
#define TK_CAUSAL_ROWS 1
#endif

namespace tiiny::causal {
constexpr unsigned CAPACITY      = TK_CAUSAL_CAPACITY;
constexpr unsigned SEGMENT       = 1024;
constexpr unsigned GROUP         = 64;
constexpr unsigned WIDTH         = 256;
constexpr unsigned HEADS         = 8;
constexpr unsigned TILES         = 4;
constexpr unsigned WORD_BYTES    = 16;
constexpr unsigned FP16_ROW      = WIDTH * 2;
constexpr unsigned TILE_BYTES    = WIDTH / TILES;
constexpr unsigned TILE_WORDS    = TILE_BYTES / WORD_BYTES;
constexpr unsigned GROUP_WORDS   = GROUP * TILE_WORDS;
constexpr unsigned SEGMENT_WORDS = SEGMENT * TILE_WORDS;
constexpr unsigned QUERIES       = TK_CAUSAL_ROWS;
constexpr unsigned PER_CORE      = HEADS * QUERIES;
constexpr unsigned PER_TILE      = PER_CORE / TILES;
constexpr unsigned SCALAR_WORDS  = PER_TILE * TILE_WORDS;
static_assert(WIDTH == GROUP * TILES && (QUERIES == 1 || QUERIES == WIDTH));

// A decode block reuses the same KV page across its queries. The writable tail
// still advances one token at a time, using row zero of each buffer.
#ifdef TK_BLOCK_ROWS
constexpr unsigned PAGE_BATCH = TK_BLOCK_ROWS;
static_assert(QUERIES == 1 && (PAGE_BATCH == 1 || PAGE_BATCH == 2 || PAGE_BATCH == 4 || PAGE_BATCH == 8));
#else
constexpr unsigned PAGE_BATCH = 1;
#endif
constexpr unsigned PAGE_ROWS    = PER_TILE * PAGE_BATCH;
constexpr unsigned PAGE_SCALARS = SCALAR_WORDS * PAGE_BATCH;
constexpr unsigned OUTPUT_WORDS = PER_CORE * 2 * TILE_WORDS;

// The indexed T1 reader uses the same cache pages at a larger capacity.
static_assert(CAPACITY == 2 * SEGMENT || (QUERIES == 1 && CAPACITY == 8192));

enum Port : unsigned {
    QUERY,
    KEY,
    VALUE,
    OLD_LENGTH,
    NEW_LENGTH,
    KEY_CACHE,
    VALUE_CACHE,
    VALUE_TAIL,
    INPUT_COUNT
};

// A sequence group contains 64 tokens. Four interleaved groups fill a 256-column QK step.
// Round up for DMA only. The reductions and last G32E8 pack always use the exact length.
struct Segment {
    unsigned start;
    unsigned length;

    HDPL_KEYWORD_DEVICE constexpr unsigned groups() const {
        return (length + GROUP - 1) / GROUP;
    }

    HDPL_KEYWORD_DEVICE constexpr unsigned blocks() const {
        return (groups() + TILES - 1) / TILES;
    }

    HDPL_KEYWORD_DEVICE constexpr unsigned padded() const {
        return groups() * GROUP;
    }

    HDPL_KEYWORD_DEVICE constexpr unsigned tile_groups(unsigned tile) const {
        return (groups() + TILES - 1 - tile) / TILES;
    }
};

HDPL_KEYWORD_DEVICE constexpr unsigned value_group(unsigned position) {
    return position / GROUP * GROUP;
}

// A full final group has 32 FP16 reduction lanes or 64 G32E8 pack lanes.
template<unsigned Lanes>
constexpr unsigned tail_channels(unsigned length) {
    return (length - 1) % Lanes + 1;
}

// A final T256 segment has exactly one new block. Both local heads use
// identical lower triangles, while earlier segments are entirely visible.
HDPL_KEYWORD_DEVICE constexpr unsigned visible_columns(unsigned length, unsigned row, bool last) {
    return last ? length - QUERIES + (row % QUERIES) + 1 : length;
}

// Per-tile SM in 16-byte words. Reserve V for all resident pages so that
// loading an earlier page cannot overwrite the tail packed by this tile.
namespace sm {
#if TK_CAUSAL_ROWS == 1
constexpr unsigned MATRIX_WORDS = PAGE_ROWS * SEGMENT * sizeof(uint16_t) / WORD_BYTES;
// The long QSA reader stages all complete key pages before the first QK.
constexpr unsigned KEY_WORDS       = CAPACITY == 2 * SEGMENT ? SEGMENT_WORDS : CAPACITY * TILE_WORDS;
constexpr unsigned TAIL            = 0;
constexpr unsigned TRANSPOSED      = TAIL + 2 * GROUP_WORDS;
constexpr unsigned PACKED          = TRANSPOSED + 2 * GROUP_WORDS;
constexpr unsigned KEY_ROW         = PACKED + GROUP_WORDS;
constexpr unsigned PACKED_KEY      = KEY_ROW + 2 * TILE_WORDS;
constexpr unsigned QUERY_ROW       = 1600;
constexpr unsigned OUTPUT          = QUERY_ROW + OUTPUT_WORDS * PAGE_BATCH;
constexpr unsigned PACKED_QUERY    = OUTPUT + OUTPUT_WORDS * PAGE_BATCH;
constexpr unsigned ZERO            = PACKED_QUERY + HEADS * TILE_WORDS * PAGE_BATCH;
constexpr unsigned KEYS            = 8192;
constexpr unsigned KEYS_TRANSPOSED = KEYS + KEY_WORDS;
constexpr unsigned VALUES          = KEYS_TRANSPOSED + KEY_WORDS;
constexpr unsigned KEY_LANES       = VALUES + CAPACITY * TILE_WORDS;
constexpr unsigned VALUE_LANES     = KEY_LANES + SEGMENT_WORDS;
constexpr unsigned SCORES          = VALUE_LANES + SEGMENT_WORDS;
constexpr unsigned ROWS            = SCORES + MATRIX_WORDS;
constexpr unsigned PROBABILITIES   = ROWS + MATRIX_WORDS;
constexpr unsigned PACKED_ROWS     = PROBABILITIES + MATRIX_WORDS;
constexpr unsigned PACKED_COLUMNS  = PACKED_ROWS + MATRIX_WORDS / 2;
constexpr unsigned FIRST_MAX       = PACKED_COLUMNS + MATRIX_WORDS / 2;
static_assert(PACKED_KEY + TILE_WORDS <= QUERY_ROW && ZERO + 8 <= KEYS);
#else
constexpr unsigned MATRIX_WORDS = PER_TILE * SEGMENT * 2 / WORD_BYTES;
constexpr unsigned SCORES       = 0;
constexpr unsigned ROWS         = SCORES + MATRIX_WORDS;
#ifdef TK_QSA_CAPACITY
// QSA keeps the next page's QK in SCORES. Softmax updates ROWS in place.
// Once exchange has retired all packed-row reads, merge can reuse that scratch.
// Peer score writes into ROWS may begin before local merge finishes.
constexpr unsigned PROBABILITIES  = ROWS;
constexpr unsigned PACKED_ROWS    = ROWS + MATRIX_WORDS;
constexpr unsigned PACKED_COLUMNS = ROWS;
constexpr unsigned ALL_FACTORS    = PACKED_ROWS;
#else
// Dense prefill reuses the score page for probabilities, then merge factors.
constexpr unsigned PROBABILITIES  = SCORES;
constexpr unsigned PACKED_ROWS    = ROWS;
constexpr unsigned PACKED_COLUMNS = ROWS + MATRIX_WORDS;
constexpr unsigned ALL_FACTORS    = SCORES;
#endif
constexpr unsigned OUTPUT          = ROWS + MATRIX_WORDS + MATRIX_WORDS / 2;
constexpr unsigned NEXT_OUTPUT     = OUTPUT + PER_CORE * 2 * TILE_WORDS;
constexpr unsigned PACKED_QUERY    = NEXT_OUTPUT + PER_CORE * 2 * TILE_WORDS;
constexpr unsigned KEYS            = PACKED_QUERY + PER_CORE * TILE_WORDS;
constexpr unsigned VALUES          = KEYS + CAPACITY * TILE_WORDS;
constexpr unsigned KEYS_TRANSPOSED = VALUES + CAPACITY * TILE_WORDS;
constexpr unsigned KEY_LANES       = KEYS_TRANSPOSED + SEGMENT_WORDS;
constexpr unsigned VALUE_LANES     = KEY_LANES + SEGMENT_WORDS;
constexpr unsigned FIRST_MAX       = VALUE_LANES + SEGMENT_WORDS;

// Append temporaries precede QK. Merge factors follow the last PV.
constexpr unsigned QUERY_ROW  = ROWS;
constexpr unsigned TAIL       = 0x40000 / WORD_BYTES;
constexpr unsigned KEY_ROW    = 0x50000 / WORD_BYTES;
constexpr unsigned TRANSPOSED = 0x60000 / WORD_BYTES;
constexpr unsigned PACKED     = 0x64000 / WORD_BYTES;
static_assert(TAIL + QUERIES * 2 * TILE_WORDS <= KEY_ROW && KEY_ROW + GROUP * FP16_ROW / WORD_BYTES <= TRANSPOSED);
static_assert(TRANSPOSED + GROUP_WORDS * 2 <= PACKED && PACKED + GROUP_WORDS <= QUERY_ROW);
static_assert(QUERY_ROW + PER_CORE * 2 * TILE_WORDS <= ROWS + MATRIX_WORDS && ALL_FACTORS + TILES * SCALAR_WORDS <= OUTPUT);
#endif

// After the exchange, every tile reduces two complete heads. One scalar occupies
// a 64-byte vector. The prefill VP path broadcasts lane zero across that vector.
constexpr unsigned FIRST_SUM  = FIRST_MAX + PAGE_SCALARS;
constexpr unsigned INVERSE    = FIRST_SUM + PAGE_SCALARS;
constexpr unsigned NEXT_MAX   = INVERSE + PAGE_SCALARS;
constexpr unsigned MASK       = NEXT_MAX + PAGE_SCALARS;
constexpr unsigned MAXIMUM    = MASK + PAGE_SCALARS;
constexpr unsigned EXP_DELTA  = MAXIMUM + PAGE_SCALARS;
constexpr unsigned SCALED_SUM = EXP_DELTA + PAGE_SCALARS;
constexpr unsigned NEXT_SUM   = SCALED_SUM + PAGE_SCALARS;
constexpr unsigned TOTAL      = NEXT_SUM + PAGE_SCALARS;
constexpr unsigned FACTOR     = TOTAL + PAGE_SCALARS;
#if TK_CAUSAL_ROWS == 1
constexpr unsigned ALL_FACTORS = FACTOR + PAGE_SCALARS;
constexpr unsigned NEXT_OUTPUT = ALL_FACTORS + TILES * PAGE_SCALARS;
static_assert((NEXT_OUTPUT + OUTPUT_WORDS * PAGE_BATCH) * WORD_BYTES <= 4 * 1024 * 1024);
#else
constexpr unsigned ZERO = FACTOR + PAGE_SCALARS;
static_assert((ZERO + 8) * WORD_BYTES <= 4 * 1024 * 1024);
#endif
} // namespace sm

namespace done {
constexpr unsigned BIAS        = 55;
constexpr unsigned WEIGHT      = 60; // 24 bank-transfer indicators, reused after the TE fence.
constexpr unsigned ROW         = 84;
constexpr unsigned EXCHANGE    = 90;
constexpr unsigned KEYS        = 101;
constexpr unsigned VALUES      = 102;
constexpr unsigned TRANSPOSE   = 103;
constexpr unsigned KEY_LANES   = 107;
constexpr unsigned VALUE_LANES = 109;
constexpr unsigned QUERY       = 209;
constexpr unsigned RESULT      = 211;
} // namespace done
} // namespace tiiny::causal
