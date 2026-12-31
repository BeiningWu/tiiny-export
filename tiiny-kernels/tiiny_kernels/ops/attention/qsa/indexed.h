#pragma once
#include "decode.h"

namespace tiiny::qsa {
using namespace causal;
constexpr unsigned GROUP_TOKENS = 4;
constexpr unsigned FLAGS        = CAPACITY / GROUP_TOKENS;
constexpr unsigned MASK         = sm::NEXT_OUTPUT + OUTPUT_WORDS * PAGE_BATCH;
static_assert(SEGMENT % GROUP_TOKENS == 0 && MASK * WORD_BYTES + FLAGS * PAGE_BATCH <= 4 * 1024 * 1024);

HDPL_KEYWORD_DEVICE inline const uint8_t *flags(unsigned start, unsigned mask) {
    return reinterpret_cast<const uint8_t *>(uint64_t(mask) * WORD_BYTES + start / GROUP_TOKENS);
}

// The K/V pages stay in physical sequence order. In particular a selected group
// must never be repacked with a different 32-token V exponent group.
HDPL_KEYWORD_DEVICE inline void mask_scores(Context &ctx, Segment span, unsigned mask, unsigned token = 0) {
    constexpr uint16_t LOWEST = 0xfbff;
    device::barrier::rvWaitForSyncCmdDone(ctx);
    const auto *data      = flags(span.start, mask);
    const unsigned groups = span.length / GROUP_TOKENS;
    for (unsigned i = 0; i < groups; i += 64) {
        const unsigned n = groups - i < 64 ? groups - i : 64;
        const auto bits  = __riscv_vle8_v_u8m1(data + i, n);
        // Four identical bytes per group, one for each score. Exclude the
        // unfinished suffix from masking even when the top-512 budget is full.
        const auto words     = __riscv_vmul(__riscv_vzext_vf4_u32m4(bits, n), 0x01010101u, n);
        const unsigned lanes = n * GROUP_TOKENS;
        const auto drop      = __riscv_vmseq(__riscv_vreinterpret_v_u32m4_u8m4(words), 0, lanes);
        for (unsigned h = 0; h < PER_TILE; ++h) {
            auto *row      = reinterpret_cast<uint16_t *>(uint64_t(sm::ROWS) * WORD_BYTES) + (token * PER_TILE + h) * SEGMENT + i * GROUP_TOKENS;
            const auto raw = __riscv_vle16_v_u16m8(row, lanes);
            __riscv_vse16_v_u16m8(row, __riscv_vmerge(raw, LOWEST, drop, lanes), lanes);
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

// Full pages use all sixteen WB macros once. Each tile owns 128 consecutive
// tokens per product. The two 32-token halves of each group are already split
// in SM, so both 512-column products use local WB loads without multicasts.
constexpr unsigned COLUMNS = 2 * WIDTH;
static_assert(SEGMENT == 2 * COLUMNS && COLUMNS == TILES * 4 * 32);

template<unsigned Batch = 1>
TK_DEVICE inline void query_pair(Context &ctx, unsigned pair, unsigned query) {
    using namespace cmd;
#pragma unroll
    for (unsigned lane = 0; lane < 4; ++lane) {
        const unsigned group  = 2 * pair + lane / 2;
        const unsigned src    = sm::KEY_LANES + group * WIDTH * HALF_WORDS + lane % 2 * LANE_WORDS;
        const unsigned signal = done::WEIGHT + 2 * lane;
        load_bank<0>(ctx, lane, src, 0, BANK_HEIGHT, signal);
        load_bank<0>(ctx, lane, src + BANK_WORDS, 2, WIDTH - BANK_HEIGHT, signal + 1);
    }
    sync::waitAll<done::WEIGHT, 8>();
    constexpr unsigned pitch = SEGMENT / TILES * sizeof(uint16_t) / WORD_BYTES;
    const auto command       = TensorCmd::encode<COLUMNS / 16, TensorInput::C64C, TensorOutput::C32x16>(
        TensorShape<4, HEADS * Batch, QUERIES, CHANNEL_BITS>::bits, {query, TensorStrides<4, 4>::bits},
        {sm::SCORES + pair * (pitch / 2), TensorStrides<pitch, pitch>::bits});
    project(ctx, command);
}

// At least four full pages amortize the larger read. Split V in two so
// each transfer fits the GM row field, including at the 8192-token limit.
constexpr unsigned BULK_THRESHOLD = 4 * SEGMENT;

TK_DEVICE inline void load_pages(Context &ctx, unsigned length, bool keep_tail) {
    using namespace cmd;
    constexpr unsigned PAIR = 2 * GROUP * WIDTH;
    static_assert(CAPACITY <= 2 * 4096 && sm::KEY_WORDS >= CAPACITY * TILE_WORDS);
    const auto *ports    = ctx.variableMemSpaces;
    const unsigned pages = length / SEGMENT;
    const unsigned base  = ctx.coreId * CAPACITY * WIDTH;
    const uint64_t keys  = ports[KEY_CACHE] + base + ctx.tileId * PAIR;
    dma::loadLocal(ctx, keys, sm::KEYS, linearLayout(pages * SEGMENT_WORDS),
                   gm_rows(pages * (SEGMENT / COLUMNS), TILES * PAIR), done::KEYS, gmExtent(PAIR));
    const uint64_t values = ports[VALUE_CACHE] + base + ctx.tileId * TILE_BYTES;
    const unsigned first  = (pages / 2) * SEGMENT;
    const unsigned rest   = pages * SEGMENT - first - (keep_tail ? GROUP : 0);
    dma::loadLocal(ctx, values, sm::VALUES, linearLayout(first * TILE_WORDS), gm_rows(first, WIDTH),
                   done::VALUES, gmExtent(TILE_BYTES));
    dma::loadLocal(ctx, values + first * WIDTH, sm::VALUES + first * TILE_WORDS, linearLayout(rest * TILE_WORDS),
                   gm_rows(rest, WIDTH), signals::kParamLoadDone, gmExtent(TILE_BYTES));
    sync::wait(done::KEYS);
    transpose_keys(sm::KEYS, pages * (SEGMENT / WIDTH));
    sync::wait(done::VALUES);
    sync::wait(signals::kParamLoadDone);
}

TK_DEVICE inline void prepare_lanes(Context &ctx, Segment span, bool last, bool bulk) {
    if (bulk && span.length == SEGMENT) {
        split_lanes(ctx, sm::KEYS_TRANSPOSED + span.start * TILE_WORDS, sm::KEY_LANES, SEGMENT, done::KEY_LANES);
        split_lanes(ctx, sm::VALUES + span.start * TILE_WORDS, sm::VALUE_LANES, SEGMENT, done::VALUE_LANES);
    } else {
        load_lanes<CAPACITY, COLUMNS>(ctx, span, last);
    }
}

// An append inside the same G32E8 group changes one K owner and the
// 64-token V group on every tile. All earlier WB lanes remain in SM.
TK_DEVICE inline void refresh_group(Context &ctx, Segment span) {
    using namespace cmd;
    constexpr unsigned KEY_BYTES = GROUP * WIDTH;
    const unsigned group         = (span.length - 1) / GROUP;
    const unsigned position      = span.start + group * GROUP;
    if (ctx.tileId == group % TILES) {
        const auto key = ctx.variableMemSpaces[KEY_CACHE] + (ctx.coreId * CAPACITY + position) * WIDTH;
        LoadCmd<LinearDma<KEY_BYTES>>::issue(ctx, key, sm::KEYS, done::KEYS);
        sync::wait(done::KEYS);
        transpose_keys(sm::KEYS, 1);
        // K is transposed in 64 x 64 tiles. Replace all four channel
        // stripes of this group in their original positions in both lanes.
        const unsigned dst = sm::KEY_LANES + (group / TILES) * WIDTH * HALF_WORDS;
        split_lanes(ctx, sm::KEYS_TRANSPOSED, dst, WIDTH, done::KEY_LANES);
        sync::wait(done::KEY_LANES);
    }
    const unsigned value = sm::VALUES + position * TILE_WORDS;
    split_lanes(ctx, value, sm::VALUE_LANES + group * GROUP * HALF_WORDS, GROUP, done::VALUE_LANES);
}

template<bool Prefetched = false>
TK_DEVICE inline void decode_pages(Context &ctx, unsigned length, unsigned mask, unsigned token = 0, unsigned first = 0) {
    const bool bulk = !Prefetched && PAGE_BATCH == 1 && length >= BULK_THRESHOLD;
    if (bulk) {
        // T1 has already packed the last V group if this append closes a page.
        load_pages(ctx, length, length % SEGMENT == 0);
    }
    const unsigned query = sm::PACKED_QUERY + token * HEADS * TILE_WORDS;
    // Empty pages still round old_sum * reciprocal(old_sum) in FP16.
    // Omitting a page here changes the result even if all its probabilities vanish.
    for (unsigned start = first; start < length; start += SEGMENT) {
        const bool last = length - start <= SEGMENT;
        const Segment span{start, last ? length - start : SEGMENT};
        // A page boundary reuses the lane buffers for another page. A
        // completed page also switches from 256 to 512 columns per QK.
        const bool fresh = span.length % GROUP == 1 || span.length == SEGMENT;
        if (PAGE_BATCH > 1 && token && start == first && last && !fresh) {
            refresh_group(ctx, span);
        } else {
            // Only the append page reads the freshly packed V tail.
            prepare_lanes(ctx, span, last, Prefetched ? !last : bulk);
            sync::wait(done::KEY_LANES);
        }
        if (span.length == SEGMENT) {
            query_pair(ctx, 0, query);
            query_pair(ctx, 1, query);
        } else {
            for (unsigned i = 0; i < span.blocks(); ++i) {
                query_key(ctx, i, SEGMENT / WIDTH, query);
            }
        }
        exchange<false>(ctx, span.blocks());
        if (mask) {
            mask_scores(ctx, span, mask);
        }
        softmax(span);
        exchange<true>(ctx, span.blocks());
        sync::wait(done::VALUE_LANES);
        probability_value(ctx, start ? sm::NEXT_OUTPUT : sm::OUTPUT, span.padded());
        if (start) {
            merge(ctx);
            if (!last) {
                advance(ctx);
            }
        }
    }
    store_output(ctx, token);
}
} // namespace tiiny::qsa
