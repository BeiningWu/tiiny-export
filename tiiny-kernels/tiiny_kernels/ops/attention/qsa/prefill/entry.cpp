#include "prefill_cache.h"
#include "prefill_softmax.h"
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::qsa_prefill {
using namespace causal;
constexpr unsigned HISTORY      = TK_QSA_CAPACITY;
constexpr unsigned GROUP_TOKENS = 4;
constexpr unsigned PAGE_GROUPS  = SEGMENT / GROUP_TOKENS;
// The final word of the zero-bias vector precedes a 64 KiB table of group flags.
constexpr unsigned FLAGS = sm::ZERO + 8;
static_assert(SEGMENT == 4 * WIDTH);
static_assert(sm::PROBABILITIES == sm::ROWS && sm::PACKED_COLUMNS == sm::ROWS);
static_assert(sm::PACKED_COLUMNS + sm::MATRIX_WORDS / 2 <= sm::PACKED_ROWS);
static_assert(sm::ALL_FACTORS == sm::PACKED_ROWS && TILES * SCALAR_WORDS <= sm::MATRIX_WORDS / 2);

constexpr mem::SmRange region(unsigned base, unsigned words) {
    return {base * WORD_BYTES, words * WORD_BYTES};
}

// Live through the QK/softmax overlap. Append temporaries have already expired.
constexpr mem::SmRange REGIONS[] = {
    region(sm::SCORES, sm::MATRIX_WORDS),
    region(sm::ROWS, sm::MATRIX_WORDS),
    region(sm::PACKED_ROWS, sm::MATRIX_WORDS / 2),
    region(sm::OUTPUT, OUTPUT_WORDS),
    region(sm::NEXT_OUTPUT, OUTPUT_WORDS),
    region(sm::PACKED_QUERY, PER_CORE *TILE_WORDS),
    region(sm::KEYS, CAPACITY *TILE_WORDS),
    region(sm::VALUES, CAPACITY *TILE_WORDS),
    region(sm::KEYS_TRANSPOSED, SEGMENT_WORDS),
    region(sm::KEY_LANES, SEGMENT_WORDS),
    region(sm::VALUE_LANES, SEGMENT_WORDS),
    region(sm::FIRST_MAX, 11 * PAGE_SCALARS),
    region(sm::ZERO, 8),
    {FLAGS * WORD_BYTES, QUERIES * PAGE_GROUPS},
};
static_assert(mem::isValidLayout(REGIONS));
using FlagRows = cmd::LocalDma<{.rows = QUERIES, .row_bytes = PAGE_GROUPS, .pitch_bytes = HISTORY / GROUP_TOKENS}>;

TK_DEVICE inline void mask_scores(Context &ctx, Segment span, bool last, bool short_prefix) {
    constexpr uint16_t LOWEST = 0xfbff;
    const auto *flags         = reinterpret_cast<const uint8_t *>(uint64_t(FLAGS) * WORD_BYTES);
    auto *scores              = reinterpret_cast<uint16_t *>(uint64_t(sm::ROWS) * WORD_BYTES);
    for (unsigned row = ctx.hartId % 4; row < QUERIES; row += 4) {
        if (short_prefix) {
            // Short prefixes normally keep every visible group. Check the supplied
            // flags too, since standalone callers can mask any earlier group.
            const unsigned count = (visible_columns(span.length, row, last) + GROUP_TOKENS - 1) / GROUP_TOKENS;
            const auto groups    = __riscv_vle8_v_u8m4(flags + row * PAGE_GROUPS, PAGE_GROUPS);
            if (!__riscv_vcpop(__riscv_vmseq(groups, 0, count), count)) {
                continue;
            }
        }
        for (unsigned block = 0; block < span.length; block += WIDTH) {
            const auto bits = __riscv_vle8_v_u8m1(flags + row * PAGE_GROUPS + block / GROUP_TOKENS, GROUP);
            // One flag selects four adjacent keys. The diagonal also masks the incomplete tail.
            const auto words = __riscv_vmul(__riscv_vzext_vf4_u32m4(bits, GROUP), 0x01010101u, GROUP);
            const auto drop  = __riscv_vmseq(__riscv_vreinterpret_v_u32m4_u8m4(words), 0, WIDTH);
            for (unsigned h = 0; h < HEADS / TILES; ++h) {
                auto *dst      = scores + (h * QUERIES + row) * span.length + block;
                const auto raw = __riscv_vle16_v_u16m8(dst, WIDTH);
                __riscv_vse16_v_u16m8(dst, __riscv_vmerge(raw, LOWEST, drop, WIDTH), WIDTH);
            }
        }
    }
    device::barrier::rvWaitForRvvDone(ctx);
}

HDPL_KEYWORD_DEVICE inline void run(Context &ctx, unsigned length) {
    const bool leader = ctx.hartId % 4 == 0;
    // Empty pages still participate in the FP16 merge.
    for (unsigned start = 0; start < length; start += SEGMENT) {
        const bool last = length - start <= SEGMENT;
        const Segment span{start, last ? length - start : SEGMENT};
        const auto ahead_rows = length - start - span.length;
        const bool final_page = ahead_rows <= SEGMENT;
        const Segment ahead{start + SEGMENT, final_page ? ahead_rows : SEGMENT};
        if (leader) {
            const uint64_t address = ctx.variableMemSpaces[INPUT_COUNT] + start / GROUP_TOKENS;
            // Broadcast a page to the tiles in this core once for all eight query heads.
            if (ctx.tileId == 0) {
                const auto targets = cmd::physical_mask(cmd::TileMask{(1U << TILES) - 1}, ctx.tileId, ctx.corePhyId);
                const auto src     = cmd::GmLine::from_bytes(cmd::Bytes{address});
                cmd::GmDmaCmd::load(ctx.chipId, targets, src, cmd::SmWord{FLAGS}, signals::kInputLoadDone,
                                    FlagRows::Sm, FlagRows::Gm, FlagRows::Extent);
            }
            if (!start) {
                load_lanes<HISTORY>(ctx, span, last);
                sync::wait(done::KEY_LANES);
                for (unsigned i = 0; i < span.blocks(); ++i) {
                    query_key(ctx, i, span.blocks());
                }
            }
            exchange<false>(ctx, span.blocks());
            sync::wait(signals::kInputLoadDone);
            sync::wait(done::VALUE_LANES);
            device::barrier::rvWaitForAllCmd(ctx);
            if (!last) {
                // The transpose reads next-page K now, but PV still needs current-page V.
                load_lanes<HISTORY, WIDTH, true>(ctx, ahead, final_page);
                sync::wait(done::KEY_LANES);
            }
        }
        device::barrierForRVsInThisTile(ctx);
        mask_scores(ctx, span, last, length <= 2 * SEGMENT);
        device::barrierForRVsInThisTile(ctx);
        normalize<4, true>(ctx, span, last, ahead.blocks());
        if (leader) {
            device::barrier::rvWaitForAllCmd(ctx);
        }
        if (last) {
            device::barrierForRVsInThisTile(ctx);
            causal_mask(ctx, span.length);
            device::barrierForRVsInThisTile(ctx);
        }
        if (leader) {
            pack_probabilities_vp4(span.length);
            // Incoming columns reuse ROWS, still being read by peer packers.
            fence(ctx);
            exchange<true>(ctx, span.blocks());
            probability_value(ctx, start ? sm::NEXT_OUTPUT : sm::OUTPUT, span.length);
            if (!last) {
                const unsigned slot = final_page ? SEGMENT_WORDS : 0;
                split_lanes(ctx, sm::VALUES + slot, sm::VALUE_LANES, ahead.length, done::VALUE_LANES);
            }
            if (start) {
                merge(ctx);
                if (!last) {
                    advance(ctx);
                }
            }
        }
    }
    if (leader) {
        store_output(ctx);
    }
}
} // namespace tiiny::qsa_prefill

TK_KERNEL() {
    using namespace tiiny::qsa_prefill;
    static_assert(TIINY_NUM_INPUTS == INPUT_COUNT + 1 && TIINY_NCORE == 2);
    constexpr auto GM = device::GM_MEMSPACE_START;
    const auto old    = readScalarInGm(ctx, GM + OLD_LENGTH, 4, 0, false);
    if (ctx.compatVersion < 2 || ctx.numOfCores != 2 || old > HISTORY - QUERIES || old % QUERIES ||
        readScalarInGm(ctx, GM + NEW_LENGTH, 4, 0, false, device::nullopt, QUERIES) != QUERIES) {
        ctx.unsupported("QSA T256 requires two ECO2 cores and aligned appends");
        return;
    }
    if (ctx.hartId % 4 == 0) {
        append<HISTORY>(ctx, old);
    }
    device::barrierForTilesInThisCore(ctx, true);
    run(ctx, old + QUERIES);
    device::barrierForRVsInThisTile(ctx);
}
