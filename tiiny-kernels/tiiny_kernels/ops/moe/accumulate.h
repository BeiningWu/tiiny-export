#pragma once
#include "routing_layout.h"
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/vector_cmd.h>

namespace tiiny::moe {
// A 32C FP16 output row has 512 elements per tile. Pitches are in units of 16 bytes.
constexpr unsigned MAC_ROW_BYTES    = RoutingLayout::OUTPUT_BYTES;
constexpr unsigned MAC_WORD_BYTES   = RoutingLayout::W4::SM_WORD_BYTES;
constexpr unsigned MAC_UNITS        = RoutingLayout::W4::OUTPUT_WORDS;
constexpr unsigned MAC_SCORE_LANES  = 32;
constexpr unsigned MAC_SCORE_BYTES  = MAC_SCORE_LANES * sizeof(uint16_t);
constexpr unsigned MAC_SCORE_WORDS  = MAC_SCORE_BYTES / MAC_WORD_BYTES;
constexpr unsigned MAC_MAX_BATCH    = PrefillLayout::STRIPE;
constexpr unsigned MAC_PARALLEL_MIN = 16;
constexpr unsigned MAC_MAX_ROWS     = 2048;
constexpr unsigned MAC_MAX_SPAN     = cmd::MAX_TENSOR_STRIDE / MAC_UNITS;
static_assert(MAC_ROW_BYTES % mem::kSmAlignBytes == 0 && mem::kSmAlignBytes % MAC_WORD_BYTES == 0);
static_assert(MAC_MAX_ROWS == MAC_MAX_SPAN + 1);
static_assert(MAC_MAX_ROWS * MAC_ROW_BYTES <= mem::kSmLimitBytes);
static_assert(MAC_PARALLEL_MIN >= RoutingLayout::RVS);
static_assert(MAC_SCORE_BYTES == mem::kSmAlignBytes && MAC_UNITS % MAC_SCORE_WORDS == 0);

// The scalar path has no SM operand. A restored carry also uses its original
// scalar probabilities because it skips the gather that produces score lines.
struct ScalarScores {
    static constexpr unsigned base = 0;
};

struct ScoreLines {
    unsigned base = 0;

    HDPL_KEYWORD_DEVICE constexpr bool valid(unsigned result, unsigned count) const {
        return base % MAC_SCORE_BYTES == 0 && uint64_t(base) + uint64_t(count) * MAC_SCORE_BYTES <= result;
    }
};

HDPL_KEYWORD_DEVICE constexpr uint64_t mac_layout(unsigned rows, unsigned gap) {
    // Keep the dynamic H=1 descriptor in 32-bit arithmetic until it joins the two 17-bit strides.
    // The general 4096-row encoder adds a third branch to each of the four VP loops on HDPL.
    const unsigned channel_bits = rows <= 16 ? cmd::channel_bits_for_width(1) : cmd::channel_bits_for_width(MAC_MAX_BATCH);
    const uint64_t shape        = cmd::tensor_shape(1, rows, MAC_UNITS, channel_bits);
    const unsigned pitch        = gap * MAC_UNITS;
    const unsigned span         = (rows - 1) * pitch + MAC_UNITS;
    return cmd::tensor_layout(shape, cmd::tensor_strides(pitch, span, cmd::Consecutive::Channels));
}

static_assert(mac_layout(1, 1) == cmd::VectorLayout<1, 1, MAC_UNITS, MAC_UNITS, MAC_UNITS>::bits);
static_assert(mac_layout(256, 1) == cmd::VectorLayout<1, 256, MAC_UNITS, MAC_UNITS, 256 * MAC_UNITS>::bits);

template<unsigned Window, unsigned Limit = MAC_MAX_BATCH>
TK_DEVICE_INLINE bool valid_mac_batch(
    unsigned result, unsigned accum, const uint16_t *indices, unsigned count, unsigned rows) {
    static_assert(Window > 0 && Window <= MAC_MAX_ROWS);
    if (count <= 1 || count > Limit || rows > Window || (result | accum) % mem::kSmAlignBytes ||
        uint64_t(result) + count * MAC_ROW_BYTES > accum || uint64_t(accum) + rows * MAC_ROW_BYTES > mem::kSmLimitBytes) {
        return false;
    }
    for (unsigned i = 0; i < count; ++i) {
        if (indices[i] >= rows || (i && indices[i - 1] >= indices[i])) {
            return false;
        }
    }
    return true;
}

// A staged line contains one FP16 score repeated over the 32 lanes.
// A zero W stride broadcasts it over the 16 vectors in a result row.
template<bool Scores>
HDPL_KEYWORD_DEVICE constexpr uint64_t mac_broadcast(unsigned rows) {
    constexpr auto width   = MAC_UNITS / MAC_SCORE_WORDS;
    constexpr auto strides = cmd::tensor_strides(Scores ? 0 : MAC_SCORE_WORDS, Scores ? MAC_SCORE_WORDS : MAC_UNITS,
                                                 cmd::Consecutive::Channels);
    return cmd::tensor_layout(cmd::tensor_shape(rows, width, MAC_SCORE_WORDS, 8, 8), strides);
}

// Source rows are consecutive and destination rows unique. Each VP executes its own
// multiply, FP16 saturation, add and FP16 saturation in FIFO order.
template<unsigned Window, unsigned Unit, bool SyncEach>
TK_DEVICE_INLINE void issue_mac_chunk(
    unsigned result, unsigned accum, const uint16_t *indices, const uint16_t *probs, unsigned count, unsigned lines = 0) {
    using VP                = cmd::VectorCmd;
    constexpr unsigned DONE = signals::kVectorReduceBase + Unit;
    constexpr uint64_t STEP = SyncEach ? VP::Sync | DONE : 0;
    constexpr uint64_t ONE  = cmd::linearLayout(MAC_UNITS);
    static_assert(Unit < RoutingLayout::RVS && DONE < signals::kInputLoadDone);
    if (!SyncEach && lines) {
        const auto src = result / MAC_WORD_BYTES;
        VP::binary<Unit>(VP::Mul, src, lines / MAC_WORD_BYTES, src,
                         mac_broadcast<false>(count), mac_broadcast<true>(count));
    } else {
        for (unsigned i = 0; i < count; ++i) {
            const uint64_t addr = result / MAC_WORD_BYTES + i * MAC_UNITS;
            VP::scaleScalar<Unit>(addr, addr, probs[i], ONE, STEP);
            if constexpr (SyncEach) {
                sync::wait(DONE);
            }
        }
    }
    const auto convert = [](unsigned addr, uint64_t shape, bool last) {
        VP::saturate<Unit>(addr, shape, DONE, SyncEach || last);
        if constexpr (SyncEach) {
            sync::wait(DONE);
        }
    };
    convert(result / MAC_WORD_BYTES, mac_layout(count, 1), false);

    // One affine run per ADD and conversion. Both operations skip all unselected rows.
    for (unsigned start = 0; start < count;) {
        const unsigned src = result / MAC_WORD_BYTES + start * MAC_UNITS;
        const unsigned dst = accum / MAC_WORD_BYTES + indices[start] * MAC_UNITS;
        const unsigned gap = start + 1 == count ? 1 : indices[start + 1] - indices[start];
        unsigned end       = start + 1;
        while (end < count && unsigned(indices[end] - indices[end - 1]) == gap) {
            ++end;
        }
        // A run from row 0 through 2047 fits the window but overflows the 17-bit span.
        if constexpr (Window > MAC_MAX_SPAN) {
            if (unsigned(indices[end - 1] - indices[start]) >= MAC_MAX_SPAN) {
                --end;
            }
        }
        const auto dest = mac_layout(end - start, Window > MAC_MAX_SPAN && end - start == 1 ? 1 : gap);
        VP::binary<Unit>(VP::Add, dst, src, dst, dest, mac_layout(end - start, 1), VP::FP16, STEP);
        if constexpr (SyncEach) {
            sync::wait(DONE);
        }
        convert(dst, dest, end == count);
        start = end;
    }
}

// Only the command issuer checks this expert's rows. A false return leaves both buffers untouched.
template<unsigned Window = MAC_MAX_ROWS>
HDPL_KEYWORD_DEVICE inline bool try_batch_mac(Context &ctx, unsigned result, unsigned accum, const uint16_t *indices,
                                              const uint16_t *probs, unsigned count, unsigned rows) {
    if (ctx.hartId % RoutingLayout::RVS != 0) {
        return true;
    }
    if (!valid_mac_batch<Window>(result, accum, indices, count, rows)) {
        return false;
    }
    issue_mac_chunk<Window, 0, true>(result, accum, indices, probs, count);
    return true;
}

// Collective on four RVs with identical indices, probabilities and counts. All
// validate the entire batch before entering a barrier or writing either buffer.
template<unsigned Window = MAC_MAX_ROWS, unsigned Limit = MAC_MAX_BATCH, typename Scores = ScalarScores>
HDPL_KEYWORD_DEVICE inline bool try_parallel_mac(Context &ctx, unsigned result, unsigned accum,
                                                 const uint16_t *indices, const uint16_t *probs,
                                                 unsigned count, unsigned rows, Scores scores = {}) {
    // The collective may exceed one VP's 256-row width. Each contiguous shard must still fit.
    static_assert(Limit >= MAC_MAX_BATCH && Limit <= RoutingLayout::RVS * MAC_MAX_BATCH);
    if (count < MAC_PARALLEL_MIN) {
        return try_batch_mac<Window>(ctx, result, accum, indices, probs, count, rows);
    }
    if (!valid_mac_batch<Window, Limit>(result, accum, indices, count, rows) ||
        (scores.base && !ScoreLines{scores.base}.valid(result, count))) {
        return false;
    }

    // RV0 completed Down (or issued the carry load) and has consumed the
    // projector's kVectorReduceBase signal. Make both effects visible before reusing it.
    device::waitForAllLaunchedSyncCmdDone(ctx);
    device::barrierForRVsInThisTile(ctx);
    const unsigned rv    = ctx.hartId % RoutingLayout::RVS;
    const unsigned begin = count * rv / RoutingLayout::RVS;
    const unsigned n     = count * (rv + 1) / RoutingLayout::RVS - begin;
    const unsigned src   = result + begin * MAC_ROW_BYTES;
    indices += begin;
    probs += begin;
    const unsigned staged = scores.base ? scores.base + MAC_SCORE_BYTES * begin : 0;
    switch (rv) {
    case 0:
        issue_mac_chunk<Window, 0, false>(src, accum, indices, probs, n, staged);
        break;
    case 1:
        issue_mac_chunk<Window, 1, false>(src, accum, indices, probs, n, staged);
        break;
    case 2:
        issue_mac_chunk<Window, 2, false>(src, accum, indices, probs, n, staged);
        break;
    case 3:
        issue_mac_chunk<Window, 3, false>(src, accum, indices, probs, n, staged);
        break;
    }

    // Drain the RV issue queues before RV0 queues the four SYNCs. The caller
    // must complete them and rendezvous all RVs before either SM buffer is reused.
    device::barrierForRVsInThisTile(ctx);
    if (rv == 0) {
        sync::waitAll<signals::kVectorReduceBase, RoutingLayout::RVS>();
    }
    return true;
}
} // namespace tiiny::moe
