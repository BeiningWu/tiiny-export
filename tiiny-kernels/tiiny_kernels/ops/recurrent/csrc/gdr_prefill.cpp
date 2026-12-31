#include <tiiny/entry.h>
#include <tiiny/xh2/core/nl_table.h>
#include <tiiny/xh2/core/lookup.h>
#include "gdr_prefill_config_gen.h"
#include "gdr_inverse.h"
#include "gdr_query_key.h"

namespace tiiny::gdr::prefill {
static_assert(TIINY_NCORE == 2);
constexpr unsigned CHUNK  = 64;
constexpr unsigned WIDTH  = 128;
constexpr unsigned HEADS  = 4;
constexpr unsigned PARTS  = HEAD_ROWS / CHUNK;
constexpr unsigned CHUNKS = HEADS * PARTS;
// FP16 regions are addressed in 16-byte words. Each scalar factor is broadcast to 32 lanes.
constexpr unsigned PAGE          = CHUNK * WIDTH / 8;
constexpr unsigned SCORE         = CHUNK * CHUNK / 8;
constexpr unsigned HEAD          = PARTS * PAGE;
constexpr unsigned HISTORY       = WIDTH * WIDTH / 8;
constexpr unsigned GATES         = HEAD_ROWS / 8;
constexpr unsigned LINE          = CHUNK / 8;
constexpr unsigned SCALE         = CHUNK * 4;
constexpr unsigned VALUE         = Sm::value / 16;
constexpr unsigned DECAY         = Sm::decay / 16;
constexpr unsigned BETA          = Sm::beta / 16;
constexpr unsigned GATE          = Sm::cumulative / 16;
constexpr unsigned STRICT        = Sm::strict / 16;
constexpr unsigned INCLUSIVE     = Sm::inclusive / 16;
constexpr unsigned STATE         = Sm::state / 16;
constexpr unsigned RESULT        = Sm::result / 16;
constexpr unsigned LOWER         = Sm::lower / 16;
constexpr unsigned INTRA         = Sm::intra / 16;
constexpr unsigned BETA_KEY      = Sm::beta_key / 16;
constexpr unsigned INVERSE_RHS   = Sm::inverse_rhs / 16;
constexpr unsigned INVERSE_STAGE = Sm::distributed_inverse / 16;
constexpr unsigned GATE_ROWS     = Sm::gate_rows / 16;
constexpr unsigned BETA_ROWS     = Sm::beta_rows / 16;
constexpr unsigned LAST_ROW      = Sm::last_row / 16;
constexpr unsigned LHS           = Sm::lhs / 16;
constexpr unsigned VALUES        = Sm::values / 16;
constexpr unsigned CROSS         = Sm::cross / 16;
constexpr unsigned PREVIOUS      = Sm::previous / 16;
constexpr unsigned DECAYED_STATE = Sm::decayed_state / 16;
constexpr unsigned IO            = 154; // 22 input DMA commands, reused only after all have completed.
constexpr unsigned UPDATE        = done::UPDATE;
constexpr unsigned VECTOR        = signals::kVectorReduceBase;
constexpr unsigned EXP           = signals::kNlActivateDone;

// The height-split input holds four 32-row slices, with one byte per packed HMFP8 element.
constexpr unsigned INVERSE_WORDS = WIDTH * WIDTH / 16;
static_assert(2 * CHUNK == WIDTH);
static_assert((INVERSE_STAGE + INVERSE_WORDS) * 16 == Sm::distributed_inverse_end);
static_assert((INVERSE_RHS + 2 * CHUNKS * PAGE) * 16 == Sm::inverse_rhs_end);

TK_DEVICE_INLINE unsigned tile_head(Context &ctx, unsigned index) {
    return ctx.coreId * 16 + 4 * index + ctx.tileId;
}

template<unsigned Words>
TK_DEVICE_INLINE void load(Context &ctx, unsigned slot, unsigned head, unsigned dst, unsigned signal) {
    using Read = LoadCmd<LinearDma<Words * 16>>;
    Read::issue(ctx, ctx.variableMemSpaces[slot] + head * (Words * 16), dst, signal);
}

// Four causal windows per head share the same 259 rows. Read each head's
// three-row prefix before updating that same head in GM.
template<typename Config>
struct CausalInput {
    using Layout                   = typename Config::Sm;
    using Ports                    = typename Config::PortSlots;
    static constexpr unsigned TAPS = 4, PAST = TAPS - 1, ROW_WORDS = WIDTH / 8;
    static constexpr unsigned FILTER_WORDS = TAPS * ROW_WORDS;
    static constexpr unsigned STREAM_WORDS = (HEAD_ROWS + PAST) * ROW_WORDS;
    static constexpr unsigned STREAM = Layout::stream / 16, FILTER = Layout::filter / 16;
    static constexpr unsigned MIXED = Layout::mixed / 16, PRODUCTS = Layout::tap / 16;
    static constexpr unsigned INPUT = 220, HISTORY_DONE = INPUT + 3 * 2 * HEADS;
    static constexpr unsigned FILTER_DONE = HISTORY_DONE + 2 * HEADS;
    static constexpr unsigned ACTIVATED   = FILTER_DONE + HEADS;
    static_assert(ACTIVATED + 1 < signals::kIndicatorCount);
    static_assert(HEADS == 4);

    template<unsigned Rows>
    using StripeDma = LocalDma<{.rows = Rows, .row_bytes = WIDTH * 2, .pitch_bytes = 8192 * 2}>;

    static TK_DEVICE_INLINE unsigned offset(Context &ctx, unsigned i) {
        const unsigned h    = tile_head(ctx, i % HEADS);
        const unsigned head = i < HEADS ? h / 2 + (ctx.tileId % 2) * 16 : 32 + h;
        return head * WIDTH * 2;
    }

    static TK_DEVICE_INLINE void load_stream(Context &ctx, unsigned i) {
        const unsigned col   = offset(ctx, i);
        const auto *ports    = ctx.variableMemSpaces;
        const unsigned dst   = STREAM + i * STREAM_WORDS;
        const unsigned ready = INPUT + 3 * i;
        LoadCmd<StripeDma<PAST>>::issue(ctx, ports[Ports::History] + col, dst, ready);
        LoadCmd<StripeDma<TAPS>>::issue(ctx, ports[Ports::Filter] + col, FILTER + i * FILTER_WORDS, ready + 1);
        LoadCmd<StripeDma<HEAD_ROWS>>::issue(ctx, ports[Ports::Hidden] + col, dst + PAST * ROW_WORDS, ready + 2);
    }

    template<unsigned VP, unsigned Start, unsigned Step>
    static TK_DEVICE_INLINE void filter_step() {
        constexpr unsigned index = VP + Start;
        constexpr unsigned tmp   = PRODUCTS + VP * TAPS * HEAD;
        if constexpr (Step < 2) {
            // D3 advances the input by one row per tap, while the four
            // products are disjoint. Saturate the whole slab before adding.
            constexpr auto STACK = TensorLayout<TAPS, HEAD_ROWS, ROW_WORDS, ROW_WORDS, HEAD>::bits;
            if constexpr (Step == 0) {
                constexpr auto WINDOWS = TensorLayout<TAPS, HEAD_ROWS, ROW_WORDS, ROW_WORDS, ROW_WORDS>::bits;
                constexpr auto WEIGHTS = TensorLayout<TAPS, HEAD_ROWS, ROW_WORDS, 0, ROW_WORDS>::bits;
                sync::waitAll<INPUT + 3 * index, 3>();
                V::binary_strided<VP>(V::Mul, STREAM + index * STREAM_WORDS, FILTER + index * FILTER_WORDS, tmp,
                                      STACK, WINDOWS, WEIGHTS);
            } else {
                V::saturate<VP>(tmp, STACK, 0, false);
            }
        } else {
            constexpr auto MATRIX  = TensorLayout<1, HEAD_ROWS, ROW_WORDS, ROW_WORDS>::bits;
            constexpr unsigned tap = Step / 2, out = MIXED + index * HEAD;
            if constexpr (Step % 2 == 0) {
                V::binary<VP>(V::Add, tap == 1 ? tmp : out, tmp + tap * HEAD, out, MATRIX, MATRIX);
            } else {
                V::saturate<VP>(out, MATRIX, FILTER_DONE + VP, tap == TAPS - 1);
            }
        }
    }

    template<unsigned Start, unsigned Step = 0>
    static TK_DEVICE_INLINE void filter() {
        filter_step<0, Start, Step>();
        filter_step<1, Start, Step>();
        filter_step<2, Start, Step>();
        filter_step<3, Start, Step>();
        if constexpr (Step + 1 < 2 * TAPS) {
            filter<Start, Step + 1>();
        }
    }

    template<unsigned Start>
    static TK_DEVICE_INLINE void launch(Context &ctx) {
        filter<Start>();
        // Read-only overlap with VP. Save the last three raw (unactivated) rows.
        for (unsigned i = Start; i < Start + HEADS; ++i) {
            const unsigned col = offset(ctx, i);
            StoreCmd<StripeDma<PAST>>::issue(ctx, STREAM + i * STREAM_WORDS + HEAD,
                                             ctx.variableMemSpaces[Ports::History] + col, HISTORY_DONE + i);
        }
    }

    static TK_DEVICE_INLINE void inputs(Context &ctx) {
        const auto tables = ctx.getMemSpaceBuffer(nl::kLutMemSpace, 0);
        nl::loadTable<LutSlot::LUT1>(ctx, tables + 2 * Config::TableBytes);
        for (unsigned i = 0; i < 2 * HEADS; ++i) {
            load_stream(ctx, i);
        }
        zero_bias<0>(ctx);
        zero_bias<1>(ctx);
        launch<0>(ctx);
        sync::wait(signals::kNlTableDone);
        nl::loadTable(ctx);
        for (unsigned j = 0; j < HEADS; ++j) {
            const unsigned h      = tile_head(ctx, j);
            const unsigned signal = IO + j * 3;
            load<GATES>(ctx, Ports::Beta, h, BETA + j * GATES, signal);
            load<GATES>(ctx, Ports::LogDecay, h, GATE + j * GATES, signal + 1);
            load<HISTORY>(ctx, Ports::State, h, STATE + j * HISTORY, signal + 2);
        }
        load<SCORE>(ctx, Ports::Inclusive, 0, INCLUSIVE, IO + 12);
        load<SCORE>(ctx, Ports::NegativeStrict, 0, STRICT, IO + 13);
        sync::waitAll<FILTER_DONE, HEADS>();
        nl::apply<LutSlot::LUT1>(MIXED, QK_RAW, HEADS * HEAD / 4, ACTIVATED);
        launch<HEADS>(ctx);
        sync::waitAll<FILTER_DONE, HEADS>();
        nl::apply<LutSlot::LUT1>(MIXED + HEADS * HEAD, VALUE, HEADS * HEAD / 4, ACTIVATED + 1);
        sync::waitAll<HISTORY_DONE, 2 * HEADS>();
        sync::waitAll<IO, 14>();
        // V activation overlaps the Q/K sum of squares. The scan waits for it before scores.
        sync::wait(ACTIVATED);
    }
};

TK_DEVICE_INLINE void load_hidden(Context &ctx, unsigned head, unsigned dst, unsigned signal) {
    using Desc = LocalDma<{.rows = HEAD_ROWS, .row_bytes = WIDTH * 2, .pitch_bytes = 8192 * 2}>;
    LoadCmd<Desc>::issue(ctx, ctx.variableMemSpaces[Slots::Hidden] + head * WIDTH * 2, dst, signal);
}

TK_DEVICE void inputs(Context &ctx) {
    if constexpr (gen::Config::Convolution) {
        CausalInput<gen::Config>::inputs(ctx);
        return;
    }
    for (unsigned j = 0; j < HEADS; ++j) {
        const unsigned h      = tile_head(ctx, j);
        const unsigned qk     = h / 2 + (ctx.tileId % 2) * 16;
        const unsigned signal = IO + j * 5;
        load_hidden(ctx, qk, QK_RAW + j * HEAD, signal);
        load_hidden(ctx, 32 + h, VALUE + j * HEAD, signal + 1);
        load<GATES>(ctx, Slots::Beta, h, BETA + j * GATES, signal + 2);
        load<GATES>(ctx, Slots::LogDecay, h, GATE + j * GATES, signal + 3);
        load<HISTORY>(ctx, Slots::State, h, STATE + j * HISTORY, signal + 4);
    }
    load<SCORE>(ctx, Slots::Inclusive, 0, INCLUSIVE, IO + 20);
    load<SCORE>(ctx, Slots::NegativeStrict, 0, STRICT, IO + 21);
    nl::loadTable(ctx);
    zero_bias<0>(ctx);
    zero_bias<1>(ctx);
    sync::waitAll<IO, 22>();
}

TK_DEVICE_INLINE void expand_line(unsigned src, unsigned dst, unsigned signal) {
    constexpr auto IN = TensorLayout<2, 32, 4, 0, 4>::bits;
    dma::issueTranspose(C::Transpose, C::addresses(src, dst) | C::Fp16Layout | C::Local | signal,
                        linearLayout(SCALE), IN, 0, 0, 0, C::buffers(src, dst));
}

template<unsigned VP>
TK_DEVICE_INLINE void scale(unsigned src, unsigned rhs, unsigned dst, unsigned signal = 0) {
    constexpr auto MATRIX = TensorLayout<CHUNK, 4, 4, 4, 16>::bits;
    constexpr auto ROWS   = TensorLayout<CHUNK, 4, 4, 0, 4>::bits;
    V::binary<VP>(V::Mul, src, rhs, dst, MATRIX, ROWS, V::FP16, signal);
}

// Mask the differences before the exponential to avoid positive overflow above the diagonal.
// Mask again afterwards because exp(0) is one.
template<unsigned VP, bool Post>
TK_DEVICE_INLINE void decay_step(unsigned i) {
    const unsigned d      = DECAY + i * SCORE;
    constexpr auto MATRIX = TensorLayout<1, CHUNK, LINE, LINE>::bits;
    constexpr auto COLUMN = TensorLayout<CHUNK, 2, 4, 0, 4>::bits;
    constexpr auto ROW    = TensorLayout<1, CHUNK, LINE, 0>::bits;
    if constexpr (!Post) {
        V::binary_strided<VP>(V::Sub, GATE_ROWS + i * SCALE, GATE + i * LINE, d, MATRIX, COLUMN, ROW);
    }
    const auto signal = i >= CHUNKS - 4 ? V::Sync | (VECTOR + VP) : 0;
    V::binary<VP>(V::Mul, d, INCLUSIVE, d, MATRIX, MATRIX, V::FP16, signal);
}

template<bool Post>
TK_DEVICE_INLINE void decay_mask() {
    for (unsigned i = 0; i < CHUNKS; i += 4) {
        decay_step<0, Post>(i);
        decay_step<1, Post>(i + 1);
        decay_step<2, Post>(i + 2);
        decay_step<3, Post>(i + 3);
    }
    sync::waitAll<VECTOR, 4>();
}

template<unsigned VP>
TK_DEVICE_INLINE void prepare(unsigned i) {
    const unsigned b = BETA_ROWS + i * SCALE, g = GATE_ROWS + i * SCALE;
    scale<VP>(KEY + i * PAGE, b, BETA_KEY + i * PAGE);
    scale<VP>(VALUE + i * PAGE, b, INVERSE_RHS + 2 * i * PAGE);
    scale<VP>(BETA_KEY + i * PAGE, g, INVERSE_RHS + (2 * i + 1) * PAGE, V::Sync | (VECTOR + VP));
}

TK_DEVICE void scores(Context &ctx) {
    for (unsigned i = 0; i < CHUNKS; ++i) {
        expand_line(GATE + i * LINE, GATE_ROWS + i * SCALE, IO + i);
    }
    sync::waitAll<IO, CHUNKS>();
    decay_mask<false>();
    sync::wait(signals::kNlTableDone);
    nl::applyInPlace(GATE, CHUNKS * LINE / 4, EXP);
    nl::applyInPlace(DECAY, CHUNKS * SCORE / 4, EXP + 1);
    sync::waitAll<EXP, 2>();
    decay_mask<true>();
    for (unsigned j = 0; j < CHUNKS; j += 4) {
        for (unsigned n = 0; n < 4; ++n) {
            const unsigned i = j + n;
            expand_line(BETA + i * LINE, BETA_ROWS + i * SCALE, IO + 2 * n);
            expand_line(GATE + i * LINE, GATE_ROWS + i * SCALE, IO + 2 * n + 1);
        }
        sync::waitAll<IO, 8>();
        prepare<0>(j);
        prepare<1>(j + 1);
        prepare<2>(j + 2);
        prepare<3>(j + 3);
        sync::waitAll<VECTOR, 4>();
    }
    // TE writes OUT. VP consumes the previous result in VALUES before the next exchange.
    for (unsigned i = 0; i <= CHUNKS; ++i) {
        if (i < CHUNKS) {
            const unsigned p = i * PAGE;
            pack_lhs<128, 128>({QUERY + p, BETA_KEY + p});
            pack_rhs<64, 128>(KEY_RHS + p);
            stage_rhs<64, 128>(ctx);
            issue_product<128, 64, 128>(ctx);
        }
        if (i != 0) {
            const unsigned d     = (i - 1) * SCORE;
            constexpr auto SHAPE = TensorLayout<1, CHUNK, LINE, LINE>::bits;
            V::binary<0>(V::Mul, VALUES, DECAY + d, INTRA + d, SHAPE, SHAPE, V::FP16, V::Sync | UPDATE);
            V::binary<1>(V::Mul, VALUES + SCORE, DECAY + d, LOWER + d, SHAPE, SHAPE);
            V::binary<1>(V::Mul, LOWER + d, STRICT, LOWER + d, SHAPE, SHAPE, V::FP16, V::Sync | (UPDATE + 1));
            sync::waitAll<UPDATE, 2>();
        }
        if (i < CHUNKS) {
            read_product<128, 64>(ctx, VALUES);
        }
    }
}

template<unsigned VP, unsigned Rows>
TK_DEVICE_INLINE void combine(unsigned op, unsigned src, unsigned rhs, unsigned dst) {
    constexpr auto MATRIX = TensorLayout<1, Rows, 16, 16>::bits;
    V::binary<VP>(op, src, rhs, dst, MATRIX, MATRIX, V::FP16, V::Sync | (UPDATE + VP));
}

TK_DEVICE void advance(Context &ctx, unsigned i) {
    const unsigned p = i * PAGE, d = i * SCORE;
    const unsigned state = STATE + (i / PARTS) * HISTORY;
    const unsigned g     = GATE_ROWS + i * SCALE;
    // diag(A, A) @ [beta * V; decayed beta * K] needs one TE and one return for both products.
    // WB0 holds this chunk. Stage state in WB1 while the inverse product runs.
    pack_lhs<64, 64>({LOWER + d, LOWER + d + SCORE / 2});
    sync::waitAll<done::PACK + 1, 2>();
    exchange<64, 64, Exchange::Diagonal>(ctx, LEFT, INVERSE_STAGE);
    launch_product<128, 128, 128, 0, INVERSE_STAGE>(ctx);
    scale<0>(QUERY + p, g, VALUES, V::Sync | UPDATE);
    expand_line(DECAY + d + (CHUNK - 1) * LINE, LAST_ROW, UPDATE + 1);
    sync::wait(UPDATE + 1);
    scale<1>(KEY + p, LAST_ROW, CROSS, V::Sync | (UPDATE + 1));
    pack_rhs<128, 128>(state);
    stage_rhs<128, 128, 1>(ctx);

    sync::waitAll<UPDATE, 2>();
    read_product<128, 128>(ctx, LHS);

    // [Kcum; Q * exp(G)] @ state produces both the correction and the previous readout.
    pack_lhs<128, 128>({LHS + PAGE, VALUES});
    issue_product<128, 128, 128, 1>(ctx);
    constexpr auto MATRIX    = TensorLayout<1, HISTORY / 4, 4, 4>::bits;
    constexpr auto BROADCAST = TensorLayout<1, HISTORY / 4, 4, 0>::bits;
    V::binary<1>(V::Mul, state, g + (CHUNK - 1) * 4, DECAYED_STATE,
                 MATRIX, BROADCAST, V::FP16, V::Sync | (UPDATE + 1));
    // Reuse CROSS for the final TE return only after packing the transposed rows.
    transpose<64, 128>(CROSS, CROSS + PAGE);
    read_product<128, 128>(ctx, PREVIOUS);
    combine<0, CHUNK>(V::Sub, LHS, PREVIOUS, VALUES);
    sync::waitAll<UPDATE, 2>();

    // [intra; Kres.T] @ Vnew produces the local readout and the state increment.
    pack_lhs<192, 64>({INTRA + d, CROSS + PAGE});
    pack_rhs<128, 64>(VALUES);
    stage_rhs<128, 64, 1>(ctx);
    issue_product<192, 128, 64, 1>(ctx);
    if (i + 1 < CHUNKS) {
        // The update reads WB1. Prefetch the next paired RHS into WB0.
        pack_rhs<128, 128>(INVERSE_RHS + 2 * (p + PAGE));
        stage_rhs<128, 128, 0>(ctx);
    }
    read_product<192, 128>(ctx, CROSS);
    combine<0, CHUNK>(V::Add, PREVIOUS + PAGE, CROSS, RESULT + p);
    combine<1, WIDTH>(V::Add, DECAYED_STATE, CROSS + PAGE, state);
    sync::waitAll<UPDATE, 2>();
}

using HeadDma = LocalDma<{.rows = HEAD_ROWS, .row_bytes = WIDTH * 2, .pitch_bytes = 4096 * 2}>;

template<typename Config>
struct Readout {
    using Layout = typename Config::Sm;
    using Ports  = typename Config::PortSlots;

    struct Scratch {
        static constexpr unsigned sum     = Layout::out_sum;
        static constexpr unsigned factor  = Layout::out_factor;
        static constexpr unsigned maximum = Layout::out_maximum;
    };

    using OutputNorm               = HeadNorm<Scratch, Sm::result, false>;
    static constexpr unsigned LOAD = signals::kGatherBase;

    static TK_DEVICE_INLINE void load_gate(Context &ctx) {
        // The exponential LUT and the duplicated K heads are no longer in use.
        const auto tables = ctx.getMemSpaceBuffer(nl::kLutMemSpace, 0);
        nl::loadTable(ctx, tables + Config::TableBytes);
        load<WIDTH / 8>(ctx, Ports::Weight, 0, Layout::weight / 16, signals::kParamLoadDone);
        for (unsigned j = 0; j < HEADS; ++j) {
            const unsigned h = tile_head(ctx, j);
            LoadCmd<HeadDma>::issue(ctx, ctx.variableMemSpaces[Ports::Gate] + h * WIDTH * 2,
                                    Layout::gate / 16 + j * HEAD, LOAD + j);
        }
    }

    static TK_DEVICE_INLINE void activate_gate() {
        sync::wait(signals::kNlTableDone);
        sync::waitAll<LOAD, HEADS>();
        nl::applyInPlace(Layout::gate / 16, HEADS * HEAD / 4, signals::kNlActivateDone);
    }

    static TK_DEVICE void apply(Context &ctx, unsigned rv) {
        if (rv == 0) {
            OutputNorm::template sum_squares<true>();
            sync::wait(signals::kNlActivateDone);
            sync::wait(signals::kParamLoadDone);
        }
        OutputNorm::template finish<true>(ctx, rv);
        if (rv == 0) {
            OutputNorm::template apply_gate<Layout::gate, Layout::weight>();
        }
    }
};

TK_DEVICE_INLINE void store_state(Context &ctx) {
    for (unsigned j = 0; j < HEADS; ++j) {
        const unsigned h = tile_head(ctx, j);
        StoreCmd<LinearDma<HISTORY * 16>>::issue(ctx, STATE + j * HISTORY,
                                                 ctx.variableMemSpaces[Slots::State] + h * HISTORY * 16, IO + 2 * j + 1);
    }
}

TK_DEVICE_INLINE void outputs(Context &ctx) {
    for (unsigned j = 0; j < HEADS; ++j) {
        const unsigned h = tile_head(ctx, j);
        StoreCmd<HeadDma>::issue(ctx, RESULT + j * HEAD, ctx.variableMemSpaces[Slots::Output] + h * WIDTH * 2, IO + j * 2);
    }
    sync::waitAll<IO, HEADS * 2>();
}

template<typename Config>
TK_DEVICE_INLINE void run(Context &ctx) {
    const unsigned rv = ctx.hartId % 4;
    if (rv == 0) {
        inputs(ctx);
    }
    normalize_qk(ctx);
    if (rv == 0) {
        if constexpr (Config::Convolution) {
            sync::wait(CausalInput<Config>::ACTIVATED + 1);
        }
        scores(ctx);
        if constexpr (Config::Gated) {
            Readout<Config>::load_gate(ctx);
        }
        device::barrier::rvWaitForSyncCmdDone(ctx);
    }
    device::barrierForRVsInThisTile(ctx);
    for (unsigned i = rv; i < CHUNKS; i += 4) {
        tril::invert(Sm::lower + i * SCORE * 16);
    }
    device::barrier::rvWaitForRvvDone(ctx);
    device::barrierForRVsInThisTile(ctx);
    if (rv == 0) {
        if constexpr (Config::Gated) {
            Readout<Config>::activate_gate();
        }
        // Peers overwrite both diagonal blocks for every chunk. Clear off-diagonal
        // bytes only once, then wait for every tile before any remote write.
        V::clear_bytes<3>(INVERSE_STAGE, linearLayout(INVERSE_WORDS), UPDATE + 3);
        sync::wait(UPDATE + 3);
        sync::command_barrier_4t(ctx);
        pack_rhs<128, 128>(INVERSE_RHS);
        stage_rhs<128, 128, 0>(ctx);
        for (unsigned i = 0; i < CHUNKS; ++i) {
            advance(ctx, i);
        }
        store_state(ctx);
    }
    if constexpr (Config::Gated) {
        Readout<Config>::apply(ctx, rv);
    }
    if (rv == 0) {
        outputs(ctx);
    }
}

} // namespace tiiny::gdr::prefill

TK_KERNEL() {
    tiiny::gdr::prefill::run<tiiny::gdr::gen::Config>(ctx);
}
