#pragma once
#include "accumulate.h"
#include "shared.h"
#include "small_prefetch.h"
#include <tiiny/xh2/mem/transpose_issue.h>

namespace tiiny::moe::shared {
// Each core owns half the token rows for reduction and writeback, but half
// the channels for the three projections. No intermediate crosses GM.
template<typename Sm>
struct PairedStripe {
    using L                           = Layout;
    using Copy                        = cmd::SmDmaCmd;
    using VP                          = cmd::VectorCmd;
    static constexpr unsigned ROWS    = L::ROWS / Stripe::CORES;
    static constexpr unsigned WORDS   = ROWS * W::OUTPUT_WORDS;
    static constexpr unsigned INPUT   = Sm::window_input / L::WORD;
    static constexpr unsigned ACCUM   = Sm::window_accum / L::WORD;
    static constexpr unsigned PEER    = Sm::peer / L::WORD;
    static constexpr unsigned SIGMOID = Sm::shared_sigmoid / L::WORD;
    static constexpr unsigned LINES   = Sm::shared_sigmoid_lines / L::WORD;
    static constexpr unsigned GATE    = Sm::shared_gate_weights / L::WORD;
    static_assert(Stripe::CORES == 2 && ROWS == MAC_SCORE_LANES * W::TILES && ROWS == 32 * L::VPS);
    static_assert(PEER + WORDS <= SIGMOID && SIGMOID + ROWS * sizeof(uint16_t) / L::WORD <= LINES);
    static_assert(LINES + ROWS * MAC_SCORE_WORDS <= L::INPUT);
    static_assert(INPUT + L::ROWS * W::INPUT_WORDS <= ACCUM);
    static_assert(ACCUM + 2 * WORDS <= L::UP_WEIGHTS);
    static_assert(L::DOWN + 2 * WORDS <= ACCUM && L::DOWN + L::ROWS * L::SHARD / L::WORD <= INPUT);
    static_assert(GATE == L::DOWN_WEIGHTS + L::STEPS * expert::Slot);

    // Local completion does not guarantee the peer has consumed its signal.
    // Reserve a different pair for each exchange until both cores join.
    static_assert(signals::kReducePeerBase + Stripe::CORES <= signals::kProductPeerBase);
    static_assert(signals::kProductPeerBase + Stripe::CORES <= signals::kDownPeerBase);
    static_assert(signals::kDownPeerBase + Stripe::CORES <= signals::kParamLoadDone);

    template<unsigned Done>
    static TK_DEVICE_INLINE void exchange(Context &ctx, unsigned src, unsigned dst, uint64_t input, uint64_t output) {
        const unsigned bit = 2 * ctx.tileId + (ctx.corePhyId ^ 1U);
        const auto route   = Copy::route(1ULL << bit, 1ULL << ctx.chipId);
        const auto ctrl    = Copy::addresses(src, dst) | Copy::Local | Copy::Remote | (Done + ctx.coreId);
        dma::issueRowCopy(route, ctrl, output, input, Copy::row_buffers(src, dst));
        sync::waitAll<Done, Stripe::CORES>();
    }

    static TK_DEVICE_INLINE void reduce(Context &ctx, unsigned routed) {
        constexpr auto SHAPE = cmd::linearLayout(WORDS);
        exchange<signals::kReducePeerBase>(ctx, ACCUM + (1 - ctx.coreId) * WORDS, PEER, SHAPE, SHAPE);
        VP::binary<0>(VP::Add, routed, PEER, routed, SHAPE, SHAPE);
        VP::saturate<0>(routed, SHAPE, signals::kVectorReduceBase);
        sync::wait(signals::kVectorReduceBase);
    }

    static TK_DEVICE_INLINE void project(Context &ctx, const uint64_t *weights) {
        // The input stripe and SiLU table are still resident after routing.
        small::prefetch::load_shared<true, 4, false, GATE>(ctx, weights);
        device::barrier::alignCmdInThisCore(ctx);
        projection<L::ROWS, INPUT>(ctx, GATE, L::GATE);
        nl::applyInPlace(L::GATE, L::ROWS * L::PAIR_WORDS * L::WORD / 64, signals::kNlActivateDone);
        projection<L::ROWS, INPUT>(ctx, L::UP_WEIGHTS, L::UP);
        sync::wait(signals::kNlActivateDone);
        finish_product<L::ROWS>();

        // Interleave both 64-byte shards of each product before staging Down.
        constexpr unsigned SHARD = L::SHARD / L::WORD;
        constexpr auto SRC       = cmd::linearLayout(L::ROWS * SHARD);
        constexpr auto DST       = cmd::VectorLayout<1, L::ROWS, SHARD, W::PRODUCT_WORDS>::bits;
        const unsigned target    = L::INPUT + ctx.coreId * SHARD;
        // Retire the local read before the peer can send its Down output
        // back into the same SM range. The two copies fill disjoint columns.
        expert::copy(ctx, ctx.tileId, signals::kReduceLoadDone, L::DOWN, target, DST, SRC);
        sync::wait(signals::kReduceLoadDone);
        exchange<signals::kProductPeerBase>(ctx, L::DOWN, target, SRC, DST);
        device::barrier::alignCmdInThisCore(ctx);
        project_down<L::ROWS, L::INPUT, true>(ctx);

        // Exchange just the quadrant owned by the other core's output rows.
        constexpr unsigned COLS = W::OUTPUT_WORDS / Stripe::CORES;
        constexpr auto SHAPE    = cmd::VectorLayout<1, ROWS, COLS, W::OUTPUT_WORDS>::bits;
        const unsigned half     = L::DOWN + ctx.coreId * COLS + (1 - ctx.coreId) * WORDS;
        exchange<signals::kDownPeerBase>(ctx, half, half, SHAPE, SHAPE);
    }

    static TK_DEVICE_INLINE void expand_gate(Context &ctx, uint64_t work) {
        // The router stores two groups of 32 sigmoid values per tile. Read
        // one group per tile and replicate each scalar into a 64-byte VP line.
        constexpr unsigned LANES = MAC_SCORE_LANES, WORDS_PER_LINE = MAC_SCORE_WORDS;
        using Gate     = cmd::LocalDma<{.rows = W::TILES, .row_bytes = MAC_SCORE_BYTES, .pitch_bytes = Stripe::CORES * MAC_SCORE_BYTES}>;
        const auto src = work + Stripe::SHARED_GATE_OFFSET + ctx.coreId * MAC_SCORE_BYTES;
        cmd::LoadCmd<Gate>::issue(ctx, src, SIGMOID, signals::kReducePeerDone);
        sync::wait(signals::kReducePeerDone);
        constexpr auto CONTROL   = Copy::Fp16Layout | Copy::addresses(SIGMOID, LINES) | Copy::Local | signals::kTransposeDone;
        constexpr auto DST       = cmd::VectorLayout<W::TILES, LANES, WORDS_PER_LINE, WORDS_PER_LINE, LANES * WORDS_PER_LINE>::bits;
        constexpr auto BROADCAST = cmd::VectorLayout<W::TILES, LANES, WORDS_PER_LINE, 0, WORDS_PER_LINE>::bits;
        dma::issueTranspose(Copy::Transpose, CONTROL, DST, BROADCAST, 0, 0, 0, Copy::buffers(SIGMOID, LINES));
        sync::wait(signals::kTransposeDone);
    }

    template<unsigned Lane>
    static TK_DEVICE_INLINE void merge_rows(unsigned start, unsigned routed) {
        constexpr unsigned COUNT = ROWS / L::VPS;
        constexpr unsigned FIRST = Lane * COUNT;
        constexpr auto SHAPE     = cmd::linearLayout(COUNT * W::OUTPUT_WORDS);
        constexpr unsigned DONE  = signals::kVectorReduceBase + Lane;
        const unsigned src       = start + FIRST * W::OUTPUT_WORDS;
        const unsigned dst       = routed + FIRST * W::OUTPUT_WORDS;
        VP::binary<Lane>(VP::Mul, src, LINES + FIRST * MAC_SCORE_WORDS, src, mac_broadcast<false>(COUNT), mac_broadcast<true>(COUNT));
        VP::saturate<Lane>(src, SHAPE, DONE, false);
        VP::binary<Lane>(VP::Add, dst, src, dst, SHAPE, SHAPE);
        VP::saturate<Lane>(dst, SHAPE, DONE);
    }

    static TK_DEVICE inline void run(Context &ctx, const uint64_t *weights, uint64_t work, uint64_t output) {
        const unsigned routed = ACCUM + ctx.coreId * WORDS;
        reduce(ctx, routed);
        project(ctx, weights);
        expand_gate(ctx, work);
        const unsigned start = L::DOWN + ctx.coreId * WORDS;
        merge_rows<0>(start, routed);
        merge_rows<1>(start, routed);
        merge_rows<2>(start, routed);
        merge_rows<3>(start, routed);
        sync::waitAll<signals::kVectorReduceBase, L::VPS>();
        using Result   = cmd::LocalDma<{.rows = ROWS * (W::INPUT_CHANNELS / 128), .row_bytes = 64, .pitch_bytes = 256}>;
        const auto dst = output + ctx.coreId * Stripe::REDUCED_BYTES / Stripe::CORES + ctx.tileId * 64;
        cmd::StoreCmd<Result>::issue(ctx, routed, dst, signals::kStoreDone);
        sync::wait(signals::kStoreDone);
    }
};
} // namespace tiiny::moe::shared
