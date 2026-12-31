#pragma once
#include "selection.h"
#include "routes.h"
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/isa/gm_dma.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

namespace tiiny::qsa_select {
inline namespace TIINY_ENTRY {
constexpr unsigned ROWS        = 256;
constexpr unsigned CORES       = TILES / CORE_TILES;
constexpr unsigned PER_CORE    = ROWS / CORES;
constexpr unsigned TILE_ROWS   = ROWS / TILES;
constexpr unsigned PANEL       = 256;
constexpr unsigned BLOCK       = PANEL / 2;
constexpr unsigned TILE_KEYS   = BLOCK / CORE_TILES;
constexpr unsigned BLOCK_WORDS = TILE_KEYS * ROW_BYTES / WORD;
constexpr unsigned HALF_BLOCK  = BLOCK_WORDS / 2;
constexpr unsigned LINE        = mem::kSmAlignBytes / WORD;
constexpr unsigned DOT_BYTES   = ScoreConfig::Half ? sizeof(float16_t) : sizeof(float);
constexpr unsigned DOT_WORDS   = GROUPS / CORE_TILES * DOT_BYTES / WORD;
constexpr unsigned HEAD_WORDS  = PER_CORE * DOT_WORDS;
static_assert(WIDTH == 128 && HEADS == 4 && CORE_TILES == 4 && ROW_BYTES == 256);
static_assert(GROUPS % PANEL == 0 && ROWS % GROUP == 0 && (ROWS / GROUP) % TILE_KEYS == 0);

// Per-tile addresses are 16-byte words. The four dot-product shards and
// the gathered rows span the same number of bytes, with different axes.
namespace sm {
constexpr unsigned Q_PAIR     = HEADS * PER_CORE * 2 * LINE;
constexpr unsigned KEYS       = GROUPS / BLOCK * BLOCK_WORDS;
constexpr unsigned QUERIES    = 0;
constexpr unsigned PAIRED     = QUERIES + Q_PAIR;
constexpr unsigned QUERY      = PAIRED + Q_PAIR;
constexpr unsigned RAW_KEYS   = QUERY + Q_PAIR / 2;
constexpr unsigned PACKED     = RAW_KEYS + KEYS;
constexpr unsigned TRANSPOSED = PACKED + KEYS;
constexpr unsigned LANES      = TRANSPOSED + KEYS;
constexpr unsigned ZERO       = LANES + KEYS;
constexpr unsigned DOT        = ZERO + 2 * LINE;
constexpr unsigned GATHERED   = DOT + HEADS * HEAD_WORDS;
constexpr unsigned SCORES     = GATHERED + HEADS * HEAD_WORDS;
constexpr unsigned FLAGS      = SCORES + HEAD_WORDS;

// After the exchange, the first DOT shard holds each FP32 score's high 16 bits.
constexpr unsigned UPPER = DOT;
static_assert(TILE_ROWS * GROUPS * sizeof(uint16_t) <= HEAD_WORDS * WORD);
constexpr mem::SmRange REGIONS[] = {
    {QUERIES * WORD, Q_PAIR * WORD},
    {PAIRED * WORD, Q_PAIR * WORD},
    {QUERY * WORD, Q_PAIR / 2 * WORD},
    {RAW_KEYS * WORD, KEYS * WORD},
    {PACKED * WORD, KEYS * WORD},
    {TRANSPOSED * WORD, KEYS * WORD},
    {LANES * WORD, KEYS * WORD},
    {ZERO * WORD, 2 * LINE * WORD},
    {DOT * WORD, HEADS * HEAD_WORDS * WORD},
    {GATHERED * WORD, HEADS * HEAD_WORDS * WORD},
    {SCORES * WORD, TILE_ROWS * GROUPS * DOT_BYTES},
    {FLAGS * WORD, TILE_ROWS * GROUPS},
};
static_assert(mem::isValidLayout(REGIONS));
} // namespace sm

namespace done {
constexpr unsigned WEIGHTS  = signals::kGatherBase; // Four signals per source tile.
constexpr unsigned LOCAL    = signals::kRowTransferBase;
constexpr unsigned EXCHANGE = signals::kRowTransferExtra;
static_assert(LOCAL + CORE_TILES <= EXCHANGE);
static_assert(EXCHANGE + HEADS * CORE_TILES <= WEIGHTS);
static_assert(WEIGHTS + 4 * CORE_TILES <= signals::kPack256CBase);
} // namespace done

using Copy = cmd::SmDmaCmd;
using VP   = cmd::VectorCmd;
using WB   = cmd::WeightBufferCmd;
using sync::wait;
constexpr uint64_t C32 = Copy::Fp16Layout;

// Only the four RV0s issue commands. Join after the incoming WB lanes
// arrive and again before overwriting the single WB bank.
HDPL_KEYWORD_DEVICE inline void join_tiles(Context &ctx) {
    sync::command_barrier_4t(ctx);
}

HDPL_KEYWORD_DEVICE inline void pack(unsigned src, unsigned dst, unsigned words) {
    constexpr uint64_t HMFP16 = VP::Input | cmd::vector_output(cmd::VectorFormat::HMFP16);
    const auto shape          = cmd::linearLayout(words);
    vector::issueSplit<0>(VP::Pack, HMFP16 | VP::addresses(src, dst) | VP::Sync | signals::kPack256CBase,
                          shape, shape, VP::buffers(src, dst));
    wait(signals::kPack256CBase);
    // Pair the conversion with add-zero before RVV can use the VP.
    constexpr auto line = cmd::linearLayout(LINE);
    vector::issue<0>(VP::AddZero, VP::FP16 | VP::addresses(sm::ZERO, sm::ZERO) | VP::Sync | done::LOCAL,
                     line, line, VP::buffers(sm::ZERO, sm::ZERO));
    wait(done::LOCAL);
}

// Aligned T256 prefixes add 64 groups. A tile's final 32-key stripe
// is either fully populated or absent.
HDPL_KEYWORD_DEVICE inline unsigned key_blocks(unsigned groups, unsigned tile) {
    return (groups + BLOCK - 1 - tile * TILE_KEYS) / BLOCK;
}

HDPL_KEYWORD_DEVICE inline void prepare(Context &ctx, unsigned groups, unsigned blocks) {
    using namespace cmd;
    const auto *gm = ctx.variableMemSpaces;
    VP::clear_bytes<0>(sm::ZERO, linearLayout(2 * LINE), done::LOCAL);
    wait(done::LOCAL);

    if (ctx.tileId == 0) {
        // Each pair packs the same 64 channels, then takes a different 32-channel half.
        using Queries = LocalDma<{.rows = PER_CORE, .row_bytes = ROW_BYTES / 2, .pitch_bytes = CORES * ROW_BYTES, .planes = HEADS, .plane_pitch_bytes = ROWS * ROW_BYTES}>;
        for (unsigned pair = 0; pair < CORE_TILES / 2; ++pair) {
            const auto targets = physical_mask(TileMask{3u << (pair * 2)}, 0, ctx.corePhyId);
            const Bytes query{gm[0] + ctx.coreId * ROW_BYTES + pair * (ROW_BYTES / 2)};
            GmDmaCmd::load(ctx.chipId, targets, GmLine::from_bytes(query), SmWord{sm::QUERIES}, signals::kInputLoadDone,
                           Queries::Sm, Queries::Gm, Queries::Extent);
        }

        // Split the four key stripes between the two issuers. Adjacent physical
        // destination bits address the same tile in both cores.
        constexpr GmShape STRIPE{.row_bytes = TILE_KEYS * ROW_BYTES, .pitch_bytes = BLOCK * ROW_BYTES};
        for (unsigned tile = ctx.coreId; tile < CORE_TILES; tile += 2) {
            const unsigned count = key_blocks(groups, tile);
            const PhysicalMask targets{3u << (tile * 2)};
            const Bytes keys{gm[1] + tile * STRIPE.row_bytes};
            const auto key_rows = gm_rows(count, STRIPE.pitch_bytes);
            GmDmaCmd::load(ctx.chipId, targets, GmLine::from_bytes(keys), SmWord{sm::RAW_KEYS},
                           signals::kParamLoadDone, linearLayout(count * BLOCK_WORDS), key_rows, GmRows<STRIPE>::Extent);
        }
    }
    wait(signals::kInputLoadDone);
    pack(sm::QUERIES, sm::PAIRED, sm::Q_PAIR);
    const unsigned src = sm::PAIRED + (ctx.tileId % 2) * LINE;
    dma::stageWeight(ctx, Copy::Local | C32 | Copy::addresses(src, sm::QUERY) | done::LOCAL,
                     linearLayout(sm::Q_PAIR / 2), VectorLayout<1, HEADS * PER_CORE, LINE, 2 * LINE>::bits,
                     Copy::buffers(src, sm::QUERY));
    wait(done::LOCAL);

    const unsigned count = key_blocks(groups, ctx.tileId);
    wait(signals::kParamLoadDone);
    pack(sm::RAW_KEYS, sm::PACKED, count * BLOCK_WORDS);
    if (count < blocks) {
        VP::clear_bytes<0>(sm::PACKED + count * BLOCK_WORDS, linearLayout((blocks - count) * BLOCK_WORDS), done::LOCAL);
        wait(done::LOCAL);
    }
    // Transpose the 32 x 32 submatrices, then split each 32-key stripe
    // into two 16-key streams for separate weight-buffer macros.
    const auto shape = tensor_shape(blocks, WIDTH / TILE_KEYS, TILE_KEYS * LINE, 12);
    const auto in    = tensor_layout(shape, TensorStrides<ROW_BYTES / WORD, BLOCK_WORDS, Consecutive::Width>::bits);
    const auto out   = tensor_layout(shape, TensorStrides<TILE_KEYS * LINE, BLOCK_WORDS, Consecutive::Channels>::bits);
    dma::issueTranspose(Copy::Transpose, Copy::Local | C32 | Copy::addresses(sm::PACKED, sm::TRANSPOSED) | signals::kTransposeDone,
                        out, in, 0, 0, 0, Copy::buffers(sm::PACKED, sm::TRANSPOSED));
    wait(signals::kTransposeDone);
    const auto split = tensor_layout(tensor_shape(blocks * WIDTH, 2, LINE / 2, 8, 12),
                                     TensorStrides<sm::KEYS / 2, LINE / 2, Consecutive::Channels>::bits);
    dma::stageWeight(ctx, Copy::C16x16 | Copy::Local | Copy::addresses(sm::TRANSPOSED, sm::LANES) | done::LOCAL,
                     split, linearLayout(blocks * BLOCK_WORDS), Copy::buffers(sm::TRANSPOSED, sm::LANES));
    wait(done::LOCAL);

    static_assert(3 * 192 * (LINE / 2) == WbLayout::BIAS.value); // Three 192-row banks, 32 bytes per row.
    constexpr auto bias = WbLayout::BIAS;
    for (unsigned i = 0; i < CORE_TILES; ++i) {
        dma::loadWeight<0>(ctx, WB::target(0, i), WB::control(SmWord{sm::ZERO}, bias, done::LOCAL + i),
                           linearLayout(2 * LINE), WB::buffer(sm::ZERO));
    }
    sync::waitAll<done::LOCAL, CORE_TILES>();
}

template<unsigned Tile>
HDPL_KEYWORD_DEVICE inline void load_bank(Context &ctx, unsigned lane, unsigned src, unsigned signal) {
    const auto ctrl = WB::control(cmd::SmWord{src}, cmd::WbWord{0}, signal,
                                  cmd::WeightFormat::HMFP16, Tile != ctx.tileId);
    dma::loadWeight<1u << Tile>(ctx, WB::target(0, lane), ctrl, cmd::linearLayout(HALF_BLOCK), WB::buffer(src));
}

template<unsigned Part>
HDPL_KEYWORD_DEVICE inline void stage(Context &ctx, unsigned panel) {
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src    = sm::LANES + (panel * 2 + Part) * HALF_BLOCK + half * (sm::KEYS / 2);
        const unsigned lane   = (ctx.tileId % 2) * 2 + half;
        const unsigned signal = done::WEIGHTS + 4 * ctx.tileId + 2 * Part + half;
        if (ctx.tileId < 2) {
            load_bank<2 * Part>(ctx, lane, src, signal);
        } else {
            load_bank<2 * Part + 1>(ctx, lane, src, signal);
        }
    }
}

HDPL_KEYWORD_DEVICE inline void product(Context &ctx, unsigned panel) {
    using namespace cmd;
    stage<0>(ctx, panel);
    stage<1>(ctx, panel);
    // A remote sender waits for its own reads as well as the writes to
    // this tile. The destination of (source, part) is source/2 + 2*part.
    for (unsigned owner = 0; owner < CORE_TILES; ++owner) {
        for (unsigned part = 0; part < 2; ++part) {
            if (owner == ctx.tileId || owner / 2 + 2 * part == ctx.tileId) {
                const unsigned signal = done::WEIGHTS + 4 * owner + part * 2;
                wait(signal);
                wait(signal + 1);
            }
        }
    }
    join_tiles(ctx);
    constexpr unsigned PANEL_WORDS = PANEL / CORE_TILES * DOT_BYTES / WORD;
    constexpr TensorWeights WEIGHTS{.high_precision = true};
    constexpr auto OUTPUT = ScoreConfig::Half ? TensorOutput::C32x16 : TensorOutput::C16x32;
    auto te               = TensorCmd::encode<PANEL / 16, TensorInput::C32x16, OUTPUT, WEIGHTS>(
        TensorShape<WIDTH / 64, HEADS, PER_CORE, 12>::bits, {sm::QUERY, TensorStrides<LINE, PER_CORE * LINE>::bits},
        {sm::DOT + panel * PANEL_WORDS, TensorStrides<DOT_WORDS, PER_CORE * DOT_WORDS>::bits});
    const auto target = Target::from(ctx);
    te.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(te.control, te.feature, te.layout, te.shape, te.residual, te.buffers);
    wait(signals::kTensorDone);
    join_tiles(ctx);
}
} // namespace TIINY_ENTRY
} // namespace tiiny::qsa_select
