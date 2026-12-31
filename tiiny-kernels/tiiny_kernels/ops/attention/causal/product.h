#pragma once
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/isa/local_dma.h>
#include <tiiny/xh2/isa/route.h>
#include <tiiny/xh2/isa/target.h>
#include <tiiny/xh2/isa/tensor_cmd.h>
#include <tiiny/xh2/isa/vector_cmd.h>
#include <tiiny/xh2/mem/transpose_issue.h>
#include <tiiny/xh2/mem/weight_dma.h>

#include "layout.h"

namespace tiiny::causal {
using Copy = cmd::SmDmaCmd;

// All four RV0s arrive after draining the relevant command. Before TE this also
// orders the incoming WB broadcasts. After TE it protects the single WB bank.
HDPL_KEYWORD_DEVICE inline void fence(Context &ctx) {
    sync::command_barrier_4t(ctx);
}

// One local copy splits the full segment into two contiguous streams of 32-byte WB lanes.
// Larger height selectors leave room for up to 1024 rows without flattening the lane axis.
constexpr unsigned HALF_WORDS  = TILE_WORDS / 2;
constexpr unsigned LANE_WORDS  = SEGMENT_WORDS / 2;
constexpr unsigned BANK_ROWS   = 3;
constexpr unsigned BANK_HEIGHT = 192;
constexpr unsigned BANK_WORDS  = BANK_HEIGHT * HALF_WORDS;
static_assert(BANK_ROWS * BANK_WORDS == cmd::WbLayout::BIAS.value);

HDPL_KEYWORD_DEVICE inline void split_lanes(Context &ctx, unsigned src, unsigned dst, unsigned rows, unsigned signal) {
    using namespace cmd;
    constexpr auto strides = TensorStrides<LANE_WORDS, HALF_WORDS, Consecutive::Channels>::bits;
    const auto output      = tensor_layout(tensor_shape(rows, 2, HALF_WORDS, 8, 12), strides);
    const auto input       = VectorLayout<1, 1, TILE_WORDS, TILE_WORDS, 0, Consecutive::Channels, 8>::with_width(rows);
    dma::stageWeight(ctx, Copy::addresses(src, dst) | Copy::C16x16 | Copy::Local | signal, output, input, Copy::buffers(src, dst));
}

// Four channel groups become four contiguous WB streams. The height
// selector must also represent all 32 blocks of an 8192-token read.
TK_DEVICE inline void transpose_keys(unsigned start, unsigned blocks) {
    using namespace cmd;
    constexpr unsigned block_words = TILES * GROUP_WORDS;
    const auto shape               = tensor_shape(blocks, GROUP, TILE_WORDS, 8, 8);
    const auto input               = tensor_layout(shape, TensorStrides<TILES * TILE_WORDS, block_words, Consecutive::Channels>::bits);
    const auto output              = tensor_layout(shape, TensorStrides<TILE_WORDS, block_words, Consecutive::Channels>::bits);
    for (unsigned i = 0; i < TILES; ++i) {
        const unsigned src = start + i * TILE_WORDS;
        const unsigned dst = sm::KEYS_TRANSPOSED + i * GROUP_WORDS;
        const auto control = Copy::Local | Copy::addresses(src, dst) | (done::TRANSPOSE + i);
        dma::issueTranspose(Copy::Transpose, control, output, input, 0, 0, 0, Copy::buffers(src, dst));
    }
    sync::waitAll<done::TRANSPOSE, TILES>();
}

template<unsigned History = CAPACITY, unsigned Columns = WIDTH, bool DeferValues = false>
HDPL_KEYWORD_DEVICE inline void load_lanes(Context &ctx, Segment span, bool last) {
    using namespace cmd;
    const auto *ports   = ctx.variableMemSpaces;
    const unsigned base = (ctx.coreId * History + span.start) * WIDTH;
    // Long prefill reserves page 1 for the active block. Page 0 streams older K/V.
    static_assert(History == CAPACITY || (QUERIES == 256 && History > CAPACITY));
    constexpr bool rolling = History > CAPACITY;
    const unsigned slot    = rolling ? (last ? SEGMENT : 0) : span.start;
    // T256 appends one complete block locally, already distributed by sequence.
    // T1 appends K by channels and still needs a gather from all channel owners.
    constexpr bool prefill  = QUERIES > 1;
    const unsigned count    = prefill ? span.blocks() - last : span.tile_groups(ctx.tileId);
    const unsigned start    = sm::KEYS + (prefill ? slot * TILE_WORDS : 0);
    constexpr unsigned page = GROUP * WIDTH;
    static_assert(Columns == WIDTH || (!prefill && Columns == 2 * WIDTH && SEGMENT == 2 * Columns));
    if (Columns == 2 * WIDTH && span.length == SEGMENT) {
        // Each 512-column product reads two consecutive 64-token groups per tile.
        using Pairs = LocalDma<{.rows = SEGMENT / Columns, .row_bytes = 2 * page, .pitch_bytes = 2 * TILES * page}>;
        LoadCmd<Pairs>::issue(ctx, ports[KEY_CACHE] + base + ctx.tileId * (2 * page), start, done::KEYS);
    } else if (count) {
        const uint64_t keys = ports[KEY_CACHE] + base + ctx.tileId * page;
        dma::loadLocal(ctx, keys, start, linearLayout(count * page / WORD_BYTES),
                       gm_rows(count, TILES * page), done::KEYS, gmExtent(page));
    }

    // The final group of V was just packed by this same tile. Leave it in place.
    const unsigned rows  = prefill ? count * QUERIES : span.padded() - (last ? GROUP : 0);
    const unsigned local = sm::VALUES + slot * TILE_WORDS;
    if (rows) {
        const uint64_t values = ports[VALUE_CACHE] + base + ctx.tileId * TILE_BYTES;
        dma::loadLocal(ctx, values, local, linearLayout(rows * TILE_WORDS), gm_rows(rows, WIDTH),
                       done::VALUES, gmExtent(TILE_BYTES));
    }

    // The last 256-column TE step may have no rows at all for this tile.
    if (!prefill && count < span.blocks()) {
        cmd::VectorCmd::clear_bytes<0>(sm::KEYS + count * GROUP_WORDS * TILES, linearLayout(GROUP_WORDS * TILES), done::RESULT);
        sync::wait(done::RESULT);
    }
    if (count) {
        sync::wait(done::KEYS);
    }
    transpose_keys(start, span.blocks());
    split_lanes(ctx, sm::KEYS_TRANSPOSED, sm::KEY_LANES, span.blocks() * WIDTH, done::KEY_LANES);
    if (rows) {
        sync::wait(done::VALUES);
    }
    // QSA reuses VALUE_LANES after PV has consumed the current page.
    static_assert(!DeferValues || rolling);
    if constexpr (!DeferValues) {
        split_lanes(ctx, local, sm::VALUE_LANES, span.padded(), done::VALUE_LANES);
    }
}

template<unsigned Columns = WIDTH>
HDPL_KEYWORD_DEVICE inline void clear_bias(Context &ctx) {
    using namespace cmd;
    constexpr unsigned words = Columns / TILES * sizeof(uint16_t) / WORD_BYTES;
    static_assert(Columns == WIDTH || (QUERIES == 1 && Columns == 2 * WIDTH));
    static_assert(words <= 16 && (QUERIES > 1 || sm::ZERO + words <= sm::KEYS));
    VectorCmd::clear_bytes<0>(sm::ZERO, linearLayout(words), done::RESULT);
    sync::wait(done::RESULT);
    constexpr auto bias = WbLayout::BIAS;
    for (unsigned lane = 0; lane < 4; ++lane) {
        const auto control = WeightBufferCmd::control(SmWord{sm::ZERO}, bias, done::BIAS + lane);
        dma::loadWeight<0>(ctx, WeightBufferCmd::target(0, lane), control, linearLayout(words), WeightBufferCmd::buffer(sm::ZERO));
    }
    sync::waitAll<done::BIAS, 4>();
}

template<unsigned Mask>
HDPL_KEYWORD_DEVICE inline void load_bank(Context &ctx, unsigned lane, unsigned src, unsigned row, unsigned count, unsigned signal) {
    using namespace cmd;
    const bool outside = Mask && !(Mask & (1u << ctx.tileId));
    const auto control = WeightBufferCmd::control(SmWord{src}, WbWord{BANK_WORDS * row}, signal,
                                                  WeightFormat::HMFP8, outside);
    dma::loadWeight<Mask>(ctx, WeightBufferCmd::target(0, lane), control, linearLayout(count * HALF_WORDS),
                          WeightBufferCmd::buffer(src));
}

// One input macro per output lane. Owners 0/1 feed the even tiles, 2/3 the odd ones.
// An owner outside its own destination mask also waits for the source-side signal.
HDPL_KEYWORD_DEVICE inline void broadcast(Context &ctx, unsigned half, unsigned src, unsigned row, unsigned count, unsigned signal) {
    const unsigned lane = (ctx.tileId % 2) * 2 + half;
    if (ctx.tileId < 2) {
        load_bank<0b0101>(ctx, lane, src, row, count, signal);
    } else {
        load_bank<0b1010>(ctx, lane, src, row, count, signal);
    }
}

HDPL_KEYWORD_DEVICE inline void wait_broadcast(unsigned tile, unsigned chunks) {
    for (unsigned owner = 0; owner < TILES; ++owner) {
        if (owner == tile || owner / 2 == tile % 2) {
            for (unsigned i = 0; i < chunks * 2; ++i) {
                sync::wait(done::WEIGHT + owner * chunks * 2 + i);
            }
        }
    }
}

TK_DEVICE_INLINE void issue_project(Context &ctx, cmd::TensorCmd command) {
    using cmd::TensorCmd;
    fence(ctx);
    const auto target = cmd::Target::from(ctx);
    command.layout |= TensorCmd::mapping(target.auto_map(false));
    TensorCmd::issue(command.control, command.feature, command.layout, command.shape, command.residual, command.buffers);
}

TK_DEVICE_INLINE void finish_project(Context &ctx) {
    sync::wait(signals::kTensorDone);
    fence(ctx);
}

TK_DEVICE_INLINE void project(Context &ctx, cmd::TensorCmd command) {
    issue_project(ctx, command);
    finish_project(ctx);
}

constexpr unsigned CHANNEL_BITS = QUERIES == 1 ? 12 : 8;

TK_DEVICE inline void issue_query_key(Context &ctx, unsigned index, unsigned blocks, unsigned query = sm::PACKED_QUERY) {
    using namespace cmd;
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned src    = sm::KEY_LANES + index * WIDTH * HALF_WORDS + half * LANE_WORDS;
        const unsigned signal = done::WEIGHT + ctx.tileId * 4 + half * 2;
        broadcast(ctx, half, src, 0, BANK_HEIGHT, signal);
        broadcast(ctx, half, src + BANK_WORDS, 2, WIDTH - BANK_HEIGHT, signal + 1);
    }
    wait_broadcast(ctx.tileId, 2);
    const unsigned pitch = QUERIES == 1 ? 32 : blocks * 8;
    const auto command   = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        TensorShape<4, HEADS, QUERIES, CHANNEL_BITS>::bits, {query, TensorStrides<4, 4 * QUERIES>::bits},
        {sm::SCORES + index * 8, tensor_strides(pitch, pitch * QUERIES, Consecutive::Height)});
    issue_project(ctx, command);
}

TK_DEVICE inline void query_key(Context &ctx, unsigned index, unsigned blocks, unsigned query = sm::PACKED_QUERY) {
    issue_query_key(ctx, index, blocks, query);
    finish_project(ctx);
}

#if TK_CAUSAL_ROWS == 1
HDPL_KEYWORD_DEVICE inline void query_key(Context &ctx, unsigned index) {
    query_key(ctx, index, SEGMENT / WIDTH);
}
#endif

template<unsigned Batch = 1>
TK_DEVICE inline void probability_value(Context &ctx, unsigned dst, unsigned padded) {
    static_assert(Batch == 1 || Batch == PAGE_BATCH);
    using namespace cmd;
    const unsigned chunks = (padded + BANK_HEIGHT - 1) / BANK_HEIGHT;
    const bool local      = chunks > BANK_ROWS;
    for (unsigned block = 0; block < chunks; ++block) {
        const unsigned remaining = padded - block * BANK_HEIGHT;
        const unsigned count     = remaining < BANK_HEIGHT ? remaining : BANK_HEIGHT;
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned src = sm::VALUE_LANES + block * BANK_WORDS + half * LANE_WORDS;
            // WB rows rotate 0,2,1. Above 576 input channels a lane uses two interleaved
            // macros, exactly filling all four local macros without remote broadcasts.
            if (local) {
                const unsigned lane = 2 * half + block % 2;
                load_bank<0>(ctx, lane, src, (block / 2 * 2) % BANK_ROWS, count, done::WEIGHT + 2 * block + half);
            } else {
                const unsigned signal = done::WEIGHT + (ctx.tileId * 2 + half) * chunks + block;
                broadcast(ctx, half, src, block * 2 % BANK_ROWS, count, signal);
            }
        }
    }
    if (local) {
        for (unsigned i = 0; i < chunks * 2; ++i) {
            sync::wait(done::WEIGHT + i);
        }
    } else {
        wait_broadcast(ctx.tileId, chunks);
    }
    // One [heads × queries, padded] × [padded, 256] product. All LOAD, SM2SM and WB commands are drained first.
    const auto command = TensorCmd::encode<16, TensorInput::C64C, TensorOutput::C32x16>(
        tensor_shape(padded / GROUP, HEADS * Batch, QUERIES, CHANNEL_BITS), {sm::PACKED_COLUMNS, TensorStrides<16, 16 * QUERIES>::bits},
        {dst, TensorStrides<8, 8 * QUERIES>::bits});
    project(ctx, command);
}

// Move from channel-local scores to two full query heads per tile and back to channel-local
// probabilities. Only the compact score matrix crosses tiles, never the full KV cache.
template<bool Packed, unsigned Batch = 1>
HDPL_KEYWORD_DEVICE inline void exchange(Context &ctx, unsigned blocks) {
    static_assert(Batch == 1 || Batch == PAGE_BATCH);
    using namespace cmd;
    const unsigned tile = ctx.tileId;
    // T1 keeps a fixed 1024-column row pitch. T256 packs exactly the active blocks.
#if TK_CAUSAL_ROWS == 1
    constexpr unsigned score_stride  = 32;
    constexpr unsigned column_stride = 16;
    const auto input                 = Packed ? VectorLayout<2 * Batch, 1, 4, 16, 64>::with_width(blocks)
                                              : VectorLayout<2 * Batch, 1, 4, 4, 128>::with_width(2 * blocks);
    const auto output                = Packed ? VectorLayout<2 * Batch, 1, 4, 4, 64>::with_width(blocks)
                                              : VectorLayout<2 * Batch, 1, 4, 16, 128>::with_width(2 * blocks);
#elif defined(TK_QSA_CAPACITY)
    const unsigned score_stride      = blocks * 8 * PER_TILE;
    constexpr unsigned column_stride = 16 * PER_TILE;
    // Tile-local stripes are contiguous. On the peer they interleave with
    // three other tiles at a fixed pitch, including across row boundaries.
    using Striped = VectorLayout<1, 1, 4, 16, 0, Consecutive::Channels, 8>;
    static_assert(Striped::Shape::fits_width(PER_TILE * 2 * (SEGMENT / WIDTH)));
    const unsigned stripes = PER_TILE * blocks * (Packed ? 1 : 2);
    const auto interleaved = Striped::with_width(stripes);
    const auto compact     = linearLayout(4 * stripes);
    const auto input       = Packed ? interleaved : compact;
    // PV keeps its full-page input pitch even for the last partial page.
    using Columns      = TensorLayout<PER_TILE, 1, 4, 4, 16>;
    const auto columns = blocks == SEGMENT / WIDTH ? compact : Columns::with_width(blocks);
    const auto output  = Packed ? columns : interleaved;
#else
    const unsigned score_stride      = blocks * 8 * PER_TILE;
    constexpr unsigned column_stride = 16 * PER_TILE;
    const auto shape                 = tensor_shape((Packed ? 1 : 2) * blocks, PER_TILE, 4, 8);
    const auto in_strides            = tensor_strides(Packed ? blocks * 16 : blocks * 8, Packed ? 16 : 4, Consecutive::Channels);
    const auto input                 = tensor_layout(shape, in_strides);
    const auto out_strides           = tensor_strides(Packed ? 16 : blocks * 32, Packed ? 4 : 16, Consecutive::Channels);
    const auto output                = tensor_layout(shape, out_strides);
#endif
    for (unsigned step = 0; step < TILES; ++step) {
#if TK_CAUSAL_ROWS == 256 && defined(TK_QSA_CAPACITY)
        // Copy locally first, then rotate so peers write different tiles.
        // The waits and 4T barrier below retire every remote transfer.
        const unsigned head = (tile + step) % TILES;
#else
        const unsigned head = step;
#endif
        const auto target  = physical_mask(TileMask{1u << head}, tile, ctx.corePhyId);
        const unsigned src = Packed ? sm::PACKED_ROWS + head * 4 : sm::SCORES + head * score_stride;
        const unsigned dst = Packed ? sm::PACKED_COLUMNS + tile * column_stride : sm::ROWS + tile * 4;
        const auto control = Copy::addresses(src, dst) | (tile == head ? Copy::Local : Copy::Remote) | (done::EXCHANGE + tile);
        dma::issueCopy(Copy::route(target, 1ULL << ctx.chipId), control, output, input, Copy::buffers(src, dst));
    }
    sync::waitAll<done::EXCHANGE, TILES>();
    fence(ctx);
}
} // namespace tiiny::causal
