#include <tiiny/xh2/core/route_load.h>

#ifndef SPLIT_KV
#define SPLIT_KV 0
#endif

#if !SPLIT_KV
#include "../tiled/kv_layout.h"
#endif

namespace attention_input {
using tiiny::attention::BlockSlots;
using tiiny::cmd::Consecutive;
using tiiny::cmd::Layout;
using tiiny::cmd::TensorLayout;
constexpr uint64_t KEY_SHAPE    = TensorLayout<128, 4, 16, 512, 4>::bits;
constexpr uint64_t BLOCK_EXTENT = tiiny::cmd::gmExtent(1024);

// GM reads are distributed in 64-byte stripes across all four tiles.
TK_DEVICE_INLINE void load(Context &ctx, unsigned space, int64_t offset, uint64_t dst, uint64_t shape, uint64_t stride,
                           uint64_t extent, unsigned signal) {
    const tiiny::cmd::Bytes base{ctx.getMemSpaceBuffer(space, 0) + offset};
    tiiny::dma::load_distributed<64>(ctx, base, tiiny::cmd::SmWord{dst}, shape, stride, extent, signal);
}

TK_DEVICE_INLINE void value(Context &ctx) {
#if SPLIT_KV
    const uint64_t stride   = ctx.variableMemSpaces[BlockSlots::ValueStride];
    constexpr unsigned rows = tiled::GqaGroup == 4 ? 128 : 512;
#else
    const uint64_t stride   = tiled::Schedule::ValueStride;
    constexpr unsigned rows = 512;
#endif
    // Both V routes keep the same 12-bit H and 8-bit C selector, even with one shared GQA head.
    constexpr uint64_t shape = Layout<{
        .h            = rows,
        .w            = 4,
        .c            = 16,
        .first        = 4,
        .second       = 16,
        .axis         = Consecutive::Channels,
        .channel_bits = 8,
        .height_bits  = 12,
    }>::bits;
    load(ctx, BlockSlots::memspace(BlockSlots::Value), 0, tiled::Sm::Value / 16, shape, stride, BLOCK_EXTENT, 210);
}

// The paired mask survives K staging until the other window consumes it.
constexpr uint64_t PairedMaskAddr = tiled::Sm::PairedMask / 16;

template<uint64_t Dst = 0>
TK_DEVICE_INLINE void mask(Context &ctx) {
    load(ctx, BlockSlots::memspace(BlockSlots::Mask), 0, Dst, TensorLayout<1, 8, 16, 4>::bits, 0, tiiny::cmd::gmExtent(2048), 226);
}

TK_DEVICE_INLINE void key(Context &ctx, int64_t head, unsigned signal = 210) {
#if SPLIT_KV
    const int64_t offset  = (head / static_cast<int64_t>(tiled::GqaGroup)) * static_cast<int64_t>(ctx.variableMemSpaces[BlockSlots::NextHeadBytes]);
    const uint64_t stride = ctx.variableMemSpaces[BlockSlots::NextKeyStride];
#else
    const int64_t offset  = head * tiled::HeadBytes;
    const uint64_t stride = tiled::Schedule::KeyStride;
#endif
    load(ctx, BlockSlots::memspace(BlockSlots::NextKey), offset, qk::KeyBase + head * 2048, KEY_SHAPE, stride, BLOCK_EXTENT, signal);
}

template<uint64_t Base>
TK_DEVICE_INLINE void first_key(Context &ctx, int64_t head, unsigned signal) {
#if SPLIT_KV
    const int64_t offset  = (head / static_cast<int64_t>(tiled::GqaGroup)) * static_cast<int64_t>(ctx.variableMemSpaces[BlockSlots::HeadBytes]);
    const uint64_t stride = ctx.variableMemSpaces[BlockSlots::KeyStride];
#else
    const int64_t offset  = head * tiled::HeadBytes;
    const uint64_t stride = tiled::Schedule::KeyStride;
#endif
    load(ctx, BlockSlots::memspace(BlockSlots::Key), offset, Base + head * 2048, KEY_SHAPE, stride, BLOCK_EXTENT, signal);
}

template<unsigned Rows, unsigned Half, uint64_t Base>
TK_DEVICE_INLINE void pack_query() {
    static_assert((Rows == 128 || Rows == 384) && Half < 2);
    using Cmd                  = tiiny::cmd::VectorCmd;
    constexpr uint64_t src     = tiled::Sm::Query / 16 + Half * Rows * 8;
    constexpr uint64_t dst     = Base + Half * Rows * 4;
    constexpr uint64_t control = Cmd::Packed | Cmd::Sync | (211 + Half) | Cmd::addresses(src, dst);
    constexpr uint64_t out     = Layout<{
        .h      = Rows / 8,
        .w      = 4,
        .c      = 8,
        .first  = 16,
        .second = 32,
        .axis   = Consecutive::Width,
    }>::bits;
    constexpr uint64_t in      = Layout<{
        .h      = Rows / 8,
        .w      = 4,
        .c      = 16,
        .first  = 16,
        .second = 64,
        .axis   = Consecutive::Width,
    }>::bits;
    tiiny::vector::issueSplit<Half * 2>(Cmd::Pack, control, out, in, Cmd::buffers(src, dst));
}

} // namespace attention_input
