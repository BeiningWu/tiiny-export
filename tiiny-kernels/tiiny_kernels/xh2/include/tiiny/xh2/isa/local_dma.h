#pragma once
// Local XH2 DMA. Layouts take byte counts. Callers own barriers and completion IDs.
#include <cstdint>
#include <tiiny/xh2/core/hdpl.h>
#ifndef TIINY_HOST_MOCK
#include <tiiny/xh2/core/dma.h>
#endif
#include <tiiny/xh2/isa/gm_layout.h>
#include <tiiny/xh2/isa/tensor_layout.h>
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::cmd {
struct SmShape {
    unsigned rows = 1;
    unsigned row_bytes;
    unsigned pitch_bytes = 0;
};

// A strided gather lands contiguously by default. A linear GM stream can
// populate strided SM fields. Padding does not count as transferred data.
template<GmShape Global, SmShape Local = SmShape{.row_bytes = GmRows<Global>::Bytes}>
struct LocalDma {
    // Raw local transfers use 64-byte atoms on both sides. W4 expansion
    // uses GmRows directly with its own 32-byte source atom.
    static_assert(Global.row_bytes % 64 == 0 && Local.row_bytes % 64 == 0);
    static_assert(Local.rows && Local.row_bytes && Local.pitch_bytes % 16 == 0);
    static_assert(Local.rows == 1 || Local.pitch_bytes >= Local.row_bytes);
    static_assert(uint64_t(Local.rows - 1) * Local.pitch_bytes + Local.row_bytes <= mem::kSmLimitBytes);
    static_assert(GmRows<Global>::Bytes == uint64_t(Local.rows) * Local.row_bytes);
    static constexpr unsigned PlaneCount = Global.planes;
    static constexpr uint64_t Gm         = GmRows<Global>::Gm;
    static constexpr uint64_t Extent     = GmRows<Global>::Extent;
    static constexpr uint64_t Sm         = TensorLayout<1, Local.rows, Local.row_bytes / 16, Local.pitch_bytes / 16>::bits;
};

template<unsigned Bytes>
using LinearDma = LocalDma<{.row_bytes = Bytes}>;

// Interleaved SM planes, with a single GM line per row and plane.
template<unsigned Rows, unsigned GmRowBytes, unsigned SmRowBytes, unsigned Planes = 1, unsigned SmPlaneBytes = 0>
struct LocalDma64 {
    static_assert(Rows > 0 && Rows <= 4096 && Planes > 0 && Planes <= 16);
    static_assert(GmRowBytes >= Planes * 64 && GmRowBytes % 64 == 0 && GmRowBytes / 64 < (1U << 20));
    static_assert(SmRowBytes >= 64 && SmRowBytes % 16 == 0 && SmRowBytes / 16 < (1U << 17));
    static_assert(SmPlaneBytes % 16 == 0 && SmPlaneBytes / 16 < (1U << 17));
    static constexpr unsigned PlaneCount = Planes;
    static_assert(Planes == 1 ? SmPlaneBytes == 0 : SmPlaneBytes >= 64 && SmRowBytes >= Planes * SmPlaneBytes);
    static constexpr uint64_t SPAN_BYTES = uint64_t(Rows - 1) * SmRowBytes + (Planes - 1) * SmPlaneBytes + 64;
    static_assert(SPAN_BYTES <= mem::kSmLimitBytes, "Strided DMA exceeds tile SM");

    static constexpr unsigned ChannelBits = channel_bits_for_width(Rows);
    static constexpr unsigned WidthBits   = 20 - ChannelBits;
    static constexpr uint64_t Shape       = TensorShape<Planes, Rows, 4>::bits;
    using Strides                         = TensorStrides<SmRowBytes / 16, SmPlaneBytes / 16, Consecutive::Channels>;
    static constexpr uint64_t Sm          = tensor_layout(Shape, Strides::bits);
    using Source                          = GmRows<{
        .rows              = Rows,
        .row_bytes         = 64,
        .pitch_bytes       = GmRowBytes,
        .planes            = Planes,
        .plane_pitch_bytes = Planes == 1 ? 0U : 64U,
    }>;
    static constexpr uint64_t Gm          = Source::Gm;
    static constexpr uint64_t Extent      = Source::Extent;

    // Partial transfers retain the same SM/GM pitches and D1/D3 extents as the full tile.
    struct Descriptors {
        uint64_t sm, gm;
    };

    static constexpr Descriptors with_rows(unsigned rows) {
        using Layout = cmd::Layout<{
            .h            = Planes,
            .w            = 1,
            .c            = 4,
            .first        = SmRowBytes / 16,
            .second       = SmPlaneBytes / 16,
            .axis         = Consecutive::Channels,
            .channel_bits = ChannelBits,
        }>;
        return {Layout::template with_width<Rows>(rows), gm_rows(rows, GmRowBytes)};
    }
};

template<typename Layout>
concept DmaLayout = requires {
    Layout::Gm;
    Layout::Extent;
    Layout::Sm;
    Layout::PlaneCount;
};

template<DmaLayout Layout>
struct LoadCmd {
    static TK_DEVICE_INLINE void issue(
        Context &ctx, Bytes gm, SmWord sm, uint64_t done) {
        dma::loadLocal(ctx, gm.value, sm.value, Layout::Sm, Layout::Gm, done, Layout::Extent);
    }

    static TK_DEVICE_INLINE void issue(
        Context &ctx, uint64_t gm, uint64_t sm16, uint64_t done) {
        issue(ctx, Bytes{gm}, SmWord{sm16}, done);
    }
};

template<DmaLayout Layout>
struct StoreCmd {
    static_assert(Layout::PlaneCount == 1, "Only single-plane local stores are supported");

    static TK_DEVICE_INLINE void issue(
        Context &ctx, SmWord sm, Bytes gm, uint64_t done) {
        dma::storeLocal(ctx, sm.value, gm.value, Layout::Sm, Layout::Gm, done, Layout::Extent);
    }

    static TK_DEVICE_INLINE void issue(
        Context &ctx, uint64_t sm16, uint64_t gm, uint64_t done) {
        issue(ctx, SmWord{sm16}, Bytes{gm}, done);
    }
};
} // namespace tiiny::cmd
