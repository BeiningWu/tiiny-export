#pragma once
#include <cstdint>
#include <tiiny/xh2/core/barrier.h>
#include <tiiny/xh2/core/signals.h>
#include <tiiny/xh2/isa/sm_dma.h>
#include <tiiny/xh2/mem/sm_copy.h>
#include <tiiny/xh2/mem/sm_layout.h>

namespace tiiny::te {
namespace detail {
struct RowIssueConfig {
    unsigned m         = 0;
    unsigned width     = 0;
    unsigned parts     = 1;
    uint64_t source    = 0;
    bool row_store     = false;
    bool row_major     = false;
    bool receiver_sync = false;
};

// Odd source tiles write at a 32-byte offset. Their strided span must fit the
// 14-bit buffer length. Aligned destinations can use the full second buffer.
template<RowIssueConfig Config>
HDPL_KEYWORD_DEVICE void issue_rows(Context &ctx, unsigned col, uint64_t output) {
    using Cmd                      = cmd::SmDmaCmd;
    constexpr uint64_t remote_sync = Config.receiver_sync ? Cmd::Remote : Cmd::RemoteSource;
    constexpr unsigned rows        = Config.m / Config.parts;
    static_assert(Config.parts == 1 || uint64_t(rows) * Config.width / 2 <= cmd::SmBuffer::PRIMARY_WORDS * cmd::SmWord::UNIT,
                  "Split row transfer exceeds the 262080-byte aligned primary SM buffer");
    for (unsigned part = 0; part < Config.parts; ++part) {
#pragma unroll
        for (unsigned step = 0; step < 4; ++step) {
            // When receiver_sync is enabled, issue the three remote SMD transfers first and the
            // local SMS self-copy last so waitAll drains both incoming writes and outgoing reads.
            const unsigned i = Config.receiver_sync ? ((ctx.tileId + step + 1) & 3U) : step;
            // Row mode gives tile i every fourth row and all four 64-channel groups.
            uint64_t src = Config.source + part * rows * 16 + i * (Config.row_store ? 16 : 4);
            // Row-major output places the next block on the same row, not after all M rows.
            constexpr unsigned blockStride = Config.row_major ? (Config.row_store ? 4 : 1) : Config.m;
            uint64_t dst                   = output + part * rows * Config.width / 32 + col * blockStride / 32 + 2 * ctx.tileId;
            uint64_t target                = i;
            uint64_t route                 = (1ULL << (48 + target * 2 + ctx.corePhyId)) | (1ULL << (56 + ctx.chipId));

            uint64_t sig_id;
            if constexpr (Config.receiver_sync) {
                sig_id = part ? signals::kRowTransferExtra + (part - 1) * 2 + (ctx.tileId >> 1)
                              : signals::kRowTransferBase + ctx.tileId;
            } else {
                sig_id = (part ? signals::kRowTransferExtra + (part - 1) * 4 : signals::kRowTransferBase) + i;
            }
            const uint64_t sig_mode    = target == ctx.tileId ? Cmd::Local : remote_sync;
            const uint64_t ctl         = sig_id + sig_mode + (src << 12) + Cmd::C16x16 + (dst << 38);
            using Shape                = cmd::TensorShape<Config.row_store ? rows / 4 : 1, Config.row_store ? 4 : rows, 2, 4, Config.row_store ? 8 : 4>;
            using Input                = cmd::TensorStrides<Config.row_store ? 4 : 16, Config.row_store ? 64 : 0, cmd::Consecutive::Channels>;
            constexpr uint64_t stride  = Config.row_major ? Config.width / 32 : 8;
            using Output               = cmd::TensorStrides<Config.row_store ? 8 : stride, Config.row_store ? 4 * stride : 0, cmd::Consecutive::Channels>;
            constexpr uint64_t in      = Shape::bits | (Input::bits << 28);
            constexpr uint64_t out     = Shape::bits | (Output::bits << 28);
            constexpr uint64_t primary = uint64_t(cmd::SmBuffer::PRIMARY_WORDS) << 32;
            uint64_t buf               = (src << 14) | (Config.row_major && Config.parts == 1 ? dst << 46 : primary);
            tiiny::dma::issueRowCopy(route, ctl, out, in, buf);
        }
    }
}
} // namespace detail

// Sender-side completion. The caller owns the waits and may overlap several transfers.
template<unsigned M, unsigned Width, unsigned Parts, uint64_t Source, bool RowStore, bool RowMajor>
HDPL_KEYWORD_DEVICE inline void transferRows(Context &ctx, unsigned col, uint64_t output) {
    detail::issue_rows<{
        .m             = M,
        .width         = Width,
        .parts         = Parts,
        .source        = Source,
        .row_store     = RowStore,
        .row_major     = RowMajor,
        .receiver_sync = false,
    }>(ctx, col, output);
}

// All four tiles participate. TempSm is in bytes and output is in 16-byte units.
template<unsigned Rows, unsigned Width, unsigned Parts, uint64_t TempSm>
HDPL_KEYWORD_DEVICE inline void transfer_row_output(Context &ctx, unsigned block, uint64_t output) {
    static_assert(Parts > 1 && Parts <= 8 && Rows > 0 && Rows <= 1024 && Rows % (4 * Parts) == 0);
    static_assert(Width > 0 && Width % 256 == 0);
    static_assert(TempSm % mem::kSmAlignBytes == 0 && TempSm <= mem::kSmLimitBytes &&
                      Rows * 256 <= mem::kSmLimitBytes - TempSm,
                  "TempSm must be 64-byte aligned and fit Rows * 256 bytes within 4 MiB SM");
    // Each receiver gets one signal per sender, then two per extra part from tiles 1 and 3.
    if (ctx.tileId % 2) {
        detail::issue_rows<{
            .m             = Rows,
            .width         = Width,
            .parts         = Parts,
            .source        = TempSm / 16,
            .row_store     = true,
            .row_major     = true,
            .receiver_sync = true,
        }>(ctx, block * 256, output);
    } else {
        detail::issue_rows<{
            .m             = Rows,
            .width         = Width,
            .parts         = 1,
            .source        = TempSm / 16,
            .row_store     = true,
            .row_major     = true,
            .receiver_sync = true,
        }>(ctx, block * 256, output);
    }
    sync::waitAll<signals::kRowTransferBase, 4>();
    sync::waitAll<signals::kRowTransferExtra, 2 * (Parts - 1)>();
    barrier::alignCmdInThisCore(ctx);
}

// Each tile owns every fourth row. The caller chooses the SM output base in 16-byte units.
template<class Layout, unsigned Parts>
struct RowOutput {
    static constexpr unsigned Rows = Layout::Shape::Rows, Width = Layout::Shape::Columns;

    static HDPL_KEYWORD_DEVICE void move(Context &ctx, unsigned block, uint64_t output) {
        transfer_row_output<Rows, Width, Parts, Layout::Temp>(ctx, block, output);
    }
};
} // namespace tiiny::te
