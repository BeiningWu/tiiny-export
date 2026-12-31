#include "te_config_gen.h"
#include <tiiny/entry.h>
#include <hmipu_vector.h>
#include <tiiny/xh2/te/projection_abi.h>
#include <tiiny/xh2/core/nl_table.h>

using device::MemSpaceKind;
using device::WorkspaceDesc;

#include <tiiny/dma.h>
#include <tiiny/xh2/core/vector.h>
#include <tiiny/xh2/core/tensor.h>

#include "exchange.h"
#include "matmul.h"
#include "softmax.h"

namespace tiles {
TK_DEVICE void run(Context &ctx, int head, int first, int length) {
    using Query             = tiiny::cmd::LocalDma<{.rows = R, .row_bytes = D, .pitch_bytes = 2 * D}>;
    using Key               = tiiny::cmd::LocalDma<{.rows = D, .row_bytes = C / 2, .pitch_bytes = Config::Capacity}>;
    using Value             = tiiny::cmd::LocalDma<{.rows = D / 2, .row_bytes = C, .pitch_bytes = Config::Capacity}>;
    constexpr unsigned LOAD = tiiny::signals::kPipelineLoadBase;
    const int rows          = length - first < Config::Rows ? length - first : Config::Rows;
    const unsigned tile     = ctx.tileId;
    const unsigned query    = (head * Config::Capacity + first) * 2 * D;
    if (tile < 2) {
        tiiny::dma::load<Query>(ctx, Ports::Query, query + tile * D, Sm::Query, LOAD);
        tiiny::sync::wait(LOAD);
        barrier::rvWaitForSyncCmdDone(ctx);
    }
    pack(ctx, Sm::Query, Sm::PackedQuery);
    Half maxima[Config::Rows], sums[Config::Rows], factors[Config::Rows];
    for (int base = 0; base < length; base += 128) {
        int size            = length - base < 128 ? length - base : 128;
        const unsigned page = head * D * Config::Capacity + base;
        if (tile < 2) {
            tiiny::dma::load<Key>(ctx, Ports::Key, page + tile * (C / 2), Sm::Weight, LOAD);
        }
        tiiny::dma::load(ctx, Ports::Mask, 2 * base, Sm::Bias, 2 * C, LOAD + 1);
        if (tile < 2) {
            tiiny::sync::wait(LOAD);
        }
        tiiny::sync::wait(LOAD + 1);
        barrier::rvWaitForSyncCmdDone(ctx);
        product(ctx, Sm::PackedQuery);
        barrier::alignRvInThisCore(ctx, true);
        gather(ctx, Sm::Piece, Sm::Scores);
        normalize(ctx, rows, size, base != 0, maxima, sums, factors);
        pack(ctx, Sm::Probability, Sm::PackedProbability);
        if (tile < 2) {
            // Transpose bytes locally. V exponent groups stay on the token axis.
            const unsigned offset = page + tile * (D / 2) * Config::Capacity;
            tiiny::dma::load<Value>(ctx, Ports::Value, offset, Sm::RawValue, LOAD);
            tiiny::sync::wait(LOAD);
            barrier::rvWaitForSyncCmdDone(ctx);
            for (int i = 0; i < 128; i++) {
                auto v = __riscv_vlse8_v_i8m1(reinterpret_cast<int8_t *>(Sm::RawValue + i), 128, 64);
                __riscv_vse8_v_i8m1(reinterpret_cast<int8_t *>(Sm::Weight + i * 64), v, 64);
            }
            barrier::rvWaitForRvvDone(ctx);
        }
        product(ctx, Sm::PackedProbability);
        // Keep each tile's 32 output channels local through the reduction.
        for (int row = 0; row < rows; row++) {
            auto piece = reinterpret_cast<_Float16 *>(Sm::Piece + row * 64);
            auto v     = __riscv_vle16_v_f16m1(piece, 32);
            auto accum = reinterpret_cast<Half *>(Sm::Accumulator + row * 64);
            if (base) {
                v = __riscv_vfadd(v, __riscv_vfmul(__riscv_vle16_v_f16m1(accum, 32), factors[row], 32), 32);
            }
            if (base + 128 >= length) {
                auto out = __riscv_vfdiv(v, sums[row], 32);
                __riscv_vse16_v_f16m1(piece, out, 32);
            } else {
                __riscv_vse16_v_f16m1(accum, v, 32);
            }
        }
        barrier::rvWaitForRvvDone(ctx);
        barrier::alignRvInThisCore(ctx, true);
    }
    gather(ctx, Sm::Piece, Sm::Output);
    if (tile == 0) {
        tiiny::dma::store(ctx, Ports::Output, query, Sm::Output, rows * 2 * D, tiiny::signals::kStoreDone);
        tiiny::sync::wait(tiiny::signals::kStoreDone);
        barrier::rvWaitForSyncCmdDone(ctx);
    }
    barrier::alignRvInThisCore(ctx, true);
}
} // namespace tiles

TK_KERNEL() {
    using tiles::Config;
    if (ctx.hartId % 4) {
        return;
    }
    int n = static_cast<int>(readScalarInGm(ctx, Config::MemSpaces::Length, 4, 0, true, 4, Config::Capacity));
    if (n <= 0 || n > Config::Capacity) {
        return;
    }
    tiles::loadExp(ctx);
    for (int head = ctx.coreId; head < Config::Heads; head += 2) {
        for (int i = 0; i < n; i += Config::Rows) {
            tiles::run(ctx, head, i, n);
        }
    }
}
