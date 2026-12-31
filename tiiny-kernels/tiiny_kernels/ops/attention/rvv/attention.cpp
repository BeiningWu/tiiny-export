#include "rvv_config_gen.h"
#include <tiiny/entry.h>
#include <hmipu_vector.h>
#include <tiiny/dma.h>
#include "layout.h"
#include "vector.h"
#include "hmfp8.h"
#include "online.h"

namespace streaming {
TK_DEVICE void run(Context &ctx, int head, int start, int length) {
    constexpr unsigned LOAD = tiiny::signals::kPipelineLoadBase;
    const int rows          = length - start < Rows ? length - start : Rows;
    const unsigned query    = (head * Config::Capacity + start) * D * 2;
    tiiny::dma::load(ctx, Ports::Query, query, Sm::Query, rows * D * 2, LOAD);
    float maxima[Rows], sums[Rows];
    for (int page = 0; page < length; page += Page) {
        // K and V are [head, channel, token]. The last partial page is backed by padding.
        using Plane                = tiiny::cmd::LocalDma<{.rows = D, .row_bytes = Page, .pitch_bytes = Config::Capacity}>;
        const unsigned page_offset = head * D * Config::Capacity + page;
        tiiny::dma::load<Plane>(ctx, Ports::Key, page_offset, Sm::RawKey, LOAD + 1);
        tiiny::dma::load<Plane>(ctx, Ports::Value, page_offset, Sm::RawValue, LOAD + 2);
        tiiny::dma::load(ctx, Ports::Mask, page * 2, Sm::Mask, Page * 2, LOAD + 3);
        if (page == 0) {
            tiiny::sync::wait(LOAD);
        }
        tiiny::sync::waitAll<LOAD + 1, 3>();
        device::barrier::rvWaitForSyncCmdDone(ctx);
        for (int offset = 0; offset < Page && page + offset < length; offset += N) {
            int base  = page + offset;
            int valid = length - base < N ? length - base : N;
            decode(offset, valid);
            for (int row = 0; row < rows; ++row) {
                // Rescale both the running denominator and the unnormalized output.
                auto z       = scores(row, offset);
                auto old     = base == 0 ? -65504.f : maxima[row];
                float peak   = scalar(__riscv_vfredmax(z, __riscv_vfmv_v_f_f32m1(old, 16), valid));
                auto delta   = __riscv_vfsub(fill(old), peak, N);
                auto factor  = scalar(__riscv_vget_v_f32m4_f32m1(exponential(delta), 0));
                auto weights = exponential(__riscv_vfsub(z, peak, N));
                if (valid < N) {
                    weights = __riscv_vfadd_tu(fill(0), weights, 0.f, valid);
                }
                auto prev   = base == 0 ? 0.f : sums[row];
                auto carry  = __riscv_vfmul(__riscv_vfmv_v_f_f32m1(prev, 16), factor, 16);
                sums[row]   = scalar(__riscv_vfredusum(weights, carry, N));
                maxima[row] = peak;
                accumulate(row, weights, factor, base == 0);
            }
        }
        device::barrier::rvWaitForRvvDone(ctx);
    }
    for (int row = 0; row < rows; ++row) {
        for (int d = 0; d < D; d += N) {
            auto out = __riscv_vfdiv(load(Sm::Accumulator + 4 * (row * D + d)), sums[row], N);
            __riscv_vse16_v_f16m2(reinterpret_cast<_Float16 *>(Sm::Output + 2 * (row * D + d)), __riscv_vfncvt_f(out, N), N);
        }
    }
    tiiny::dma::store_blocking(ctx, Ports::Output, query, Sm::Output, rows * D * 2, tiiny::signals::kStoreDone);
}
} // namespace streaming

TK_KERNEL() {
    using streaming::Config;
    if (ctx.hartId % 4 != 0) {
        return;
    }
    int length = static_cast<int>(readScalarInGm(ctx, Config::MemSpaces::Length, 4, 0, true, 4, Config::Capacity));
    if (length <= 0 || length > Config::Capacity) {
        return;
    }
    for (int head = ctx.coreId * 4 + ctx.tileId; head < Config::Heads; head += 8) {
        for (int start = 0; start < length; start += streaming::Rows) {
            streaming::run(ctx, head, start, length);
        }
    }
}
