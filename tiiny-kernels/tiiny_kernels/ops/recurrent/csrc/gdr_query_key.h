#pragma once
#include "gdr_norm.h"
#include "gdr_product.h"

namespace tiiny::gdr::prefill {
constexpr unsigned HEAD_ROWS     = 256;
constexpr unsigned ROWS_PER_TILE = 4 * HEAD_ROWS;
constexpr unsigned QK_RAW        = Sm::raw / 16;
constexpr unsigned FACTORS       = Sm::factor / 16;
constexpr unsigned QUERY         = Sm::query / 16;
constexpr unsigned KEY           = Sm::key / 16;
constexpr unsigned KEY_RHS       = Sm::key_rhs / 16;
constexpr unsigned NORM          = signals::kVectorReduceBase;
constexpr unsigned SHARE         = signals::kGatherBase;

using Norm = HeadNorm<Sm, Sm::raw, true>;

template<unsigned VP>
TK_DEVICE_INLINE void norm_scale(bool is_key) {
    constexpr unsigned SRC = QK_RAW + VP * HEAD_ROWS * 16;
    constexpr unsigned F   = FACTORS + VP * HEAD_ROWS * 4;
    constexpr auto DATA    = VectorLayout<1, HEAD_ROWS, 16, 16>::bits;
    constexpr auto SCALE   = VectorLayout<HEAD_ROWS, 4, 4, 0, 4>::bits;
    V::binary<VP>(V::Mul, SRC, F, SRC, DATA, SCALE);
    constexpr auto fp16 = [](float x) { return tiiny::bit_cast<uint16_t>(static_cast<_Float16>(x)); };
    // Keep the separate FP16 rounding between RMS normalization and its constant gain.
    constexpr unsigned QUERY_GAIN = fp16(1.0f / 128.0f), KEY_GAIN = fp16(0.08838834764831845f);
    V::scaleScalar<VP>(SRC, SRC, is_key ? KEY_GAIN : QUERY_GAIN, DATA, V::Sync | (NORM + VP));
}

TK_DEVICE_INLINE void copy_head(Context &ctx, unsigned tile, unsigned dst, unsigned signal) {
    const auto target    = C::route(1ULL << (tile * 2 + ctx.corePhyId), 1ULL << ctx.chipId);
    constexpr auto SHAPE = TensorLayout<1, ROWS_PER_TILE, 16, 16>::bits;
    const uint64_t mode  = tile == ctx.tileId ? C::Local : C::Remote;
    dma::issueCopy(target, C::addresses(QK_RAW, dst) | C::Fp16Layout | mode | signal,
                   SHAPE, SHAPE, C::buffers(QK_RAW, dst));
}

TK_DEVICE void normalize_qk(Context &ctx) {
    const unsigned tile = ctx.tileId;
    const unsigned rv   = ctx.hartId % 4;
    if (rv == 0) {
        Norm::sum_squares<true>();
    }
    Norm::finish<true>(ctx, rv);
    if (rv != 0) {
        return;
    }
    const bool odd = tile & 1;
    norm_scale<0>(odd);
    norm_scale<1>(odd);
    norm_scale<2>(odd);
    norm_scale<3>(odd);
    sync::waitAll<NORM, 4>();
    sync::command_barrier_4t(ctx);
    // Even tiles own Q and odd tiles own K. Adjacent tiles use the same pair.
    // TE consumes the duplicated K heads in macro order 0,1,0,1 instead of 0,0,1,1.
    if (odd) {
        copy_head(ctx, tile / 2, KEY_RHS, SHARE + 2);
        copy_head(ctx, tile / 2 + 2, KEY_RHS, SHARE + 2);
    }
    copy_head(ctx, tile ^ 1, odd ? KEY : QUERY, SHARE + unsigned(odd));
    copy_head(ctx, tile, odd ? KEY : QUERY, SHARE + unsigned(odd));
    sync::waitAll<SHARE, 3>();
    sync::command_barrier_4t(ctx);
}
} // namespace tiiny::gdr::prefill
